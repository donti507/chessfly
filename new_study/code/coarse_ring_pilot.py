"""EXPLORATORY PILOT of an independently constructed, connectome-derived ring.

Each block uses signed synapse counts per postsynaptic neuron. Empty bins
have zero incoming and outgoing connections. The arbitrary MDS angle frames
are aligned to mcns by cyclic bin shifts and reflection, maximizing the
mean blockwise cosine similarity of the unfitted coarse weights.

Fit mean absolute wrapped error over 200 post-cue steps at 16 bin-center
headings. Add 180 degrees times the sum of squared relative excursions of
the minimum and maximum EPG L2 amplitudes outside [0.1, 100]. The four block
multipliers are positive and optimized in log space. Bias and cue amplitude
are optimized directly. Report both time-averaged and endpoint errors.

The Jacobian eigenvalues are ordered by modulus at the state reached after
settling the zero-heading cue. The drift check uses 64 headings and the
unchanged check 1c projector and periodic integrator, with the check 1b
baseline subtraction and relative-amplitude loss flag. Fits exclude loss in
either trajectory. Pooled medians give each valid ordered pair equal weight.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import load_npz

from drift_check1 import (
    ALPHA, CUE_STEPS, LONG_STEPS, NETWORK_DIR, N_HEADINGS, OUTPUT_DIR, advance,
    regression, settle_ring, wrap,
)
from drift_check1b import simulate_relative
from drift_check1c import follow_bump, local_predictions
from positions import anchored_angles, infer_angles


LABEL = "EXPLORATORY PILOT"
VERSIONS = ("mcns", "hemibrain", "fafb", "fafb_buhmann", "banc", "banc_v626")
N_BINS = 16
N_UNITS = 2 * N_BINS
BIN_WIDTH = 2 * np.pi / N_BINS
BIN_ANGLES = -np.pi + (np.arange(N_BINS) + 0.5) * BIN_WIDTH
EPG = np.arange(N_UNITS) < N_BINS
READOUT = np.column_stack((np.cos(BIN_ANGLES), np.sin(BIN_ANGLES)))
OFFSET = np.zeros(2)
SCALES = np.array([0.02, 0.05, 0.1])
RESTARTS = 20
MAX_ITERATIONS = 1200
AMPLITUDE_LIMITS = (0.1, 100.0)
ROUND_OFF = 128 * np.finfo(float).eps


def load_coarse(version):
    directory = NETWORK_DIR / version
    counts = load_npz(directory / "subnetwork_adjacency.npz").toarray()
    neurons = pd.read_csv(directory / "subnetwork_neurons.csv")
    signs = pd.read_csv(directory / "subnetwork_nt.csv").sort_values("index")
    if counts.shape != (len(neurons), len(neurons)) or not np.array_equal(signs["index"], np.arange(len(neurons))):
        raise ValueError(f"{LABEL} {version}: inconsistent adjacency, neurons or signs")
    epg = np.flatnonzero(neurons["type"].str.startswith("EPG"))
    delta7 = np.flatnonzero(neurons["type"].str.startswith("Delta7"))
    e_angles = infer_angles(counts, epg)
    i_angles, _ = anchored_angles(counts, delta7, epg, e_angles)
    angles = np.concatenate((e_angles, i_angles))
    bins = np.floor(((angles + np.pi) % (2 * np.pi)) / BIN_WIDTH).astype(int) % N_BINS
    bins[len(epg):] += N_BINS
    one_hot = np.eye(N_UNITS)[bins]
    population = one_hot.sum(axis=0).astype(int)
    rows = np.concatenate((epg, delta7))
    signed = counts[np.ix_(rows, rows)] * signs["sign"].to_numpy()[rows, None]
    coarse_counts = one_hot.T @ signed @ one_hot
    weights = coarse_counts / np.maximum(population, 1)[None, :]
    return weights, population


def blocks(matrix):
    """View the weight matrix as pre-type × pre-bin × post-type × post-bin."""
    return matrix.reshape(2, N_BINS, 2, N_BINS)


def normalized_blocks(weights):
    weights = blocks(weights)
    norm = np.linalg.norm(weights, axis=(1, 3), keepdims=True)
    return np.divide(weights, norm, out=np.zeros_like(weights), where=norm > 0).reshape(N_UNITS, N_UNITS)


def common_frame(weights, population, reference):
    native = normalized_blocks(weights)
    best_score = -np.inf
    for reflected in (False, True):
        direction = -1 if reflected else 1
        for shift in range(N_BINS):
            native_bins = (shift + direction * np.arange(N_BINS)) % N_BINS
            order = np.concatenate((native_bins, native_bins + N_BINS))
            score = np.sum(reference * native[np.ix_(order, order)]) / 4
            if score > best_score:
                best_score = score
                best = (order, shift, reflected, score)
    order, shift, reflected, score = best
    return weights[np.ix_(order, order)], population[order], shift, reflected, score


def scaled(weights, factors):
    return (blocks(weights) * factors.reshape(2, 1, 2, 1)).reshape(N_UNITS, N_UNITS)


def inputs(bias, cue_strength, headings):
    base = np.zeros(N_UNITS)
    base[EPG] = bias
    cue = np.broadcast_to(base, (len(headings), N_UNITS)).copy()
    cue[:, EPG] += cue_strength * np.cos(BIN_ANGLES[None, :] - headings[:, None])
    return base, cue


def fit_trajectory(weights, bias, cue_strength):
    base, cue = inputs(bias, cue_strength, BIN_ANGLES)
    state = np.zeros_like(cue)
    trace = np.empty((LONG_STEPS, N_BINS, N_BINS))
    for _ in range(CUE_STEPS):
        state = advance(state, weights, cue)
    for step in range(LONG_STEPS):
        state = advance(state, weights, base)
        trace[step] = state[:, EPG]
    activity = np.maximum(trace, 0)
    xy = activity @ READOUT
    decoded = np.arctan2(xy[..., 1], xy[..., 0])
    error = np.rad2deg(np.abs(wrap(decoded - BIN_ANGLES)))
    amplitude = np.linalg.norm(activity, axis=-1)
    return error, amplitude


def fit_metrics(params, coarse):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        factors = np.exp(params[:4])
        error, amplitude = fit_trajectory(scaled(coarse, factors), *params[4:])
        minimum, maximum = amplitude.min(), amplitude.max()
        lo, hi = AMPLITUDE_LIMITS
        penalty = 180 * (max(0, 1 - minimum / lo)**2 + max(0, maximum / hi - 1)**2)
        objective = error.mean() + penalty
    return objective, error, minimum, maximum, penalty


def loss(params, coarse):
    objective = fit_metrics(params, coarse)[0]
    return min(objective, 1e12) if np.isfinite(objective) else 1e12


def fit_version(coarse):
    block_strength = np.abs(blocks(coarse)).sum(axis=1).mean(axis=-1).ravel()
    nominal = np.array([0.95, 0.7, 0.8, 0.45])
    center = np.log(nominal / np.where(block_strength > 0, block_strength, 1))
    rng = np.random.default_rng(0)
    best, best_restart, converged = None, 0, 0
    for restart in range(1, RESTARTS + 1):
        start = np.r_[center + rng.normal(0, 0.65, 4), np.exp(rng.normal(-1.5, 0.7)), np.exp(rng.normal(0, 0.5))]
        steps = np.r_[np.full(4, 0.20), np.maximum(0.1, start[4:] * 0.2)]
        simplex = np.vstack((start, start + np.diag(steps)))
        result = minimize(loss, start, args=(coarse,), method="Nelder-Mead", options={
            "initial_simplex": simplex, "maxiter": MAX_ITERATIONS, "xatol": 1e-4, "fatol": 1e-4,
        })
        converged += int(result.success)
        if best is None or result.fun < best.fun:
            best, best_restart = result, restart
    if best.fun >= 1e12:
        raise RuntimeError(f"{LABEL}: no finite optimizer candidate")
    return best.x, best_restart, converged, bool(best.success)


def eigenvalues(weights, bias, cue_strength):
    cue_heading = np.zeros(1)
    base, cue = inputs(bias, cue_strength, cue_heading)
    ring, _, _ = settle_ring(weights, base, cue, EPG, READOUT, OFFSET, cue_heading)
    if not np.isfinite(ring).all():
        return np.full(2, complex(np.nan, np.nan))
    jacobian = (1 - ALPHA) * np.eye(N_UNITS) + ALPHA * (ring[0] > 0)[:, None] * weights
    eigen = np.linalg.eigvals(jacobian)
    order = np.lexsort((-eigen.imag, -eigen.real, -np.abs(eigen)))
    return eigen[order[:2]]


def fit_case(case):
    version, coarse, population, shift, reflected, similarity = case
    params, restart, converged, best_converged = fit_version(coarse)
    factors = np.exp(params[:4])
    bias, cue_strength = params[4:]
    objective, error, minimum, maximum, penalty = fit_metrics(params, coarse)
    first, second = eigenvalues(scaled(coarse, factors), bias, cue_strength)
    return dict(
        analysis=LABEL, version=version,
        mean_error40_deg=error[:40].mean(), mean_error200_deg=error.mean(),
        endpoint_error40_deg=error[39].mean(), endpoint_error200_deg=error[199].mean(),
        **dict(zip(("gEE", "gEI", "gIE", "gII"), factors)), b=bias, c=cue_strength,
        lambda1=first.real, lambda1_imag=first.imag, lambda2=second.real, lambda2_imag=second.imag,
        min_amplitude=minimum, max_amplitude=maximum, amplitude_penalty_deg=penalty,
        objective_deg=objective, n_restarts=RESTARTS, max_iterations=MAX_ITERATIONS, best_restart=restart,
        n_converged_restarts=converged, best_converged=best_converged,
        empty_epg_bins=int((population[EPG] == 0).sum()), empty_delta7_bins=int((population[~EPG] == 0).sum()),
        alignment_bin_shift=shift, alignment_reflected=reflected, alignment_similarity=similarity,
    )


def drift_check(cases, fits):
    headings = np.linspace(-np.pi, np.pi, N_HEADINGS, endpoint=False)
    coarse = {case[0]: case[1] for case in cases}
    controls = {}
    for row in fits:
        source = row["version"]
        factors = np.array([row[key] for key in ("gEE", "gEI", "gIE", "gII")])
        weights = scaled(coarse[source], factors)
        bias, cue = inputs(row["b"], row["c"], headings)
        ring, theta, _ = settle_ring(weights, bias, cue, EPG, READOUT, OFFSET, headings)
        finite = np.isfinite(ring).all(axis=1) & np.isfinite(theta)
        controls[source] = weights, factors, bias, ring[finite], theta[finite], int((~finite).sum())

    records = []
    for source, target in permutations(coarse, 2):
        weights, factors, bias, ring, theta, invalid = controls[source]
        delta = scaled(coarse[target], factors) - weights
        perturbed = weights + SCALES[:, None, None] * delta
        speed, _, _ = local_predictions(ring, theta, weights, perturbed, perturbed - weights, EPG, READOUT, OFFSET)
        predicted = np.stack([follow_bump(theta, field) for field in speed])
        _, _, endpoints = simulate_relative(ring, theta, weights, perturbed, bias, EPG, READOUT, OFFSET)
        observed, _, lost, control_lost = endpoints[LONG_STEPS]
        for i, scale in enumerate(SCALES):
            intact = ~(lost[i] | control_lost)
            valid = intact & np.isfinite(predicted[i]) & np.isfinite(observed[i])
            x, y = predicted[i, valid], observed[i, valid]
            # Exact zero drift can acquire roundoff in periodic wrapping.
            if len(x) >= 2 and np.ptp(x) > ROUND_OFF and np.ptp(y) > ROUND_OFF:
                r, slope = regression(x, y)
            else:
                r, slope = np.nan, np.nan
            records.append(dict(
                analysis=LABEL, scope="ordered_pair", source=source, target=target, scale=scale,
                r=r, slope=slope, n_pairs=1, n_pairs_fit=int(np.isfinite(r) and np.isfinite(slope)),
                n_starts=N_HEADINGS, n_bump_lost=int(lost[i].sum()) + invalid,
                n_control_lost=int(control_lost.sum()) + invalid, n_intact=int(intact.sum()),
                n_fit_starts=int(valid.sum()),
            ))

    pairs = pd.DataFrame(records)
    pooled_rows = []
    count_columns = ["n_pairs", "n_pairs_fit", "n_starts", "n_bump_lost", "n_control_lost", "n_intact", "n_fit_starts"]
    for scale, group in pairs.groupby("scale"):
        medians = group[["r", "slope"]].median()
        pooled_rows.append(dict(
            analysis=LABEL, scope="all_pairs", source="all", target="all", scale=scale,
            **medians.to_dict(), **group[count_columns].sum().to_dict(),
        ))
    result = pd.concat((pairs, pd.DataFrame(pooled_rows)), ignore_index=True)
    result["pct_bump_lost"] = 100 * result["n_bump_lost"] / result["n_starts"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="Number of CPU fit workers.")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    raw = {version: load_coarse(version) for version in VERSIONS}
    reference = normalized_blocks(raw["mcns"][0])
    cases = [(version, *common_frame(*raw[version], reference)) for version in VERSIONS]
    print(f"{LABEL}: fitting {len(cases)} versions with {RESTARTS} random restarts each", flush=True)
    fits = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(fit_case, cases):
            fits.append(row)
            print(f"{LABEL} {row['version']}: mean 200-step error {row['mean_error200_deg']:.2f}°", flush=True)
    drift = drift_check(cases, fits)
    fit_table = pd.DataFrame(fits)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fit_table.to_csv(args.out_dir / "coarse_ring_pilot_fits.csv", index=False)
    drift.to_csv(args.out_dir / "coarse_ring_pilot_drift.csv", index=False)
    print(f"\n{LABEL} fitted models\n" + fit_table.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    print(f"\n{LABEL} baseline-subtracted 200-step drift\n" + drift.to_string(index=False, float_format=lambda x: f"{x:.5g}"))


if __name__ == "__main__":
    main()
