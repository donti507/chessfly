"""EXPLORATORY PILOT of an independently constructed, connectome-derived ring.

Each block uses signed synapse counts per postsynaptic neuron. Empty bins
have zero incoming and outgoing connections. The arbitrary MDS angle frames
are aligned to mcns by cyclic bin shifts and reflection, maximizing the
mean blockwise cosine similarity of the unfitted coarse weights.

Fit mean absolute wrapped error at post-cue steps 40 and 200, with equal
weight across the two endpoints and the 16 bin-center cue headings. Add
50 * max(0, 0.985 - abs(lambda1))**2. The four block multipliers are positive
and optimized in log space. Bias and cue amplitude are optimized directly.

The micro-step Jacobian eigenvalues are ordered by modulus after settling
the zero-heading cue for 300 steps. Pilot 2 ends after the fit table.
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
    ALPHA, CUE_STEPS, LONG_STEPS, NETWORK_DIR, N_HEADINGS, OUTPUT_DIR, SETTLE_STEPS, advance,
    regression, settle_ring, wrap,
)
from drift_check1b import SLOW_CUTOFF, simulate_relative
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
MAX_ITERATIONS = 4000
FIT_ENDPOINTS = (40, LONG_STEPS)
TARGET_EIGENVALUE = 0.985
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
    # Carry the zero-heading cue in the same batch, then settle it to step 300.
    base, cue = inputs(bias, cue_strength, np.append(BIN_ANGLES, 0.0))
    state = np.zeros_like(cue)
    errors = []
    for _ in range(CUE_STEPS):
        state = advance(state, weights, cue)
    for step in range(1, LONG_STEPS + 1):
        state = advance(state, weights, base)
        if step in FIT_ENDPOINTS:
            if not np.isfinite(state).all():
                return np.full(len(FIT_ENDPOINTS), np.nan), state[-1]
            xy = np.maximum(state[:-1, EPG], 0) @ READOUT
            decoded = np.arctan2(xy[:, 1], xy[:, 0])
            errors.append(np.rad2deg(np.abs(wrap(decoded - BIN_ANGLES))).mean())
    bump = state[-1:]
    for _ in range(LONG_STEPS, SETTLE_STEPS):
        bump = advance(bump, weights, base)
    return np.asarray(errors), bump[0]


def fit_metrics(params, coarse):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        weights = scaled(coarse, np.exp(params[:4]))
        error, bump = fit_trajectory(weights, *params[4:])
        if not (np.isfinite(error).all() and np.isfinite(bump).all()):
            return np.inf, error, np.full(N_UNITS, np.nan, dtype=complex)
        eigen = eigenvalues(weights, bump)
        objective = error.mean() + 50 * max(0, TARGET_EIGENVALUE - abs(eigen[0]))**2
    return objective, error, eigen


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


def eigenvalues(weights, bump):
    jacobian = (1 - ALPHA) * np.eye(N_UNITS) + ALPHA * (bump > 0)[:, None] * weights
    eigen = np.linalg.eigvals(jacobian)
    order = np.lexsort((-eigen.imag, -eigen.real, -np.abs(eigen)))
    return eigen[order]


def fit_case(case):
    version, coarse, population, shift, reflected, similarity = case
    params, restart, converged, best_converged = fit_version(coarse)
    factors = np.exp(params[:4])
    bias, cue_strength = params[4:]
    objective, error, eigen = fit_metrics(params, coarse)
    first, second = eigen[:2]
    return dict(
        analysis=LABEL, version=version,
        error40_deg=error[0], error200_deg=error[1],
        **dict(zip(("gEE", "gEI", "gIE", "gII"), factors)), b=bias, c=cue_strength,
        lambda1=first.real, lambda1_imag=first.imag, lambda2=second.real, lambda2_imag=second.imag,
        n_eigenvalues_gt_0_97=int((np.abs(eigen) > SLOW_CUTOFF).sum()), converged=best_converged,
        objective_deg=objective, n_restarts=RESTARTS, max_iterations=MAX_ITERATIONS, best_restart=restart,
        n_converged_restarts=converged,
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
            print(f"{LABEL} {row['version']}: 200-step error {row['error200_deg']:.2f}°", flush=True)
    fit_table = pd.DataFrame(fits)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["analysis", "version", "error40_deg", "error200_deg", "lambda1", "lambda1_imag",
               "lambda2", "lambda2_imag", "n_eigenvalues_gt_0_97", "converged"]
    fit_table[columns].to_csv(args.out_dir / "coarse_ring_pilot2_fits.csv", index=False)
    print(f"\n{LABEL} fitted models\n" + fit_table[columns].to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    leading_modulus = np.hypot(fit_table["lambda1"], fit_table["lambda1_imag"])
    passes = int(((fit_table["error200_deg"] < 30) & (leading_modulus > SLOW_CUTOFF)).sum())
    print(f"{LABEL} ≥4/6 with 200-step error < 30° and |lambda1| > {SLOW_CUTOFF}: "
          f"{'yes' if passes >= 4 else 'no'} ({passes}/{len(fits)})")


if __name__ == "__main__":
    main()
