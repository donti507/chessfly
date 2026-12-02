"""EXPLORATORY periodic drift and bump-loss checks on the clean Stage 4d fits.

Rebuild the check 1b ring, weights and draws, and reuse its baseline-subtracted
endpoints, loss flags and full-linear comparison from drift_check1b.csv.
For the drift fits require intact perturbed and reference bumps through 200
steps, and use the same finite heading pairs for both predictors.

The amplitude score selects the slow left mode best aligned with h* in the
row-state convention. It averages the norm of the modal push divided by
|1 - lambda| across ring states, using the micro-step eigenvalue of J and the
two-micro-step push from check 1b. The spectral-radius baseline is the
maximum over ring states of the perturbed micro-step Jacobian at h*.

Primary AUCs rank the individual check 1b bump-loss flags, repeating each
perturbation score across its starts. Also report AUCs for any loss among the
starts of each perturbation. These are descriptive AUCs.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.linalg import eigvals
from scipy.stats import rankdata

from drift_check1b import (
    ALPHA,
    DRAWS,
    EPSILONS,
    LONG_STEPS,
    N_HEADINGS,
    OUTPUT_DIR,
    load_wirings,
    regression,
    settle_ring,
    slow_projection,
    wrap,
)

LOCAL_STEPS = 5
TRAJECTORY_COLUMNS = [
    "network", "eps", "draw", "heading", "err200_sim", "full_linear_200",
    "bump_lost200", "bump_lost200_unperturbed",
]
SCORES = ("amplitude_score", "delta_w_frobenius", "perturbed_rho_max")


def perturbed_radii(perturbed, active):
    """Spectral radii of the micro-step Jacobians at a fixed ReLU mask."""
    indices = np.flatnonzero(active)
    inactive_eigenvalue = 1 - ALPHA if not active.all() else 0
    if not len(indices):
        return np.full(len(perturbed), inactive_eigenvalue)
    # After ordering active neurons first the lower block is (1-a) I.
    blocks = ALPHA * perturbed[:, indices[:, None], indices].astype(np.float64)
    diag = np.arange(len(indices))
    blocks[:, diag, diag] += 1 - ALPHA
    radii = [np.abs(eigvals(block, overwrite_a=True, check_finite=False)).max()
             for block in blocks]
    return np.maximum(radii, inactive_eigenvalue)


def amplitude_response(jacobian, right, dual_left, states, push):
    """Oblique projection onto the slow mode most aligned with each h*."""
    if not right.shape[1]:
        return np.zeros(push.shape[:2])
    left_norms = np.linalg.norm(dual_left, axis=1)
    # The norm of h* is common to all cosine comparisons for a state.
    alignments = np.abs(states @ dual_left.T) / left_norms
    modes = alignments.argmax(axis=1)
    # The dual and right bases are biorthogonal, so diag(U* J V) gives lambda.
    eigenvalues = np.einsum("mn,nm->m", dual_left, jacobian @ right)
    component = np.einsum("dhn,nh->dh", push, right[:, modes])
    gain = np.abs(component) * left_norms[modes]
    denominator = np.abs(1 - eigenvalues[modes])
    return np.divide(
        gain, denominator, where=denominator > 0,
        out=np.where(gain > 0, np.inf, 0.0),
    )


def local_predictions(ring, theta, weights, perturbed, delta_weights, epg, readout, offset):
    """Compute local projected speeds and the amplitude and stability scores."""
    forcing = np.maximum(ring, 0) @ delta_weights
    speed = np.full(forcing.shape[:2], np.nan)
    response = np.zeros_like(speed)
    rho_max = np.zeros(len(perturbed))

    xy = np.maximum(ring[:, epg], 0).astype(np.float64) @ readout + offset
    magnitude = np.linalg.norm(xy, axis=1)
    angle_tangent = np.column_stack((-np.sin(theta), np.cos(theta)))
    unit_angle_gradient = np.divide(
        angle_tangent, magnitude[:, None], out=np.zeros_like(angle_tangent),
        where=magnitude[:, None] > 0,
    )
    gradient = np.zeros_like(ring, dtype=np.float64)
    gradient[:, epg] = (unit_angle_gradient @ readout.T) * (ring[:, epg] > 0)

    identity = np.eye(weights.shape[0])
    masks, mask_ids = np.unique(ring > 0, axis=0, return_inverse=True)
    for mask_id, active in enumerate(masks):
        headings = np.flatnonzero(mask_ids == mask_id)
        jacobian = (1 - ALPHA) * identity + ALPHA * active[:, None] * weights
        jacobian2 = jacobian @ jacobian
        push = ALPHA * (forcing[:, headings] @ (identity + jacobian))
        right, dual_left = slow_projection(jacobian)

        # As in 1b, accumulate the dual readout and apply the spectral projector.
        angular_gradient = gradient[headings].T
        accumulated = np.zeros_like(angular_gradient)
        for _ in range(LOCAL_STEPS):
            accumulated = angular_gradient + jacobian2 @ accumulated
        projected = (right @ (dual_left @ accumulated)).real
        speed[:, headings] = np.einsum("dhn,nh->dh", push, projected) / LOCAL_STEPS
        response[:, headings] = amplitude_response(jacobian, right, dual_left, ring[headings], push)
        rho_max = np.maximum(rho_max, perturbed_radii(perturbed, active))

    speed[:, magnitude == 0] = np.nan
    return speed, response, rho_max


def follow_bump(theta, speed):
    """Return signed, wrapped displacement after 200 unit Euler steps."""
    good = np.isfinite(theta) & np.isfinite(speed)
    knots, knot_ids = np.unique(theta[good] % (2 * np.pi), return_inverse=True)
    if len(knots) < 2:
        return np.full_like(theta, np.nan)
    values = np.bincount(knot_ids, weights=speed[good]) / np.bincount(knot_ids)
    angles = theta.copy()
    for _ in range(LONG_STEPS):
        angles = wrap(angles + np.interp(angles, knots, values, period=2 * np.pi))
    return wrap(angles - theta)


def analyze_network(data, weights, ring, theta, epg, readout, offset, noise, types):
    row_factors = np.exp(EPSILONS[:, None, None] * noise[None, :, types]).astype(np.float32)
    row_factors = row_factors.reshape(len(EPSILONS) * DRAWS, len(weights))
    perturbed = weights[None] * row_factors[..., None]
    delta_weights = perturbed.astype(np.float64) - weights
    speed, response, radii = local_predictions(
        ring, theta, weights, perturbed, delta_weights, epg, readout, offset
    )
    follow = np.stack([follow_bump(theta, field) for field in speed])
    result = data.copy()
    result.insert(0, "analysis", "EXPLORATORY")
    result["v_local"] = speed.ravel()
    result["follow_bump_200"] = follow.ravel()
    result["amplitude_response"] = response.ravel()
    result["amplitude_score"] = np.repeat(response.mean(axis=1), len(theta))
    result["delta_w_frobenius"] = np.repeat(np.linalg.norm(delta_weights, axis=(1, 2)), len(theta))
    result["perturbed_rho_max"] = np.repeat(radii, len(theta))
    return result


def auc(lost, scores):
    """Mann–Whitney AUC with half credit for tied scores."""
    positives = int(lost.sum())
    negatives = len(lost) - positives
    if not positives or not negatives:
        return np.nan
    ranks = rankdata(scores)
    return (ranks[lost].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def print_summary(results):
    fits = []
    for (eps, network, draw), group in results.groupby(["eps", "network", "draw"]):
        viable = group.loc[~(group["bump_lost200"] | group["bump_lost200_unperturbed"])]
        pairs = viable[["follow_bump_200", "full_linear_200", "err200_sim"]].to_numpy()
        pairs = pairs[np.isfinite(pairs).all(axis=1)]
        follow_r, follow_slope = regression(pairs[:, 0], pairs[:, 2])
        full_r, full_slope = regression(pairs[:, 1], pairs[:, 2])
        fits.append((eps, network, draw, follow_r, follow_slope, full_r, full_slope))
    fits = pd.DataFrame(
        fits, columns=["eps", "network", "draw", "follow_r", "follow_slope", "full_r", "full_slope"]
    )
    summary = fits.groupby(["eps", "network"]).median(numeric_only=True).drop(columns="draw")
    summary = summary.groupby(level="eps").median()

    # Each scoring method sees the same labels, preserving mixed outcomes per draw.
    scored = results.dropna(subset=list(SCORES))
    auc_rows = []
    for eps, group in scored.groupby("eps"):
        lost = group["bump_lost200"].to_numpy()
        perturbations = group.groupby(["network", "draw"], as_index=False).agg(
            {"bump_lost200": "any", **dict.fromkeys(SCORES, "first")}
        )
        any_lost = perturbations["bump_lost200"].to_numpy()
        auc_rows.append((
            eps, int(lost.sum()), len(lost),
            *(auc(lost, group[score].to_numpy()) for score in SCORES),
            int(any_lost.sum()), len(any_lost),
            *(auc(any_lost, perturbations[score].to_numpy()) for score in SCORES),
        ))
    aucs = pd.DataFrame(
        auc_rows, columns=[
            "eps", "lost", "starts", "auc_amp", "auc_dW", "auc_rho",
            "any_lost", "draws", "auc_any_amp", "auc_any_dW", "auc_any_rho",
        ],
    ).set_index("eps")
    primary = aucs[["lost", "starts", "auc_amp", "auc_dW", "auc_rho"]]
    print("\nEXPLORATORY · 200-step median fits and starting-heading bump-loss AUCs")
    print(summary.join(primary).to_string(float_format=lambda value: f"{value:.5f}"))
    print("\nEXPLORATORY · AUC sensitivity for any bump loss within each perturbation draw")
    print(aucs[["any_lost", "draws", "auc_any_amp", "auc_any_dW", "auc_any_rho"]].to_string(
        float_format=lambda value: f"{value:.5f}"
    ))


def matched_networks(previous):
    """Rebuild the check 1b model inputs and verify alignment with its archived rows."""
    wirings = load_wirings()
    cue_headings = np.linspace(-np.pi, np.pi, N_HEADINGS + 1, dtype=np.float32)[:-1]
    cue = np.column_stack((np.cos(cue_headings), np.sin(cue_headings), np.ones_like(cue_headings)))
    rng = np.random.default_rng(0)
    reconstructed = set()
    with np.load(OUTPUT_DIR / "stage4d_params.npz", allow_pickle=True) as archive:
        parameters = {key: archive[key] for key in ("g_neuron", "Wc", "bc", "bv", "R", "r")}
        for index, network in enumerate(archive["conds"]):
            version, _, _, level = network.split("|")
            baseline, groups, types = wirings[version]
            noise = rng.normal(size=(DRAWS, types.max() + 1))
            if float(level) != 0:
                continue
            n = len(groups)
            weights = baseline * np.exp(parameters["g_neuron"][index, :n])[:, None]
            er, pen, epg = groups == "ER", groups == "PEN", groups == "EPG"
            bc, bv = parameters["bc"][index, :n], parameters["bv"][index, :n]
            bias = bc * er + bv * pen
            cue_bias = (cue @ parameters["Wc"][index, :, :n] + bc) * er + bv * pen
            readout, offset = parameters["R"][index, :n][epg], parameters["r"][index]
            ring, theta, own_error = settle_ring(
                weights, bias, cue_bias, epg, readout, offset, cue_headings
            )
            if own_error > 80 or not np.isfinite(own_error):
                continue

            data = previous.loc[previous["network"] == network].reset_index(drop=True)
            eps = np.repeat(EPSILONS, DRAWS * len(theta))
            draw = np.tile(np.repeat(np.arange(DRAWS), len(theta)), len(EPSILONS))
            heading = np.tile(theta, len(EPSILONS) * DRAWS)
            if (not np.array_equal(data["eps"].to_numpy(), eps)
                    or not np.array_equal(data["draw"].to_numpy(), draw)
                    or not np.allclose(data["heading"], heading, rtol=0, atol=1e-5)):
                raise ValueError(f"{network} ring or perturbation rows differ from drift_check1b.csv")
            reconstructed.add(network)
            yield data, weights, ring, theta, epg, readout, offset, noise, types
    if reconstructed != set(previous["network"]):
        raise ValueError("The own-wiring screen disagrees with drift_check1b.csv")


def main():
    print("EXPLORATORY · Drift check 1c", flush=True)
    previous = pd.read_csv(
        OUTPUT_DIR / "drift_check1b.csv", usecols=TRAJECTORY_COLUMNS, float_precision="round_trip"
    )
    frames = []
    # Independent networks can use two CPU workers with single-threaded BLAS.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(analyze_network, *arguments) for arguments in matched_networks(previous)]
        for job in jobs:
            frame = job.result()
            frames.append(frame)
            print(f"EXPLORATORY · ran {frame['network'].iat[0]}", flush=True)

    results = pd.concat(frames, ignore_index=True)
    results.to_csv(OUTPUT_DIR / "drift_check1c.csv", index=False, float_format="%.17g")
    print(f"EXPLORATORY · included {len(frames)} clean networks and {len(results):,} trajectories.")
    print_summary(results)


if __name__ == "__main__":
    main()
