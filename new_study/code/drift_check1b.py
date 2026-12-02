"""EXPLORATORY baseline-subtracted drift check on clean Stage 4d networks.

One-mode predictions are n times the check 1 local speed at the initial
heading. This keeps all three predictors linear in the weight change.
Predictions are signed angles in radians. Simulated endpoint changes are
the signed wrapped differences between the perturbed and unperturbed
headings. The early speed is the difference of the two slopes at steps 5–20.

At each horizon, mark bump loss if the EPG amplitude exits [0.5, 2] times
its starting value during that interval. Fits use finite pairs with both
bumps intact. Fit across headings per draw, then take medians over draws
within each network and over networks.
"""

import numpy as np
import pandas as pd
from scipy.linalg import eig

from drift_check1 import (
    ALPHA,
    DRAWS,
    EARLY_STEPS,
    EPSILONS,
    EXAMPLE_NETWORKS,
    LONG_STEPS,
    MICRO,
    N_HEADINGS,
    OUTPUT_DIR,
    advance,
    load_wirings,
    read_heading,
    regression,
    settle_ring,
    tangent_modes,
    wrap,
)
import matplotlib.pyplot as plt

HORIZONS = (EARLY_STEPS, LONG_STEPS)
SLOW_CUTOFF = 0.97
METHODS = (
    ("one_mode", "One mode", "#366299"),
    ("full_linear", "Full linear", "#b2522a"),
    ("slow_subspace", "Slow subspace", "#238071"),
)


def simulate_relative(ring, theta, weights, perturbed, bias, epg, readout, offset):
    """Evolve the unperturbed and perturbed trajectories from identical states."""
    matrices = np.concatenate((weights[None], perturbed), axis=0)
    h = np.broadcast_to(ring, (len(matrices), *ring.shape)).copy()
    _, starting_amp = read_heading(ring, epg, readout, offset)
    lost = np.broadcast_to(starting_amp <= 0, h.shape[:2]).copy()
    headings = np.empty((EARLY_STEPS, *h.shape[:2]))
    endpoints = {}

    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(1, LONG_STEPS + 1):
            h = advance(h, matrices, bias)
            angle, amplitude = read_heading(h, epg, readout, offset)
            ratio = np.divide(
                amplitude, starting_amp, out=np.full_like(amplitude, np.nan),
                where=starting_amp > 0,
            )
            lost |= (ratio < 0.5) | (ratio > 2) | ~np.isfinite(ratio)
            if step <= EARLY_STEPS:
                headings[step - 1] = angle
            if step in HORIZONS:
                change = wrap(angle - theta)
                endpoints[step] = (
                    wrap(change[1:] - change[0]), change[0], lost[1:].copy(), lost[0].copy()
                )

    steps = np.arange(5, EARLY_STEPS + 1, dtype=np.float64)
    centered = steps - steps.mean()
    slopes = np.einsum("t,tdh->dh", centered, np.unwrap(headings[4:], axis=0))
    slopes /= centered @ centered
    return slopes[1:] - slopes[0], slopes[0], endpoints


def slow_projection(jacobian):
    """Return right columns and dual left rows for the slow spectral projector."""
    values, left, right = eig(jacobian, left=True, right=True, check_finite=False)
    keep = np.abs(values) > SLOW_CUTOFF
    right = right[:, keep]
    left_rows = left[:, keep].conj().T
    # The projector is V (Uᴴ V)⁻¹ Uᴴ, so a row forcing projects as p @ P.
    dual_left = np.linalg.solve(left_rows @ right, left_rows) if keep.any() else left_rows
    return right, dual_left


def predict_changes(ring, theta, weights, forcing, epg, readout, offset):
    """Evaluate the constant-forcing linear responses of all perturbations."""
    partners, _, _, _ = tangent_modes(ring, theta, weights)
    one_mode_speed = MICRO * ALPHA * np.einsum("dhn,hn->dh", forcing, partners.real)
    predictions = {
        steps: {
            "one_mode": steps * one_mode_speed,
            "full_linear": np.full_like(one_mode_speed, np.nan),
            "slow_subspace": np.full_like(one_mode_speed, np.nan),
        }
        for steps in HORIZONS
    }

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
        headings = np.flatnonzero((mask_ids == mask_id) & (magnitude > 0))
        if not len(headings):
            continue
        jacobian = (1 - ALPHA) * identity + ALPHA * active[:, None] * weights
        jacobian2 = jacobian @ jacobian
        push = ALPHA * (forcing[:, headings] @ (identity + jacobian))
        right, dual_left = slow_projection(jacobian)
        angular_gradient = gradient[headings].T
        accumulated = np.zeros_like(angular_gradient)

        # Propagate the dual readout once per ReLU mask and reuse it across draws.
        # After n steps p @ accumulated equals the angle readout of dh_n.
        for step in range(1, LONG_STEPS + 1):
            accumulated = angular_gradient + jacobian2 @ accumulated
            if step in HORIZONS:
                slow = (right @ (dual_left @ accumulated)).real
                predictions[step]["full_linear"][:, headings] = np.einsum(
                    "dhn,nh->dh", push, accumulated
                )
                predictions[step]["slow_subspace"][:, headings] = np.einsum(
                    "dhn,nh->dh", push, slow
                )
    return predictions


def analyze_network(network, weights, bias, ring, theta, epg, readout, offset, noise, types):
    row_factors = np.exp(EPSILONS[:, None, None] * noise[None, :, types]).astype(np.float32)
    row_factors = row_factors.reshape(len(EPSILONS) * DRAWS, len(weights))
    perturbed = weights[None] * row_factors[..., None]
    forcing = np.maximum(ring, 0) @ (perturbed.astype(np.float64) - weights)
    predictions = predict_changes(ring, theta, weights, forcing, epg, readout, offset)
    v_sim, baseline_slope, simulated = simulate_relative(
        ring, theta, weights, perturbed, bias, epg, readout, offset
    )

    columns = {
        "analysis": "EXPLORATORY",
        "network": network,
        "eps": np.repeat(EPSILONS, DRAWS * len(theta)),
        "draw": np.tile(np.repeat(np.arange(DRAWS), len(theta)), len(EPSILONS)),
        "heading": np.tile(theta, len(perturbed)),
        "v_sim": v_sim.ravel(),
        "v_unperturbed": np.tile(baseline_slope, len(perturbed)),
    }
    for steps in HORIZONS:
        delta, baseline_delta, lost, baseline_lost = simulated[steps]
        target = "err200_sim" if steps == LONG_STEPS else "change20_sim"
        columns[target] = delta.ravel()
        columns[f"change{steps}_unperturbed"] = np.tile(baseline_delta, len(perturbed))
        columns[f"bump_lost{steps}"] = lost.ravel()
        columns[f"bump_lost{steps}_unperturbed"] = np.tile(baseline_lost, len(perturbed))
        for method, _, _ in METHODS:
            columns[f"{method}_{steps}"] = predictions[steps][method].ravel()
    return pd.DataFrame(columns)


def print_summary(results):
    fits = []
    for (eps, network, draw), group in results.groupby(["eps", "network", "draw"]):
        for steps in HORIZONS:
            target = "err200_sim" if steps == LONG_STEPS else "change20_sim"
            viable = group.loc[~(group[f"bump_lost{steps}"] | group[f"bump_lost{steps}_unperturbed"])]
            for method, _, _ in METHODS:
                r, slope = regression(viable[f"{method}_{steps}"].to_numpy(), viable[target].to_numpy())
                fits.append((eps, network, draw, steps, method, r, slope))
    fits = pd.DataFrame(fits, columns=["eps", "network", "draw", "steps", "predictor", "r", "slope"])
    network_fits = fits.groupby(["eps", "steps", "predictor", "network"])[["r", "slope"]].median()
    by_method = network_fits.groupby(level=["eps", "steps", "predictor"])
    summary = by_method.median()
    summary["networks_with_r"] = by_method["r"].count()
    print("\nEXPLORATORY · median heading-change fits across clean networks")
    print(summary.to_string(float_format=lambda value: f"{value:.5f}"))

    by_eps = results.groupby("eps")
    counts = by_eps[["bump_lost20", "bump_lost200"]].sum()
    counts["n_perturbed"] = by_eps.size()
    for steps in HORIZONS:
        counts[f"lost_pct{steps}"] = 100 * counts[f"bump_lost{steps}"] / counts["n_perturbed"]
    print("\nEXPLORATORY · perturbation bump loss by horizon")
    print(counts.to_string(float_format=lambda value: f"{value:.2f}"))
    baseline = results.loc[(results["eps"] == EPSILONS[0]) & (results["draw"] == 0)]
    print(f"EXPLORATORY · unperturbed bump loss out of {len(baseline)} starts: "
          f"{baseline['bump_lost20_unperturbed'].sum()} by 20 steps and "
          f"{baseline['bump_lost200_unperturbed'].sum()} by 200 steps.")


def save_example(results):
    fig, axes = plt.subplots(
        len(EXAMPLE_NETWORKS), len(HORIZONS), sharex=True, figsize=(12, 8), layout="constrained"
    )
    fig.suptitle("EXPLORATORY · Baseline-subtracted drift at ε = 0.01 · gain draw 0")
    selected = results[(results["eps"] == 0.01) & (results["draw"] == 0)]
    for row, network in zip(axes, EXAMPLE_NETWORKS):
        group = selected.loc[selected["network"] == network]
        heading = np.rad2deg(group["heading"])
        version = network.split("|")[0]
        for ax, steps in zip(row, HORIZONS):
            target = "err200_sim" if steps == LONG_STEPS else "change20_sim"
            predicted_max = group[[f"{name}_{steps}" for name, _, _ in METHODS]].abs().max().max()
            scale_note = ""
            if predicted_max > 100 * group[target].abs().max():
                ax.set_yscale("symlog", linthresh=0.25)
                scale_note = " · log outside ±0.25 rad"
            for method, label, color in METHODS:
                ax.plot(heading, group[f"{method}_{steps}"], color=color, linewidth=1.5, label=label)
            ax.plot(heading, group[target], color="0.15", linestyle="--", label="Simulated difference")
            lost = group[f"bump_lost{steps}"] | group[f"bump_lost{steps}_unperturbed"]
            if lost.any():
                ax.scatter(heading[lost], group.loc[lost, target], color="0.35", marker="x",
                           label="Bump lost")
            ax.axhline(0, color="0.8", linewidth=0.8, zorder=0)
            ax.set_title(f"{version} · {steps} steps{scale_note}", loc="left")
            ax.set_xticks(np.arange(-180, 181, 60))
            ax.set_xlim(-180, 180)
        row[0].set_ylabel("Heading change (rad)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 1].legend(handles, labels, frameon=False, loc="best", ncols=2, fontsize=9)
    fig.supxlabel("Initial decoded heading (°)")
    fig.savefig(OUTPUT_DIR / "drift_check1b_example.png", dpi=170)
    plt.close(fig)


def main():
    print("EXPLORATORY · Drift check 1b", flush=True)
    wirings = load_wirings()
    cue_headings = np.linspace(-np.pi, np.pi, N_HEADINGS + 1, dtype=np.float32)[:-1]
    cue = np.column_stack((np.cos(cue_headings), np.sin(cue_headings), np.ones_like(cue_headings)))
    rng = np.random.default_rng(0)
    frames = []
    clean_count = 0
    with np.load(OUTPUT_DIR / "stage4d_params.npz", allow_pickle=True) as archive:
        parameters = {key: archive[key] for key in ("g_neuron", "Wc", "bc", "bv", "R", "r")}
        for index, network in enumerate(archive["conds"]):
            version, _, _, level = network.split("|")
            baseline, groups, types = wirings[version]
            # Consume draws in archive order to match check 1's perturbations.
            noise = rng.normal(size=(DRAWS, types.max() + 1))
            if float(level) != 0:
                continue
            clean_count += 1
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
                print(f"EXPLORATORY · skip {network} (own error {own_error:.3f}°)", flush=True)
                continue
            frames.append(analyze_network(
                network, weights, bias, ring, theta, epg, readout, offset, noise, types
            ))
            print(f"EXPLORATORY · ran {network}", flush=True)

    results = pd.concat(frames, ignore_index=True)
    results.to_csv(OUTPUT_DIR / "drift_check1b.csv", index=False, float_format="%.17g")
    save_example(results)
    print(f"EXPLORATORY · included {len(frames)} of {clean_count} clean networks.")
    print_summary(results)


if __name__ == "__main__":
    main()
