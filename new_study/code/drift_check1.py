"""Compare tangent-mode predictions with simulations of Stage 4d ring drift.

Run on CPU with NumPy, SciPy, pandas and Matplotlib after extracting networks/.
Uses the signed, spectral-radius-scaled weights, learned gains, input masks,
and readout from mech_test.py. The screen uses its 40-step own-wiring error.
Simulation uses float32 as in that script. Angles, Jacobians, and fits use float64.

The cosine is absolute because eigenvector signs are arbitrary. A complex
winner is recorded as lambda1 + i * lambda1_imag. Its real scalar prediction
is the real part of the projection onto the normalized right eigenvector,
equivalently the average of the two conjugate projections. A zero heading
interval, zero tangent or singular partner leaves the prediction blank.
The long integration interpolates through the finite predictions, averaging
duplicates at identical headings. At least two distinct knots are required.

Headings and absolute wrapped errors are in radians. A trajectory is flagged
if its EPG amplitude leaves [0.5, 2] times its starting amplitude at any of
steps 1–20. Summaries use non-lost trajectories with finite pairs, taking a
median over draws within each network and then over networks.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eig
from scipy.sparse import load_npz

STUDY_DIR = Path(__file__).resolve().parents[1]
NETWORK_DIR = STUDY_DIR / "networks"
OUTPUT_DIR = STUDY_DIR / "results_v3"
VERSIONS = (
    "mcns", "mcns_neuprint", "hemibrain", "fafb", "fafb_unfiltered",
    "fafb_buhmann", "banc",
)
CUE_STEPS, MICRO, ALPHA, N_HEADINGS = 5, 2, 0.5, 64
SETTLE_STEPS, EARLY_STEPS, LONG_STEPS = 300, 20, 200
EPSILONS = np.array([0.0025, 0.005, 0.01, 0.02])
DRAWS = 5
EXAMPLE_NETWORKS = ("mcns|neuron|0|0.0", "hemibrain|neuron|0|0.0", "banc|neuron|0|0.0")


def load_wirings():
    """Load each own wiring and the same cell-type factorization as mech_test.py."""
    wirings = {}
    for version in VERSIONS:
        directory = NETWORK_DIR / version
        counts = load_npz(directory / "subnetwork_adjacency.npz").toarray().astype(np.float64)
        meta = pd.read_csv(directory / "subnetwork_neurons.csv")
        signs = pd.read_csv(directory / "subnetwork_nt.csv").sort_values("index")["sign"].to_numpy()
        weights = counts * signs[:, None]
        weights *= 0.9 / np.abs(np.linalg.eigvals(weights)).max()
        types = meta["type"].astype(str)
        groups = types.str.extract(r"^(EPG|PEN|PEG|Delta7|ER)")[0].to_numpy()
        wirings[version] = (weights.astype(np.float32), groups, pd.factorize(types)[0])
    return wirings


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def advance(h, weights, bias):
    for _ in range(MICRO):
        h = (1 - ALPHA) * h + ALPHA * (np.maximum(h, 0) @ weights + bias)
    return h


def read_heading(h, epg, readout, offset):
    activity = np.maximum(h[..., epg], 0).astype(np.float64)
    xy = activity @ readout + offset
    return np.arctan2(xy[..., 1], xy[..., 0]), np.linalg.norm(activity, axis=-1)


def settle_ring(weights, bias, cue_bias, epg, readout, offset, cue_headings):
    """Run the cue and hold once, returning sorted final states and own error."""
    h = np.zeros_like(cue_bias)
    own_errors = []
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(1, CUE_STEPS + SETTLE_STEPS + 1):
            h = advance(h, weights, cue_bias if step <= CUE_STEPS else bias)
            if CUE_STEPS < step <= 40:
                theta, _ = read_heading(h, epg, readout, offset)
                own_errors.append(np.abs(wrap(theta - cue_headings)).mean())
        theta, _ = read_heading(h, epg, readout, offset)
    order = np.argsort(theta, kind="stable")
    return h[order], theta[order], float(np.rad2deg(np.mean(own_errors)))


def tangent_modes(h, theta, weights):
    """Find the tangent-aligned eigenpair of the one-micro-step row Jacobian."""
    interval = wrap(np.roll(theta, -1) - np.roll(theta, 1))
    difference = np.roll(h.astype(np.float64), -1, axis=0) - np.roll(h, 1, axis=0)
    tangents = np.divide(
        difference, interval[:, None], out=np.zeros_like(difference),
        where=np.abs(interval[:, None]) > 1e-12,
    )
    norms = np.linalg.norm(tangents, axis=1)
    partners = np.full(h.shape, np.nan, dtype=np.complex128)
    lambda1 = np.full(len(h), complex(np.nan, np.nan))
    cosine = np.full(len(h), np.nan)
    lambda2 = np.full(len(h), np.nan)
    if not np.all(np.isfinite(h)):
        return partners, lambda1, cosine, lambda2

    # Headings sharing a ReLU mask also share the same Jacobian.
    masks, mask_ids = np.unique(h > 0, axis=0, return_inverse=True)
    identity = (1 - ALPHA) * np.eye(weights.shape[0])
    for mask_id, active in enumerate(masks):
        headings = np.flatnonzero((mask_ids == mask_id) & (norms > 0))
        if not len(headings):
            continue
        jacobian = identity + ALPHA * active[:, None] * weights
        eigenvalues, left, right = eig(jacobian, left=True, right=True, check_finite=False)
        # SciPy's left vectors are conjugated eigenvectors of J.T.
        overlaps = np.abs(tangents[headings] @ left) / (
            norms[headings, None] * np.linalg.norm(left, axis=0)
        )
        real_modes = np.abs(eigenvalues.imag) <= 1e-10
        for j, scores in zip(headings, overlaps):
            mode = int(np.argmax(scores))
            lambda1[j] = eigenvalues[mode]
            cosine[j] = min(1.0, scores[mode])
            other_real = real_modes.copy()
            other_real[mode] = False
            if np.any(other_real):
                lambda2[j] = eigenvalues[other_real].real.max()

            partner = right[:, mode]
            pairing = tangents[j] @ partner
            if abs(pairing) > 1e-12 * norms[j] * np.linalg.norm(partner):
                partners[j] = partner / pairing
    return partners, lambda1, cosine, lambda2


def simulate_perturbations(h_ring, theta, perturbed, bias, epg, readout, offset):
    """Fit steps 5–20 and continue the same autonomous trajectories to step 200."""
    h = np.broadcast_to(h_ring, (len(perturbed), *h_ring.shape)).copy()
    _, starting_amp = read_heading(h_ring, epg, readout, offset)
    headings = np.empty((EARLY_STEPS, *h.shape[:2]))
    amplitudes = np.empty_like(headings)
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(1, LONG_STEPS + 1):
            h = advance(h, perturbed, bias)
            if step <= EARLY_STEPS:
                angle, amplitude = read_heading(h, epg, readout, offset)
                headings[step - 1] = angle
                amplitudes[step - 1] = np.divide(
                    amplitude, starting_amp, out=np.full_like(amplitude, np.nan),
                    where=starting_amp > 0,
                )
        final_heading, _ = read_heading(h, epg, readout, offset)

    steps = np.arange(5, EARLY_STEPS + 1, dtype=np.float64)
    centered = steps - steps.mean()
    unwrapped = np.unwrap(headings[4:], axis=0)
    v_sim = np.einsum("t,tdh->dh", centered, unwrapped) / (centered @ centered)
    low = amplitudes.min(axis=0)
    high = amplitudes.max(axis=0)
    lost = (low < 0.5) | (high > 2) | ~np.isfinite(low) | ~np.isfinite(high)
    return v_sim, np.abs(wrap(final_heading - theta)), lost, amplitudes[-1], low, high


def integrate_drift(theta, velocity):
    """Integrate periodic, piecewise-linear angular velocity with unit Euler steps."""
    good = np.isfinite(velocity)
    knots, knot_ids = np.unique(theta[good], return_inverse=True)
    if len(knots) < 2:
        return np.full_like(theta, np.nan)
    speeds = np.bincount(knot_ids, weights=velocity[good]) / np.bincount(knot_ids)
    angles = theta.copy()
    for _ in range(LONG_STEPS):
        angles = wrap(angles + np.interp(angles, knots, speeds, period=2 * np.pi))
    return np.abs(wrap(angles - theta))


def simulate_network(network, weights, bias, h, theta, epg, readout, offset, noise, types):
    partners, lambda1, cosine, lambda2 = tangent_modes(h, theta, weights)
    row_factors = np.exp(EPSILONS[:, None, None] * noise[None, :, types]).astype(np.float32)
    row_factors = row_factors.reshape(len(EPSILONS) * DRAWS, len(weights))
    perturbed = weights[None] * row_factors[..., None]
    forcing = np.maximum(h, 0) @ (perturbed.astype(np.float64) - weights)
    v_pred = MICRO * ALPHA * np.einsum("dhn,hn->dh", forcing, partners.real)
    err_pred = np.array([integrate_drift(theta, velocity) for velocity in v_pred])
    v_sim, err_sim, lost, amp20, amp_low, amp_high = simulate_perturbations(
        h, theta, perturbed, bias, epg, readout, offset
    )
    return pd.DataFrame({
        "network": network,
        "eps": np.repeat(EPSILONS, DRAWS * len(theta)),
        "draw": np.tile(np.repeat(np.arange(DRAWS), len(theta)), len(EPSILONS)),
        "heading": np.tile(theta, len(perturbed)),
        "v_pred": v_pred.ravel(),
        "v_sim": v_sim.ravel(),
        "err200_pred": err_pred.ravel(),
        "err200_sim": err_sim.ravel(),
        "bump_lost": lost.ravel(),
        "lambda1": np.tile(lambda1.real, len(perturbed)),
        "cos_tangent": np.tile(cosine, len(perturbed)),
        "lambda2": np.tile(lambda2, len(perturbed)),
        "lambda1_imag": np.tile(lambda1.imag, len(perturbed)),
        "amp_ratio20": amp20.ravel(),
        "amp_ratio_min20": amp_low.ravel(),
        "amp_ratio_max20": amp_high.ravel(),
    })


def regression(x, y):
    """Return Pearson r and the least-squares slope with an intercept."""
    valid = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 2:
        return np.nan, np.nan
    x = x[valid] - x[valid].mean()
    y = y[valid] - y[valid].mean()
    xx, yy, xy = x @ x, y @ y, x @ y
    correlation = xy / np.sqrt(xx * yy) if xx > 0 and yy > 0 else np.nan
    return correlation, xy / xx if xx > 0 else np.nan


def print_summary(results):
    rows = []
    for (eps, network, draw), group in results.groupby(["eps", "network", "draw"]):
        viable = group.loc[~group["bump_lost"]]
        r, slope = regression(viable["v_pred"].to_numpy(), viable["v_sim"].to_numpy())
        r200, _ = regression(viable["err200_pred"].to_numpy(), viable["err200_sim"].to_numpy())
        rows.append((eps, network, draw, r, slope, r200))
    fits = pd.DataFrame(rows, columns=["eps", "network", "draw", "r_speed", "slope", "r_error200"])
    networks = fits.groupby(["eps", "network"])[["r_speed", "slope", "r_error200"]].median()
    summary = networks.groupby(level="eps").median()
    summary["networks_with_r"] = networks["r_speed"].groupby(level="eps").count()
    by_eps = results.groupby("eps")
    summary["bump_lost"] = by_eps["bump_lost"].sum()
    summary["n_trajectories"] = by_eps.size()
    summary["undefined_v_pred"] = by_eps["v_pred"].apply(lambda values: values.isna().sum())

    modes = results[(results["eps"] == EPSILONS[0]) & (results["draw"] == 0)]
    typical_modes = modes.groupby("network")[["lambda1", "cos_tangent"]].median().median()
    summary["Re_lambda1"] = typical_modes["lambda1"]
    summary["cos_tangent"] = typical_modes["cos_tangent"]
    complex_modes = (modes["lambda1_imag"].abs() > 1e-10).sum()
    print(f"Complex tangent-mode winners: {complex_modes}/{len(modes)} ring states.")
    print("Bump loss is assessed over steps 1–20. Fits exclude lost and undefined pairs.")
    print(summary.to_string(float_format=lambda value: f"{value:.5f}"))
    print("PASS criterion at both eps = 0.005 and 0.01: median speed r > 0.8 "
          "and median slope in [0.7, 1.3].")
    tested = summary.loc[[0.005, 0.01]]
    passes = (tested["r_speed"] > 0.8) & tested["slope"].between(0.7, 1.3)
    for eps, passed in passes.items():
        print(f"  eps = {eps:g}: {'PASS' if passed else 'FAIL'}")
    print(f"Overall: {'PASS' if passes.all() else 'FAIL'}")


def save_example(results):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.8, 7.6), layout="constrained")
    fig.suptitle("Predicted and simulated drift at ε = 0.01 · gain draw 0")
    selected = results[(results["eps"] == 0.01) & (results["draw"] == 0)]
    for ax, network in zip(axes, EXAMPLE_NETWORKS):
        group = selected[selected["network"] == network]
        heading = np.rad2deg(group["heading"])
        scale = ""
        if group["v_pred"].abs().max() > 100 * group["v_sim"].abs().max():
            ax.set_yscale("symlog", linthresh=0.02)
            scale = " · log scale outside ±0.02 rad/step"
        ax.plot(heading, group["v_pred"], color="#245c6f", marker=".", label="Predicted")
        ax.plot(heading, group["v_sim"], color="#b25326", marker=".", label="Simulated")
        lost = group["bump_lost"]
        if lost.any():
            ax.scatter(heading[lost], group.loc[lost, "v_sim"], marker="x",
                       color="0.35", label="Bump lost")
        version, _, seed, level = network.split("|")
        ax.set_title(f"{version} · seed {seed} · training noise {level}{scale}", loc="left")
        ax.axhline(0, color="0.75", linewidth=0.8)
        ax.set_ylabel("Drift (rad/step)")
    axes[0].legend(frameon=False, loc="best", ncols=3)
    axes[-1].set(xlabel="Initial decoded heading (°)", xlim=(-180, 180),
                 xticks=[-180, -120, -60, 0, 60, 120, 180])
    fig.savefig(OUTPUT_DIR / "drift_check1_example.png", dpi=180)
    plt.close(fig)


def main():
    wirings = load_wirings()
    cue_headings = np.linspace(-np.pi, np.pi, N_HEADINGS + 1, dtype=np.float32)[:-1]
    cue = np.column_stack([np.cos(cue_headings), np.sin(cue_headings), np.ones_like(cue_headings)])
    rng = np.random.default_rng(0)
    frames = []
    with np.load(OUTPUT_DIR / "stage4d_params.npz", allow_pickle=True) as parameters:
        conditions = parameters["conds"]
        for index, network in enumerate(conditions):
            version, _, _, _ = network.split("|")
            baseline, groups, types = wirings[version]
            n = len(groups)
            weights = baseline * np.exp(parameters["g_neuron"][index, :n])[:, None]
            er, pen, epg = groups == "ER", groups == "PEN", groups == "EPG"
            bc, bv = parameters["bc"][index, :n], parameters["bv"][index, :n]
            bias = bc * er + bv * pen
            cue_bias = (cue @ parameters["Wc"][index, :, :n] + bc) * er + bv * pen
            readout, offset = parameters["R"][index, :n][epg], parameters["r"][index]
            # Keep the 1% draws aligned with mech_test, including skipped networks.
            noise = rng.normal(size=(DRAWS, types.max() + 1))
            ring, theta, own_error = settle_ring(
                weights, bias, cue_bias, epg, readout, offset, cue_headings
            )
            if own_error > 80 or not np.isfinite(own_error):
                print(f"Skip {network} (own error {own_error:.3f}°)", flush=True)
                continue
            frames.append(simulate_network(
                network, weights, bias, ring, theta, epg, readout, offset, noise, types
            ))
            print(f"Ran {network} (own error {own_error:.3f}°)", flush=True)

    results = pd.concat(frames, ignore_index=True)
    results.to_csv(OUTPUT_DIR / "drift_check1.csv", index=False, float_format="%.17g")
    save_example(results)
    print(f"Included {len(frames)} of {len(conditions)} networks.")
    print_summary(results)


if __name__ == "__main__":
    main()
