"""Preregistration v2 §§2–4: H1 real-direction drift and H3 bump loss.

Run after deposit. --smoke checks one clean source, one target and one scale
in memory, without estimating confirmatory statistics or writing outputs.
"""

import argparse
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from drift_check1 import NETWORK_DIR, OUTPUT_DIR, N_HEADINGS, load_wirings, regression, settle_ring
from drift_check1b import LONG_STEPS, simulate_relative
from drift_check1c import auc, follow_bump, local_predictions

BASE = {"mcns_neuprint": "mcns", "fafb_unfiltered": "fafb", "fafb_buhmann": "fafb"}
FLIES = ("mcns", "hemibrain", "fafb", "banc")
SCALES = (0.01, 0.02, 0.05)
PRIMARY_SCALE = 0.02
SMOKE_NETWORK = "mcns|neuron|0|0.0"
SMOKE_TARGET = "hemibrain"
PARAMETERS = ("g_neuron", "Wc", "bc", "bv", "R", "r")


def source_fly(version):
    return BASE.get(version, version)


def load_maps(network_dir):
    path = network_dir / "transplant_maps.npz"
    if path.exists():
        source = path
    else:
        with ZipFile(network_dir / "hd_networks_all.zip") as archive:
            source = BytesIO(archive.read("networks/transplant_maps.npz"))
    with np.load(source, allow_pickle=False) as archive:
        keys = [f"{a}__{b}" for a in FLIES for b in FLIES]
        return {key: archive[key] for key in keys if key in archive}


def transplant_indices(maps, counts, source, target):
    """For each target neuron return the corresponding source index."""
    source_base, target_base = source_fly(source), source_fly(target)
    if source_base == target_base:
        if counts[source] != counts[target]:
            raise ValueError(f"Identity map requires matching sizes: {source}, {target}")
        return np.arange(counts[target])
    indices = maps.get(f"{source_base}__{target_base}")
    if indices is None:
        return None
    if (indices.shape != (counts[target],) or indices.dtype.kind not in "iu"
            or np.any(indices < 0) or np.any(indices >= counts[source])):
        raise ValueError(f"Invalid v2 map: {source}, {target}")
    return indices


def target_in_source_order(maps, counts, source, target):
    """Use the archived B→A gather to index B on A's two neuron axes.

    The archived A→B and B→A gathers need not be inverses when group sizes
    differ. Identity is used for same-animal versions as in Fix C.
    """
    if transplant_indices(maps, counts, source, target) is None:
        return None
    return transplant_indices(maps, counts, target, source)


@dataclass
class Ring:
    network: str
    source: str
    own_error: float
    weights: np.ndarray
    gain: np.ndarray
    states: np.ndarray
    theta: np.ndarray
    bias: np.ndarray
    epg: np.ndarray
    readout: np.ndarray
    offset: np.ndarray


def clean_rings(wirings, params_path, smoke=False):
    """Build the frozen own-wiring rings for the eligible level-zero fits."""
    cue_headings = np.linspace(-np.pi, np.pi, N_HEADINGS + 1, dtype=np.float32)[:-1]
    cue = np.column_stack((np.cos(cue_headings), np.sin(cue_headings), np.ones_like(cue_headings)))
    with np.load(params_path, allow_pickle=False) as archive:
        parameters = {key: archive[key] for key in PARAMETERS}
        for index, network in enumerate(archive["conds"]):
            if smoke and network != SMOKE_NETWORK:
                continue
            version, _, _, level = network.split("|")
            if float(level) != 0:
                continue
            normalized, groups, _ = wirings[version]
            n = len(groups)
            gain = parameters["g_neuron"][index, :n]
            weights = normalized * np.exp(gain)[:, None]
            er, pen, epg = groups == "ER", groups == "PEN", groups == "EPG"
            bc, bv = parameters["bc"][index, :n], parameters["bv"][index, :n]
            bias = bc * er + bv * pen
            cue_bias = (cue @ parameters["Wc"][index, :, :n] + bc) * er + bv * pen
            readout, offset = parameters["R"][index, :n][epg], parameters["r"][index]
            states, theta, own_error = settle_ring(
                weights, bias, cue_bias, epg, readout, offset, cue_headings
            )
            if own_error > 80 or not np.isfinite(own_error):
                print(f"Own-wiring excluded: {network} ({own_error:.3f}°)", flush=True)
                continue
            yield Ring(network, version, own_error, weights, gain, states, theta, bias, epg,
                       readout, offset)


def drift_predictions(ring, perturbed):
    """Call the check 1c projection, integrator and spectral-radius code unchanged."""
    delta = perturbed.astype(np.float64) - ring.weights
    speeds, _, radii = local_predictions(
        ring.states, ring.theta, ring.weights, perturbed, delta,
        ring.epg, ring.readout, ring.offset,
    )
    wrapped = np.stack([follow_bump(ring.theta, field) for field in speeds])
    return wrapped, radii


def analyze_target(ring, target, mapped, scales):
    # Apply A's trained gains to both normalized matrices in A's neuron order.
    target_weights = mapped * np.exp(ring.gain)[:, None]
    delta = target_weights.astype(np.float64) - ring.weights
    perturbed = (ring.weights + np.asarray(scales)[:, None, None] * delta).astype(
        ring.weights.dtype
    )
    predicted, radii = drift_predictions(ring, perturbed)
    _, _, simulations = simulate_relative(
        ring.states, ring.theta, ring.weights, perturbed, ring.bias,
        ring.epg, ring.readout, ring.offset,
    )
    observed, control, lost, control_lost = simulations[LONG_STEPS]
    return pd.DataFrame({
        "network": ring.network, "source": ring.source, "source_fly": source_fly(ring.source),
        "target": target, "scale": np.repeat(scales, len(ring.theta)),
        "start": np.tile(np.arange(len(ring.theta)), len(scales)),
        "heading": np.tile(ring.theta, len(scales)),
        "predicted_change200": predicted.ravel(), "observed_change200": observed.ravel(),
        "control_change200": np.tile(control, len(scales)), "bump_lost200": lost.ravel(),
        "control_lost200": np.tile(control_lost, len(scales)),
        "diverged": ~np.isfinite(observed.ravel()), "rho_max": np.repeat(radii, len(ring.theta)),
    })


def cluster_auc(data, seed=0, resamples=2000):
    """Percentile CI with whole source networks sampled with replacement."""
    groups = [
        (group["bump_lost200"].to_numpy(), group["rho_max"].to_numpy())
        for _, group in data.groupby("network")
    ]
    if not groups:
        return np.nan, np.nan, np.nan, 0
    labels, scores = map(np.concatenate, zip(*groups))
    point = auc(labels, scores)
    rng = np.random.default_rng(seed)
    draws = []
    for sample in rng.integers(len(groups), size=(resamples, len(groups))):
        y, x = map(np.concatenate, zip(*(groups[i] for i in sample)))
        draws.append(auc(y, x))
    valid = np.asarray(draws)[np.isfinite(draws)]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
    return point, lo, hi, len(valid)


def report(results, failures):
    h1_rows = []
    h3_rows = []
    for fly, data in [("pooled", results), *results.groupby("source_fly")]:
        for scale, group in data.groupby("scale"):
            eligible = group.loc[~(group["control_lost200"] | group["diverged"])]
            fits = [
                regression(unit["predicted_change200"].to_numpy(),
                           unit["observed_change200"].to_numpy())
                for _, unit in eligible.loc[~eligible["bump_lost200"]].groupby(
                    ["network", "target"]
                )
            ]
            valid = np.asarray([fit for fit in fits if np.isfinite(fit).all()])
            r, slope = np.median(valid, axis=0) if len(valid) else (np.nan, np.nan)
            h1_rows.append({
                "source_fly": fly, "scale": scale,
                "analysis": "primary" if scale == PRIMARY_SCALE else "descriptive",
                "n_units": len(valid), "median_r": r, "median_slope": slope,
                "meets_criterion": r >= 0.80 and 0.70 <= slope <= 1.30,
            })
            if scale == 0.05:
                scored = eligible.loc[np.isfinite(eligible["rho_max"])]
                point, lo, hi, n_boot = cluster_auc(scored)
                h3_rows.append({
                    "source_fly": fly, "n_networks": scored["network"].nunique(),
                    "n_starts": len(scored), "n_lost": scored["bump_lost200"].sum(),
                    "auc": point, "ci_low": lo, "ci_high": hi, "valid_bootstraps": n_boot,
                    "meets_criterion": point >= 0.70,
                })
    h1 = pd.DataFrame(h1_rows)
    print("H1, source network × target units. Primary success requires r ≥ 0.80 "
          "and slope in [0.70, 1.30].")
    print(h1.to_string(index=False))
    primary = h1.loc[h1["scale"] == PRIMARY_SCALE]
    supported = primary.loc[
        (primary["source_fly"] != "pooled") & primary["meets_criterion"], "source_fly"
    ]
    print(f"H1 source flies meeting the primary criterion: {', '.join(supported) or 'none'}")
    print("H3, s = 0.05. Success requires AUC ≥ 0.70. CI clusters on source networks.")
    print(pd.DataFrame(h3_rows).to_string(index=False))
    print("Start counts by scale:")
    print(results.groupby("scale")[["control_lost200", "diverged", "bump_lost200"]].sum())
    print(f"Persistent source-target failures: {len(failures)}")
    for failure in failures:
        print(f"  {failure}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "confirm_h1_h3.csv")
    args = parser.parse_args()
    wirings = load_wirings()
    counts = {name: len(data[0]) for name, data in wirings.items()}
    maps = load_maps(NETWORK_DIR)
    frames, failures = [], []
    scales = (PRIMARY_SCALE,) if args.smoke else SCALES
    for ring in clean_rings(wirings, OUTPUT_DIR / "stage4d_params.npz", args.smoke):
        for target in (SMOKE_TARGET,) if args.smoke else wirings:
            if target == ring.source:
                continue
            indices = target_in_source_order(maps, counts, ring.source, target)
            if indices is None:
                print(f"No v2 map for {ring.network} → {target}", flush=True)
                continue
            mapped = wirings[target][0][np.ix_(indices, indices)]
            for attempt in (1, 2):
                try:
                    frames.append(analyze_target(ring, target, mapped, scales))
                    break
                except (ArithmeticError, np.linalg.LinAlgError, RuntimeError) as error:
                    message = f"{ring.network} → {target}, attempt {attempt}: {error}"
                    print(message, flush=True)
                    if attempt == 2:
                        failures.append(message)
    if not frames:
        parser.error("No source-target units completed")
    results = pd.concat(frames, ignore_index=True)
    if args.smoke:
        if len(results) != N_HEADINGS:
            raise RuntimeError("Smoke must cover exactly one source network and one target")
        print(f"Smoke passed: {SMOKE_NETWORK} → {SMOKE_TARGET}, {len(results)} starts.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    report(results, failures)


if __name__ == "__main__":
    main()
