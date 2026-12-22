"""EXPLORATORY X1: endpoint bump taxonomy on the archived H3 cohort."""

import argparse
from pathlib import Path
from scipy.signal import find_peaks
from scipy.sparse import load_npz
import numpy as np
import pandas as pd

from confirm_h1_h3 import (
    NETWORK_DIR, OUTPUT_DIR, N_HEADINGS, clean_rings, load_maps, load_wirings,
    target_in_source_order,
)
from drift_check1 import LONG_STEPS, advance, read_heading, wrap
from drift_check1c import auc, perturbed_radii
from positions import infer_angles

LABEL = "EXPLORATORY"
SCALES = (0.02, 0.05, 0.2, 1.0)
CLASSES = ("intact", "collapse", "runaway", "deformed", "diverged")
ARCHIVED = (0.02, 0.05)
PROFILE_BINS = 16
MIN_PROMINENCE_FRACTION = 0.10
COHORT_KEYS = ["network", "target"]


def cases(smoke):
    """Use exactly the archived source-target roster and the frozen model inputs."""
    archive = pd.read_csv(OUTPUT_DIR / "confirm_h1_h3.csv", float_precision="round_trip")
    archive = archive.loc[archive.scale.isin(ARCHIVED)]
    roster = dict(tuple(archive.groupby(COHORT_KEYS)))
    if len(roster) != 108 or archive.network.nunique() != 18:
        raise ValueError("Expected 18 archived clean H3 networks and 108 source-target units")
    if smoke:
        roster = {key: value for key, value in roster.items() if key == ("mcns|neuron|0|0.0", "hemibrain")}
    wirings = load_wirings()
    counts = {name: len(data[0]) for name, data in wirings.items()}
    maps = load_maps(NETWORK_DIR)
    done = set()
    for ring in clean_rings(wirings, OUTPUT_DIR / "stage4d_params.npz", smoke):
        for target in wirings:
            key = ring.network, target
            if key not in roster:
                continue
            saved = roster[key].sort_values(["scale", "start"])
            if len(saved) != len(ARCHIVED) * N_HEADINGS or not np.array_equal(
                saved.start.to_numpy(), np.tile(np.arange(N_HEADINGS), len(ARCHIVED))
            ):
                raise ValueError(f"Incomplete archived starts for {key}")
            indices = target_in_source_order(maps, counts, ring.source, target)
            if indices is None:
                raise ValueError(f"Missing archived mapping for {key}")
            mapped = wirings[target][0][np.ix_(indices, indices)]
            target_weights = mapped * np.exp(ring.gain)[:, None]
            delta = target_weights.astype(np.float64) - ring.weights
            perturbed = (ring.weights + np.asarray(SCALES)[:, None, None] * delta).astype(ring.weights.dtype)
            done.add(key)
            yield ring, target, perturbed, saved
    if not roster or done != set(roster):
        raise ValueError(f"Incomplete frozen roster replay: {set(roster) - done}")


def starts_frame(ring, target, saved):
    return pd.DataFrame(dict(
        analysis=LABEL, network=ring.network, source=ring.source, source_fly=saved.source_fly.iat[0],
        target=target, scale=np.repeat(SCALES, len(ring.theta)),
        start=np.tile(np.arange(len(ring.theta)), len(SCALES)), heading_rad=np.tile(ring.theta, len(SCALES)),
    ))


def verify_overlap(observed, control, loss, control_loss, ring, saved):
    """Check that the replay matches both overlapping archived scales."""
    fields = {
        "heading": np.tile(ring.theta, len(ARCHIVED)),
        "observed_change200": observed[:len(ARCHIVED)].ravel(),
        "control_change200": np.tile(control, len(ARCHIVED)),
        "bump_lost200": loss[:len(ARCHIVED)].ravel(),
        "control_lost200": np.tile(control_loss, len(ARCHIVED)),
    }
    for name, values in fields.items():
        np.testing.assert_allclose(values, saved[name], rtol=0, atol=2e-6,
                                   err_msg=f"{ring.network} archived {name}", equal_nan=True)


def relative_heading(angle, theta):
    change = wrap(angle - theta)
    return wrap(change[1:] - change[0]), change[0]


def simulate_endpoints(ring, perturbed):
    matrices = np.concatenate((ring.weights[None], perturbed), axis=0)
    state = np.broadcast_to(ring.states, (len(matrices), *ring.states.shape)).copy()
    _, starting_amp = read_heading(ring.states, ring.epg, ring.readout, ring.offset)
    lost = np.broadcast_to(starting_amp <= 0, state.shape[:2]).copy()
    diverged = ~np.isfinite(state).all(axis=-1)
    low = np.full(state.shape[:2], np.inf)
    high = np.full(state.shape[:2], -np.inf)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(LONG_STEPS):
            state = advance(state, matrices, ring.bias)
            angle, amplitude = read_heading(state, ring.epg, ring.readout, ring.offset)
            ratio = np.divide(amplitude, starting_amp, where=starting_amp > 0,
                              out=np.full_like(amplitude, np.nan))
            diverged |= ~np.isfinite(state).all(axis=-1)
            lost |= (ratio < 0.5) | (ratio > 2) | ~np.isfinite(ratio)
            low = np.fmin(low, np.where(np.isfinite(ratio), ratio, np.nan))
            high = np.fmax(high, np.where(np.isfinite(ratio), ratio, np.nan))
    return state, angle, ratio, low, high, lost, diverged


def epg_bins(ring):
    counts = load_npz(NETWORK_DIR / ring.source / "subnetwork_adjacency.npz").toarray()
    angles = infer_angles(counts, np.flatnonzero(ring.epg))
    return np.floor((angles % (2 * np.pi)) * PROFILE_BINS / (2 * np.pi)).astype(int) % PROFILE_BINS


def bump_profile(state, epg, bins):
    population = np.bincount(bins, minlength=PROFILE_BINS)
    occupied = np.nonzero(population)[0]
    if len(occupied) < 3:
        raise ValueError("EPG shape requires at least three occupied angular bins")
    sums = np.bincount(bins, weights=np.maximum(state[epg], 0), minlength=PROFILE_BINS)
    return np.interp(np.arange(PROFILE_BINS), occupied, sums[occupied] / population[occupied],
                     period=PROFILE_BINS)


def peak_aligned(profile):
    return np.roll(profile, -int(profile.argmax()))


def shape_correlation(profile, baseline):
    x = peak_aligned(profile)
    y = peak_aligned(baseline)
    x, y = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return np.clip((x @ y) / scale, -1, 1) if scale > 0 else np.nan


def peak_count(profile):
    # The center tile gives each peak neighbors on both sides of the seam.
    peaks, _ = find_peaks(np.tile(profile, 3), prominence=MIN_PROMINENCE_FRACTION * profile.max())
    return int(np.count_nonzero((peaks >= PROFILE_BINS) & (peaks < 2 * PROFILE_BINS)))


def classify_endpoint(dead, amp, shape, peaks):
    """Apply the archived X1 classification in its original priority order."""
    if dead:
        return "diverged"
    if amp < 0.5:
        return "collapse"
    if amp > 2:
        return "runaway"
    if not np.isfinite(amp) or not np.isfinite(shape) or shape < 0.7 or peaks > 1:
        return "deformed"
    return "intact"


def analyze_case(ring, target, perturbed, saved, bins):
    state, angle, ratio, low, high, lost, diverged = simulate_endpoints(ring, perturbed)
    observed, control = relative_heading(angle, ring.theta)
    verify_overlap(observed, control, lost[1:], lost[0], ring, saved)
    radii = [saved.loc[saved.scale.eq(scale), "rho_max"].iat[0] for scale in ARCHIVED]
    masks = np.unique(ring.states > 0, axis=0)
    radii.extend(np.max([perturbed_radii(perturbed[len(ARCHIVED):], mask) for mask in masks], axis=0))
    baselines = [
        bump_profile(row, ring.epg, bins) if np.isfinite(row).all() else None for row in state[0]
    ]
    baseline_peaks = [peak_count(profile) if profile is not None else np.nan for profile in baselines]
    rows = []
    for scale_id in range(1, len(SCALES) + 1):
        for start, baseline in enumerate(baselines):
            amp = ratio[scale_id, start]
            dead = bool(diverged[scale_id, start] or not np.isfinite(observed[scale_id - 1, start]))
            shape, peaks = np.nan, np.nan
            if not dead:
                profile = bump_profile(state[scale_id, start], ring.epg, bins)
                peaks = peak_count(profile)
                if baseline is not None:
                    shape = shape_correlation(profile, baseline)
            status = classify_endpoint(dead, amp, shape, peaks)
            rows.append(dict(
                epg_norm_ratio=amp, control_epg_norm_ratio=ratio[0, start],
                min_epg_norm_ratio=low[scale_id, start] if np.isfinite(low[scale_id, start]) else np.nan,
                max_epg_norm_ratio=high[scale_id, start] if np.isfinite(high[scale_id, start]) else np.nan,
                shape_corr=shape, n_peaks=peaks, control_n_peaks=baseline_peaks[start],
                classification=status, diverged=dead,
                h3_bump_lost200=lost[scale_id, start], control_lost200=lost[0, start],
                h3_diverged=not np.isfinite(observed[scale_id - 1, start]),
                rho_max=radii[scale_id - 1], observed_change200_rad=observed[scale_id - 1, start],
            ))
    return pd.concat([starts_frame(ring, target, saved), pd.DataFrame(rows)], axis=1)


def summarize(starts):
    counts = (starts.groupby(["scale", "classification"]).size().unstack(fill_value=0)
              .reindex(columns=CLASSES, fill_value=0).stack().rename("n_starts").reset_index())
    counts["fraction"] = counts.n_starts / counts.groupby("scale").n_starts.transform("sum")
    eligible = starts.loc[~starts.control_lost200 & ~starts.h3_diverged & np.isfinite(starts.rho_max)]
    rows = []
    for fly, cohort in [("pooled", eligible), *eligible.groupby("source_fly")]:
        for scale, group in cohort.groupby("scale"):
            for failure in ("collapse", "runaway"):
                selected = group.loc[group.classification.isin((failure, "intact"))]
                labels = selected.classification.eq(failure).to_numpy()
                rows.append(dict(source_fly=fly, scale=scale, comparison=f"{failure}_vs_intact",
                                 auc=auc(labels, selected.rho_max.to_numpy()), n_failure=int(labels.sum()),
                                 n_intact=int((~labels).sum()), n_units=selected.groupby(COHORT_KEYS).ngroups))
    return counts.assign(analysis=LABEL), pd.DataFrame(rows).assign(analysis=LABEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    frames = []
    cache = {}
    network = None
    for ring, target, perturbed, saved in cases(args.smoke):
        if ring.source not in cache:
            cache[ring.source] = epg_bins(ring)
        if ring.network != network:
            network = ring.network
            print(f"{LABEL} X1 processing {network}", flush=True)
        frames.append(analyze_case(ring, target, perturbed, saved, cache[ring.source]))
    starts = pd.concat(frames, ignore_index=True)
    counts, aucs = summarize(starts)
    counts_table = counts.pivot(index="scale", columns="classification", values="n_starts").to_string()
    counts_text = "\n".join(line.rstrip() for line in counts_table.splitlines())
    print(counts_text)
    print(aucs.loc[aucs.source_fly.eq("pooled")].to_string(index=False))
    if args.smoke:
        return
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("starts", starts), ("counts", counts), ("auc", aucs)):
        table.to_csv(out / f"x1_{name}.csv", index=False)
    (out / "x1_summary.txt").write_text(
        "EXPLORATORY X1 endpoint bump taxonomy\n"
        "EPG norm is the L2 norm of rectified EPG activity divided by its value at the ring start. "
        "Endpoint classes use strict amplitude cutoffs of 0.5 and 2, with divergence taking priority. "
        "The archived loss flag also counts transient threshold crossings during model steps.\n"
        "Shape is Pearson correlation against the final unperturbed profile after aligning each to its own peak. "
        "Profiles average EPG activity in 16 equally spaced wiring-inferred angular bins with periodic "
        "interpolation over empty bins. Circular peaks require 10% of the profile maximum in prominence. "
        "An undefined correlation with an in-range norm is classified as deformed.\n"
        "AUCs use the H3 control-loss and observed-divergence exclusions, comparing each failure class "
        "separately with intact endpoints. Counts describe all starts. AUCs with an empty class are unavailable.\n\n"
        + f"At s = {SCALES[0]}, {(starts.loc[starts.scale.eq(SCALES[0]), 'control_n_peaks'] > 1).sum()} "
        + "matched control endpoints already have more than one peak.\n\n"
        + counts_text
        + "\n\n" + aucs.loc[aucs.source_fly.eq("pooled")].to_string(index=False) + "\n"
    )


if __name__ == "__main__":
    main()
