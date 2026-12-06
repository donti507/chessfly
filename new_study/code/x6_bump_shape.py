"""EXPLORATORY X6: spatial EPG bump shape in Noorman flies and Stage 4d fits."""

import argparse
from hashlib import md5
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from confirm_h1_h3 import PARAMETERS
from drift_check1 import NETWORK_DIR, N_HEADINGS, OUTPUT_DIR, load_wirings, settle_ring, wrap
from gap4_noorman_drift import (
    FIGSHARE_MD5, MAT_PATH, SAMPLE_RATE_HZ, STUDY_DIR, download_data, load_trials, standing_bouts,
)
from positions import infer_angles
from x2_bumploss_predictors import pb_profiles

LABEL = "EXPLORATORY"
N_SECTORS = 8
N_WEDGES = 32
DEG_PER_SECTOR = 360 / N_SECTORS
SECTOR_DEG = np.arange(-180, 180, DEG_PER_SECTOR)
SECTOR_RAD = np.deg2rad(SECTOR_DEG)
BASELINE_ARC = np.abs(SECTOR_DEG) >= 135
STANDING_MIN_SAMPLES = 2 * SAMPLE_RATE_HZ
ROTATION_STANDING = 10
FORWARD_STANDING = 0.5
FLY_DATASET = "Noorman_fly"
MODEL_CLEAN = "Stage4d_clean"
MODEL_NOISE = "Stage4d_noise_0.5"
GROUPS = (FLY_DATASET, MODEL_CLEAN, MODEL_NOISE)


def align_periodic(profiles, centers, phase, offsets):
    """Sample each profile at angles relative to its own circular phase."""
    spacing = 2 * np.pi / len(centers)
    np.testing.assert_allclose(np.diff(centers), spacing, rtol=0, atol=1e-10)
    position = ((phase[:, None] + offsets - centers[0]) % (2 * np.pi)) / spacing
    left = np.floor(position).astype(int)
    fraction = position - left
    rows = np.arange(len(profiles))[:, None]
    return (1 - fraction) * profiles[rows, left % len(centers)] + fraction * profiles[rows, (left + 1) % len(centers)]


def half_width(profile, peak_bin, half, direction):
    """Interpolate from the peak to the first half-height crossing on one side."""
    previous = profile[peak_bin]
    for distance in range(1, len(profile) + 1):
        next_value = profile[(peak_bin + direction * distance) % len(profile)]
        if next_value <= half:
            return (distance - 1 + (previous - half) / (previous - next_value)) * DEG_PER_SECTOR
        previous = next_value
    raise ValueError("A nonflat profile has no half-height crossing")


def bump_metrics(profile):
    fields = dict(fwhm_glomerulus_equivalents=np.nan, fwhm_deg=np.nan, baseline=np.nan, peak=np.nan,
                  peak_to_baseline_ratio=np.nan, width_status="profile_unavailable", ratio_status="profile_unavailable")
    if len(profile) != N_SECTORS or not np.isfinite(profile).all():
        return fields
    peak_bin = int(np.argmax(profile))
    peak = float(profile[peak_bin])
    baseline = float(np.median(profile[BASELINE_ARC]))
    height = peak - baseline
    fields.update(baseline=baseline, peak=peak)
    if height <= max(abs(peak), abs(baseline), 1e-15) * 1e-10:
        fields.update(width_status="no_resolved_bump", ratio_status="no_resolved_bump")
        return fields
    half = baseline + height / 2
    width = half_width(profile, peak_bin, half, -1) + half_width(profile, peak_bin, half, 1)
    if not 0 < width <= 360:
        raise ValueError(f"Unexpected circular FWHM {width}")
    fields.update(fwhm_deg=width, fwhm_glomerulus_equivalents=width / DEG_PER_SECTOR, width_status="ok")
    if baseline > 0:
        fields.update(peak_to_baseline_ratio=peak / baseline, ratio_status="ok")
    elif baseline == 0:
        fields.update(peak_to_baseline_ratio=np.inf, ratio_status="zero_baseline")
    else:
        fields.update(ratio_status="negative_baseline")
    return fields


def profile_rows(identity, profile, metrics, *, side="mean"):
    norm = np.full(N_SECTORS, np.nan)
    if metrics["width_status"] == "ok":
        norm = (profile - metrics["baseline"]) / (metrics["peak"] - metrics["baseline"])
    return pd.DataFrame(dict(analysis=LABEL, **identity, side=side, phase_deg=SECTOR_DEG,
                             phase_glomerulus_equivalents=SECTOR_DEG / DEG_PER_SECTOR,
                             activity=profile, baseline_subtracted_peak_normalized_activity=norm))


def fly_profiles(path):
    download_data(path)
    digest = md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != FIGSHARE_MD5:
        raise ValueError("Noorman MAT file differs from the published Figshare archive")
    data, fly_ids = load_trials(path)
    activity = data.ROI_Data_Dfof
    centers = data.WedgeCenters.ravel()
    if activity.shape != (N_WEDGES, 12000, 50) or len(centers) != N_WEDGES:
        raise ValueError("Expected 32 EB wedges × 12,000 samples × 50 trials")
    harmonic = np.einsum("wtj,w->tj", activity, np.exp(1j * centers))
    np.testing.assert_allclose(wrap(np.angle(harmonic) - data.BumpPosition.T), 0, atol=2e-10, rtol=0)
    # A model sector is 45 degrees wide. Each fly sector averages four
    # subpositions, one per 11.25-degree optical wedge.
    subpoints = np.arange(4) * (2 * np.pi / N_WEDGES) - 1.5 * (2 * np.pi / N_WEDGES)
    offsets = (SECTOR_RAD[:, None] + subpoints).ravel()
    values, profiles = [], []
    for fly in fly_ids:
        aligned = []
        n_bouts, n_standing = 0, 0
        for trial in np.flatnonzero(data.Fly.ravel() == fly):
            bouts = list(standing_bouts(
                np.arange(activity.shape[1]), data.FlyRotate_w2p[trial], data.FlyForward_w2p[trial],
                STANDING_MIN_SAMPLES, rotation_threshold=ROTATION_STANDING, forward_threshold=FORWARD_STANDING,
            ))
            if not bouts:
                continue
            frames = np.concatenate(bouts)
            n_bouts += len(bouts)
            n_standing += len(frames)
            delta = activity[:, frames, trial].T
            phase = data.BumpPosition[trial, frames]
            valid = np.isfinite(delta).all(axis=1) & np.isfinite(phase) & (np.abs(harmonic[frames, trial]) > 1e-12)
            if valid.any():
                # Noorman stores percent dF/F0. F/F0 restores the physical
                # positive fluorescence reference without a fitted offset.
                signal = 1 + delta[valid] / 100
                sampled = align_periodic(signal, centers, phase[valid], offsets)
                aligned.append(sampled.reshape(-1, N_SECTORS, 4).mean(axis=-1))
        n_valid = sum(len(x) for x in aligned)
        mean_profile = np.concatenate(aligned).mean(axis=0) if n_valid else np.full(N_SECTORS, np.nan)
        metrics = bump_metrics(mean_profile)
        identity = dict(group=FLY_DATASET, unit_id=str(int(fly)), signal_unit="F/F0")
        values.append(dict(analysis=LABEL, **identity, fly_id=int(fly), n_standing_bouts=n_bouts,
                           n_standing_frames=n_standing, n_valid_frames=n_valid, **metrics))
        profiles.append(profile_rows(identity, mean_profile, metrics))
    return pd.DataFrame(values), pd.concat(profiles, ignore_index=True)


def model_glomeruli(source, epg, lookup):
    memberships, labels = pb_profiles(source, epg, lookup)
    # L9/R9 are occupied by EPGt. Keep those cells in the recurrent
    # simulation but sample the eight regular EPG positions per half.
    memberships = [side[:, :N_SECTORS] for side in memberships]
    counts = load_npz(NETWORK_DIR / source / "subnetwork_adjacency.npz").toarray()
    inferred = infer_angles(counts, np.flatnonzero(epg))
    ordinal = np.arange(N_SECTORS) * (2 * np.pi / N_SECTORS)
    orientations = []
    for side in memberships:
        centroids = np.angle(np.exp(1j * inferred) @ side)
        strengths = [abs(np.mean(np.exp(1j * (centroids - sign * ordinal)))) for sign in (1, -1)]
        orientations.append((int(np.argmax(strengths)), max(strengths)))
    n_labeled = int((labels.pb_glomerulus.notna()
                     & ~labels.pb_glomerulus.str.endswith("9", na=False)).sum())
    return memberships, orientations, n_labeled


def aligned_pb(profile, reverse):
    centers = np.arange(N_SECTORS) * (2 * np.pi / N_SECTORS)
    # Fix relative handedness from the wiring only. A global MDS reflection
    # does not change either spatial width or peak-to-baseline ratio.
    if reverse:
        profile = profile[:, np.r_[0, np.arange(N_SECTORS - 1, 0, -1)]]
    centered = profile - profile.mean(axis=1, keepdims=True)
    phasor = centered @ np.exp(1j * centers)
    valid = np.isfinite(centered).all(axis=1) & (np.abs(phasor) > 1e-10 * np.abs(centered).sum(axis=1))
    aligned = np.full_like(profile, np.nan, dtype=float)
    aligned[valid] = align_periodic(profile[valid], centers, np.angle(phasor[valid]), SECTOR_RAD)
    return aligned, valid


def model_profiles():
    wirings = load_wirings()
    ref = pd.read_csv(OUTPUT_DIR / "confirm_h1_h3.csv", usecols=["network"]).network.unique()
    if len(ref) != 18 or not all(name.endswith("|0.0") for name in ref):
        raise ValueError("Expected 18 clean H3 source fits")
    labels = pd.read_csv(STUDY_DIR / "raw/glom_instance_labels.csv", dtype={"bodyId": str})
    lookup = {name: {row.bodyId: row for row in table.itertuples(index=False)} for name, table in labels.groupby("dataset")}
    cue_headings = np.linspace(-np.pi, np.pi, N_HEADINGS + 1, dtype=np.float32)[:-1]
    cue = np.column_stack((np.cos(cue_headings), np.sin(cue_headings), np.ones_like(cue_headings)))
    values, profiles, cache, visited = [], [], {}, set()
    with np.load(OUTPUT_DIR / "stage4d_params.npz", allow_pickle=False) as archive:
        params = {name: archive[name] for name in PARAMETERS}
        for index, name in enumerate(archive["conds"]):
            source, gain_type, seed, level = name.split("|")
            level = float(level)
            if not (name in ref or level == 0.5):
                continue
            if gain_type != "neuron" or name in visited:
                raise ValueError(f"Unexpected Stage 4d fit {name}")
            visited.add(name)
            group = MODEL_CLEAN if level == 0 else MODEL_NOISE
            weights, groups, _ = wirings[source]
            n = len(groups)
            epg, er, pen = groups == "EPG", groups == "ER", groups == "PEN"
            weights = weights * np.exp(params["g_neuron"][index, :n])[:, None]
            bc, bv = params["bc"][index, :n], params["bv"][index, :n]
            bias = bc * er + bv * pen
            cue_bias = (cue @ params["Wc"][index, :, :n] + bc) * er + bv * pen
            readout, offset = params["R"][index, :n][epg], params["r"][index]
            states, _, own_error = settle_ring(weights, bias, cue_bias, epg, readout, offset, cue_headings)
            if source not in cache:
                cache[source] = model_glomeruli(source, epg, lookup)
            memberships, orientations, n_labeled = cache[source]
            with np.errstate(over="ignore", invalid="ignore"):
                activity = np.maximum(states[:, epg], 0).astype(np.float64)
                left, right = [aligned_pb(activity @ membership, reverse)
                               for membership, (reverse, _) in zip(memberships, orientations)]
            # Only paired sides contribute to the mean network profile.
            valid = left[1] & right[1] & np.isfinite(states).all(axis=1)
            shape = np.stack([left[0][valid], right[0][valid]], axis=0)
            sides = shape.mean(axis=1) if valid.any() else np.full((2, N_SECTORS), np.nan)
            profile = sides.mean(axis=0)
            metrics = bump_metrics(profile)
            identity = dict(group=group, unit_id=name, signal_unit="rectified_model_activity")
            values.append(dict(
                analysis=LABEL, **identity, network=name, wiring=source, training_noise=level, seed=int(seed),
                own_wiring_mean40_deg=own_error, n_starts=len(states), n_valid_starts=int(valid.sum()),
                n_finite_endpoints=int(np.isfinite(states).all(axis=1).sum()),
                n_nondegenerate_left=int(left[1].sum()), n_nondegenerate_right=int(right[1].sum()),
                n_epg=int(epg.sum()), n_labeled_regular_epg=n_labeled,
                left_wiring_alignment=orientations[0][1], right_wiring_alignment=orientations[1][1],
                **metrics,
            ))
            profiles.append(profile_rows(identity, profile, metrics))
            for side, side_profile in zip(("left_pb", "right_pb"), sides):
                profiles.append(profile_rows(identity, side_profile, bump_metrics(side_profile), side=side))
    frame = pd.DataFrame(values)
    if (frame.groupby("group").size().to_dict() != {MODEL_CLEAN: 18, MODEL_NOISE: 21}
            or set(frame.loc[frame.group.eq(MODEL_CLEAN), "network"]) != set(ref)):
        raise ValueError("The X6 model roster must contain exactly the 18 clean and 21 noise-0.5 Stage 4d fits")
    return frame, pd.concat(profiles, ignore_index=True)


def distributions(flies, models):
    columns = ("fwhm_glomerulus_equivalents", "fwhm_deg", "peak_to_baseline_ratio")
    combined = pd.concat([flies, models], ignore_index=True)
    rows = []
    for group in GROUPS:
        frame = combined.loc[combined.group.eq(group)]
        for metric in columns:
            x = frame[metric].to_numpy()
            finite = x[np.isfinite(x)]
            q1, median, q3 = np.quantile(finite, [0.25, 0.5, 0.75]) if len(finite) else (np.nan,)*3
            rows.append(dict(analysis=LABEL, group=group, metric=metric, n_units=len(x),
                             n_finite=len(finite), n_infinite=int(np.isinf(x).sum()), n_unavailable=int(np.isnan(x).sum()),
                             minimum=finite.min() if len(finite) else np.nan, q1=q1, median=median,
                             q3=q3, maximum=finite.max() if len(finite) else np.nan))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat", type=Path, default=MAT_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    flies, fly_curves = fly_profiles(args.mat)
    models, model_curves = model_profiles()
    distribution = distributions(flies, models)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("fly_metrics", flies), ("model_metrics", models), ("distributions", distribution),
                        ("profiles", pd.concat([fly_curves, model_curves], ignore_index=True))):
        table.to_csv(args.out / f"x6_{name}.csv", index=False)

    summary = (
        "EXPLORATORY X6 spatial EPG bump shape in standing flies and settled models\n"
        "Noorman et al. (2024), doi:10.1038/s41593-024-01766-5. Imaging data doi:10.25378/janelia.26169355.\n"
        "The archive contains 32 ellipsoid-body fluorescence wedges. Fly profiles align every usable standing "
        "frame by its saved population-vector phase, pool the frames within each fly, and average four "
        "11.25-degree subpositions per sector on a common eight-sector grid. One glomerulus-equivalent is "
        "45 degrees, the spacing between regular EPG glomeruli within a PB half "
        "(doi:10.7554/eLife.63225). Fly widths are measured "
        "in EB angular space. Standing uses the Gap 4 rotation and forward thresholds and minimum bout duration.\n"
        "Models use the 64 cue headings and the established 300-step unperturbed settling protocol. All 18 "
        "clean H3 source networks and all 21 noise-0.5 Stage 4d fits are retained. The model observation "
        "averages rectified activity within regular EPG glomeruli L1-L8 and R1-R8, retaining EPGt in the "
        "simulation. The two PB halves are phase aligned separately with a population vector and averaged. "
        "Their relative angular ordering is inferred from wiring. FlyWire profiles use 31 labeled regular "
        "EPGs out of 47, with both halves fully covered.\n"
        "Baseline is the median of the profile at least 135 degrees from the aligned center. FWHM is the "
        "contiguous main-lobe width at half the height above baseline, with linear interpolation at both "
        "crossings. Per-unit metrics are measured on the mean phase-aligned profile. Unit ratios use peak "
        "divided by baseline in normalized fluorescence (F/F0, recovered from the archived percent dF/F0) "
        "or in rectified model activity. The two signals have different physical baselines, so ratio "
        "distributions describe each measurement scale. A positive peak over exactly zero baseline yields "
        "an infinite ratio. Distribution quantiles below describe finite values and list missing or "
        "infinite counts separately. Comparisons are descriptive. Stage 4d fits share source animals.\n\n"
        + distribution.drop(columns="analysis").round(3).to_string(index=False)
        + "\n\nFly-level results\n"
        + flies[["fly_id", "n_valid_frames", "fwhm_glomerulus_equivalents", "fwhm_deg",
                  "peak_to_baseline_ratio", "ratio_status"]].round(3).to_string(index=False)
        + "\n\nModel-level results\n"
        + models[["network", "n_finite_endpoints", "n_valid_starts", "fwhm_glomerulus_equivalents", "fwhm_deg",
                   "peak_to_baseline_ratio", "ratio_status"]].round(3).to_string(index=False)
        + "\n"
    )
    summary = "\n".join(line.rstrip() for line in summary.splitlines()) + "\n"
    (args.out / "x6_summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
