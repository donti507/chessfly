"""Score EPG traces with cue-off at index zero and a settled 200-step window."""
from collections import Counter

import numpy as np
import pandas as pd

import transplant_maps as maps
import x1_bumploss_types as x1


def map_input(net):
    fam, A = net["types"], net["counts"]
    epg = np.flatnonzero(fam == "EPG")
    other = np.flatnonzero(fam != "EPG")
    angles = np.empty(len(fam))
    angles[epg] = net["angles"]
    angles[other], _ = maps.anchored_angles(A, other, epg, net["angles"])
    return dict(fam=fam, A=A, ang=angles)


def alignment(source, target):
    """Match each target to a source using wiring only, allowing repeated matches."""
    counts = [Counter(net["types"].tolist()) for net in (source, target)]
    if set(counts[0]) != set(counts[1]) or "EPG" not in counts[0]:
        raise ValueError(f"Incompatible cell types: {counts}")
    src, tgt = map(map_input, (source, target))
    if not all(np.isfinite(d["ang"]).all() for d in (src, tgt)):
        raise ValueError("Non-finite inferred angles")
    correlation, fit = maps.align(src, tgt)
    if fit is None or not np.isfinite(correlation):
        raise ValueError("No finite wiring alignment")
    rotation, mirror, pairs = fit
    if (pairs.shape != tgt["fam"].shape or pairs.dtype.kind not in "iu"
            or np.any(pairs < 0) or np.any(pairs >= len(src["fam"]))
            or not np.isfinite(rotation)):
        raise ValueError("Invalid transplant map or rotation")
    if not np.array_equal(src["fam"][pairs], tgt["fam"]):
        raise ValueError("Transplant crossed a cell type")
    epg = tgt["fam"] == "EPG"
    matched = pairs[epg]
    residual = src["ang"][matched] - (rotation + (-1 if mirror else 1) * tgt["ang"][epg])
    z = np.mean(np.exp(1j * residual))
    if not np.isfinite(z):
        raise ValueError("Non-finite EPG agreement")
    return dict(target_to_source=pairs.tolist(),
                hemibrain_counts=dict(counts[0]), target_counts=dict(counts[1]),
                types_match=True, rotation_rad=float(rotation), mirrored=bool(mirror),
                wiring_correlation=float(correlation), n_pairs=len(matched),
                distinct_sources=len(np.unique(matched)), circular_agreement=float(abs(z)),
                mean_residual_rad=float(np.angle(z)))


def measure(trace, angles, finite, mirror=False, *, settle=0):
    """One condition. Arrays are time x start x EPG and time x start."""
    trace = np.asarray(trace)
    angles = np.asarray(angles)
    finite = np.asarray(finite, dtype=bool)
    if (settle < 0 or trace.ndim != 3 or len(trace) != settle + x1.LONG_STEPS + 1
            or trace.shape[:2] != finite.shape or angles.shape != (trace.shape[2],)):
        raise ValueError("Expected cue-off, settling and the full hold for each start")
    epg = np.arange(len(angles))
    bins = np.floor((angles % (2*np.pi)) * x1.PROFILE_BINS / (2*np.pi)).astype(int) % x1.PROFILE_BINS
    readout = np.column_stack((np.cos(angles), np.sin(angles)))
    with np.errstate(invalid="ignore", over="ignore"):
        heading, norm = x1.read_heading(trace, epg, readout, 0)
        cue_off_norm = norm[0]
        heading, norm = heading[settle:], norm[settle:]
        trace, finite = trace[settle:], finite[settle:]
        ratio = np.divide(norm[1:], norm[0], where=norm[0] > 0,
                          out=np.full_like(norm[1:], np.nan))
    # X1 simulate_endpoints uses the union of excursions, including recovered ones.
    lost = (norm[0] <= 0) | np.any((ratio < .5) | (ratio > 2) | ~np.isfinite(ratio), axis=0)
    dead = ~finite.all(axis=0) | ~np.isfinite(trace).all(axis=(0, 2))
    changes = x1.wrap(heading[-1] - heading[0])
    result = []
    for i, end in enumerate(trace[-1]):
        failed = bool(dead[i] or not np.isfinite(changes[i]))
        profile = None if failed else x1.bump_profile(end, epg, bins)
        # Reversing the target profile corrects handedness. X1 peak-aligns rotation.
        if mirror and profile is not None:
            profile = profile[::-1]
        observed = ratio[:, i]
        observed = observed[np.isfinite(observed)]
        result.append(dict(profile=profile, diverged=failed, lost200=bool(lost[i]),
                           cue_off_norm=cue_off_norm[i], start_norm=norm[0, i],
                           min_epg_norm_ratio=observed.min() if observed.size else np.nan,
                           max_epg_norm_ratio=observed.max() if observed.size else np.nan,
                           epg_norm_ratio=ratio[-1, i],
                           native_change=changes[i], change=(-1 if mirror else 1)*changes[i]))
    return result


def endpoint(item, baseline):
    profile = item["profile"]
    peaks = x1.peak_count(profile) if profile is not None else np.nan
    shape = (x1.shape_correlation(profile, baseline)
             if profile is not None and baseline is not None else np.nan)
    amp = item["epg_norm_ratio"]
    raw = x1.classify_endpoint(item["diverged"], amp, shape, peaks)
    label = "runaway" if raw == "diverged" or not np.isfinite(amp) else raw
    return dict(x1_class=raw, classification=label, shape_corr=shape, n_peaks=peaks)


def score(item, control):
    baseline = control["profile"]
    own = endpoint(control, baseline)["classification"]
    excluded = control["lost200"] or own != "intact"
    metrics = endpoint(item, baseline)
    valid = not excluded and metrics["classification"] == "intact" and not item["lost200"]
    return dict(**metrics, control_class=own, control_lost200=control["lost200"],
                excluded_control=excluded, bump_lost200=item["lost200"],
                cue_off_norm=item["cue_off_norm"], start_norm=item["start_norm"],
                min_epg_norm_ratio=item["min_epg_norm_ratio"],
                max_epg_norm_ratio=item["max_epg_norm_ratio"],
                epg_norm_ratio=item["epg_norm_ratio"],
                drift_deg=np.degrees(item["native_change"]) if valid else np.nan,
                paired_drift_deg=np.degrees(x1.wrap(item["change"] - control["change"]))
                if valid else np.nan)


def summarize(rows):
    table = []
    for name, group in rows.groupby("condition", sort=False):
        eligible = group.loc[~group.excluded_control]
        counts = eligible.classification.value_counts()
        table.append(dict(condition=name, starts=len(group),
                          excluded_control=len(group) - len(eligible),
                          control_lost200=int(group.control_lost200.sum()),
                          eligible=len(eligible), drift_n=int(eligible.drift_deg.count()),
                          **{k: int(counts.get(k, 0)) for k in x1.CLASSES if k != "diverged"},
                          median_abs_drift_deg=eligible.drift_deg.dropna().abs().median(),
                          median_abs_paired_deg=eligible.paired_drift_deg.dropna().abs().median()))
    return pd.DataFrame(table)
