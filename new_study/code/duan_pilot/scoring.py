"""Endpoint scoring for the rebuilt pilot. Import with new_study/code on sys.path."""

import numpy as np
import pandas as pd

import x1_bumploss_types as x1


def alignment(source_types, mapped_types, source_angles, mapped_angles):
    """Compare matched cells in source order. Angles cover EPG cells only."""
    source = np.asarray(source_types)
    if not np.array_equal(source, mapped_types):
        raise ValueError("Swap crosses cell types or changes the cell count")
    a, b = map(np.asarray, (source_angles, mapped_angles))
    if a.shape != (np.count_nonzero(source == "EPG"),) or a.shape != b.shape or not a.size:
        raise ValueError("Expected one matched angle pair per EPG cell")
    if not np.isfinite([a, b]).all():
        raise ValueError("Non-finite EPG angle")
    # Same resultant length as positions.agreement, with continuous angles.
    z = [np.mean(np.exp(1j * (a - sign * b))) for sign in (1, -1)]
    best = int(np.argmax(np.abs(z)))
    return dict(n_cells=len(source), n_epg=len(a), types_match=True,
                mirrored=bool(best), rotation_rad=float(np.angle(z[best])),
                circular_agreement=float(abs(z[best])))


def endpoint(state, control, epg, bins, ratio, diverged, delta):
    """Score one start against its paired control at x1.LONG_STEPS."""
    dead = bool(diverged or not np.isfinite(state).all() or not np.isfinite(delta))
    shape = peaks = np.nan
    if not dead:
        profile = x1.bump_profile(state, epg, bins)
        peaks = x1.peak_count(profile)
        if np.isfinite(control).all():
            baseline = x1.bump_profile(control, epg, bins)
            shape = x1.shape_correlation(profile, baseline)
    raw = x1.classify_endpoint(dead, ratio, shape, peaks)
    label = "runaway" if dead or not np.isfinite(ratio) else raw
    return dict(x1_class=raw, classification=label, epg_norm_ratio=ratio,
                shape_corr=shape, n_peaks=peaks)


def summarize(rows):
    """Count eligible paired starts and preserve the number excluded per condition."""
    table = []
    for name, group in rows.groupby("condition", sort=False):
        eligible = group.loc[group.control_class.eq("intact")]
        intact = eligible.loc[eligible.classification.eq("intact")]
        counts = eligible.classification.value_counts()
        table.append(dict(condition=name, starts=len(group),
                          excluded_control=len(group) - len(eligible),
                          eligible=len(eligible),
                          **{k: int(counts.get(k, 0)) for k in x1.CLASSES if k != "diverged"},
                          median_abs_drift_deg=intact.drift_deg.abs().median()))
    return pd.DataFrame(table)
