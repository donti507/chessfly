"""Descriptive within-seed gaps and paired evaluation summaries."""
import json

import numpy as np
import pandas as pd

from . import htta as h, scoring


def gap_closed(adapted, plain, oracle):
    if not np.isfinite([plain, oracle]).all():
        return np.nan, "missing_bound"
    if oracle - plain < 5:
        return np.nan, "below_5pp"
    if not np.isfinite(adapted):
        return np.nan, "missing_fit"
    return (adapted - plain) / (oracle - plain), "defined"


def summarize(rows, status, reference=None, *, include_gap=True):
    table = status.copy()
    if not rows.empty:
        metrics = scoring.summarize(rows)
        table = table.merge(metrics, on="condition", how="left", validate="one_to_one")
    for col in ("eligible", "intact", "collapse", "runaway", "deformed"):
        if col not in table:
            table[col] = np.nan
    for name in ("intact", "collapse", "runaway", "deformed"):
        table[name+"_pct"] = 100 * table[name] / table.eligible.replace(0, np.nan)
    rates = table.set_index("condition").intact_pct
    if reference is not None:
        excluded = np.asarray(reference) < h.MIN_SETPOINT
        table.loc[table.condition.isin(h.VARIANTS), "excluded_mean_types"] = int(excluded[0].sum())
        table.loc[table.condition.eq("HTTA-6-meanstd"), "excluded_std_types"] = int(excluded[1].sum())
    if not include_gap:
        return table
    for i, method in table.condition.items():
        if method in h.VARIANTS:
            value, reason = gap_closed(rates[method], rates[h.PLAIN], rates[h.ORACLE])
            table.loc[i, "gap_closed"] = value
            table.loc[i, "gap_status"] = reason
    return table


def pool(table, *, include_gap=True):
    rows = []
    for (model, target, method), group in table.groupby(["model", "target", "condition"]):
        good = group.loc[group.status.eq("ok") & group.eligible.gt(0)]
        result = dict(model=model, target=target, condition=method, seeds=len(group),
                      scored_seeds=len(good), failed_or_skipped=int(group.status.ne("ok").sum()),
                      nonfinite_runs=int(group.status.eq("nonfinite").sum()),
                      eval_diverged=int(group["eval_diverged"].sum()) if "eval_diverged" in group else 0,
                      eligible=int(good.eligible.sum()))
        for name in ("intact", "collapse", "runaway", "deformed"):
            count = int(good[name].sum())
            result[name] = count
            result[name+"_pct"] = 100*count/result["eligible"] if result["eligible"] else np.nan
        if "median_abs_drift_deg" in good:
            result["median_seed_abs_drift_deg"] = good.median_abs_drift_deg.dropna().median()
        if include_gap and method in h.VARIANTS:
            for column in ("excluded_mean_types", "excluded_std_types"):
                if column in group:
                    counts = group.dropna(subset=[column])
                    if not counts.empty:
                        result[column + "_by_seed"] = json.dumps({
                            str(seed): int(count) for seed, count in zip(counts.seed, counts[column])
                        })
            result.update(mean_gap_closed=group.gap_closed.mean(),
                          gap_defined=int(group.gap_status.eq("defined").sum()),
                          gap_below_5pp=int(group.gap_status.eq("below_5pp").sum()),
                          gap_missing=int(group.gap_status.isin(["missing_fit", "missing_bound"]).sum()))
        rows.append(result)
    return pd.DataFrame(rows)
