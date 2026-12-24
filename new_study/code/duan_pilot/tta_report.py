"""Descriptive TTA summaries and paired whole-seed bootstrap."""
import numpy as np
import pandas as pd

from . import confirm_design as d, tta_baselines as b

KEY = ["model", "seed", "target"]


def gaps(table):
    rates = table.pivot(index=KEY, columns="method", values="intact_pct")
    bounds = pd.DataFrame(dict(ceiling_pct=rates.max(axis=1), plain_pct=rates[b.h.PLAIN]))
    frame = table.join(bounds, on=KEY)
    denom = frame.ceiling_pct - frame.plain_pct
    frame["gap_closed"] = (frame.intact_pct-frame.plain_pct) / denom.where(denom >= 5)
    frame["gap_status"] = np.select([denom.isna(), denom.lt(5), frame.intact_pct.isna()],
                                    ["missing_bound", "below_5pp", "missing_fit"], "defined")
    return frame


def bootstrap(table):
    samples = np.random.default_rng(b.RANDOM_STATE).integers(0, 10, (1000, 10))
    rates = table.pivot(index=KEY, columns="method", values="intact_pct")
    records = []
    for model in [*table.model.unique(), "pooled"]:
        subset = rates if model == "pooled" else rates.loc[[model]]
        for method in b.METHODS:
            if method == b.STABLE:
                continue
            delta = subset[b.STABLE]-subset[method]
            by_seed = delta.groupby(level="seed").mean().reindex(d.SEEDS)
            draws = by_seed.to_numpy(dtype=float)[samples]
            n = np.isfinite(draws).sum(1)
            valid = np.nansum(draws, axis=1)[n > 0] / n[n > 0]
            lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
            records.append(dict(model=model, comparator=method, stable_minus_pp=by_seed.mean(),
                                matched=delta.count(), seeds=by_seed.count(), lower_95=lo, upper_95=hi,
                                draws=len(samples), undefined=len(samples)-len(valid)))
    return pd.DataFrame(records)


def reports(table):
    frame = gaps(table)
    fail = frame.status.ne("ok") | frame.warning.fillna("").ne("") | frame.eval_diverged.gt(0)
    frame["failed"] = frame.status.ne("ok")
    summary = frame.groupby(["model", "method", "analog"], as_index=False).agg(
        mean_intact_pct=("intact_pct", "mean"), fits=("method", "size"),
        scored=("intact_pct", "count"), failed=("failed", "sum"),
        nonfinite=("nonfinite", "sum"), eval_diverged=("eval_diverged", "sum"),
        collapse_rejections=("collapse_rejections", "sum"),
        coral_masked_terms=("coral_masked_terms", "sum"),
        seconds=("seconds", "sum"), gap_defined=("gap_closed", "count"))
    return dict(per_seed=frame, failures=frame.loc[fail], summary=summary, stats=bootstrap(frame))
