"""HTTA v1.1 paired seed bootstrap. Reads saved tables only."""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from . import confirm_design as d

KEY = ["seed", "model", "target"]
INDEX = KEY + ["condition"]


def validate(data):
    expected = pd.MultiIndex.from_product([d.SEEDS, d.MODELS, d.TARGETS, d.METHODS], names=INDEX)
    table = data.set_index(INDEX, verify_integrity=True)
    if not table.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected the complete H3 and H4 design, seeds 10–19 only")
    if not table.run_label.eq(d.LABEL).all() or table.status.isna().any():
        raise ValueError("Unexpected protocol or missing fit status")
    table = table.reindex(expected)
    ok = table.status.eq("ok")
    if (table.loc[ok, "eligible"].isna().any()
            or not table.loc[ok, "eligible"].between(0, 32).all()
            or table.loc[ok].groupby(level=KEY).eligible.nunique().gt(1).any()):
        raise ValueError("Invalid or unpaired eligible counts")
    valid = ok & table.eligible.gt(0)
    if (not table.loc[valid, "intact_pct"].between(0, 100).all()
            or table.loc[~valid, "intact_pct"].notna().any()):
        raise ValueError("Inconsistent rate or failed fit with a reported outcome")
    return table


def contrasts(table):
    rates = table.intact_pct.unstack("condition")
    result = rates.add_suffix("_pct")
    for method in d.METHODS:
        result[method + "_status"] = table.status.xs(method, level="condition")
    denom = rates.oracle - rates.no_refit
    result["denominator_pp"] = denom
    result["gap_status"] = np.select(
        [denom.isna(), denom.lt(5), rates[d.HTTA].isna()],
        ["missing_bound", "below_5pp", "missing_fit"], default="defined")
    result["gap_closed"] = (rates[d.HTTA] - rates.no_refit) / denom.where(denom.ge(5))
    result["paired_pp"] = rates[d.HTTA] - rates["CTIN-static"]
    return result.reset_index()


def rollup(frame, keys):
    return frame.assign(
        below=frame.gap_status.eq("below_5pp"),
        missing=frame.gap_status.isin(["missing_fit", "missing_bound"]),
    ).groupby(keys, as_index=False).agg(
        n=("seed", "size"), gaps_defined=("gap_closed", "count"),
        below_5pp=("below", "sum"), gaps_missing=("missing", "sum"),
        mean_gap_closed=("gap_closed", "mean"), paired_defined=("paired_pp", "count"),
        mean_paired_pp=("paired_pp", "mean"))


def estimate(gaps, differences, indices):
    """Arrays are seed × pair. All pairs share one index vector per draw."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        primary = np.nanmedian(np.nanmean(gaps[indices], axis=1), axis=1)
        per_seed = np.nanmean(differences, axis=1)
        secondary = np.nanmean(per_seed[indices], axis=1)
    return primary, secondary


def bootstrap(frame):
    def matrix(col):
        return frame.pivot(index="seed", columns=["model", "target"], values=col).loc[list(d.SEEDS)].to_numpy(float)
    rng = np.random.Generator(np.random.PCG64(d.RANDOM_STATE))
    sampled = rng.integers(len(d.SEEDS), size=(d.DRAWS, len(d.SEEDS)))
    indices = np.vstack([np.arange(len(d.SEEDS)), sampled])
    primary, secondary = estimate(matrix("gap_closed"), matrix("paired_pp"), indices)
    draws = pd.DataFrame(np.asarray(d.SEEDS)[sampled],
                         columns=[f"seed_{i}" for i in range(len(d.SEEDS))])
    draws["median_gap_closed"] = primary[1:]
    draws["mean_paired_pp"] = secondary[1:]
    rows = []
    for metric, values in (("primary_median_gap_closed", primary), ("secondary_mean_paired_pp", secondary)):
        valid = values[1:][np.isfinite(values[1:])]
        lo, hi = np.percentile(valid, [2.5, 97.5], method="linear") if valid.size else (np.nan, np.nan)
        success = None
        if metric.startswith("primary") and np.isfinite(values[0]) and np.isfinite(lo):
            success = bool(lo > 0)
        rows.append(dict(metric=metric, estimate=values[0], lower_95=lo, upper_95=hi,
                         success=success, resamples=d.DRAWS, undefined_resamples=d.DRAWS-len(valid)))
    return pd.DataFrame(rows), draws


def analyze(data, out):
    table = validate(data)
    frame = contrasts(table)
    by_pair = rollup(frame, ["model", "target"])
    by_seed = rollup(frame, ["seed"])
    stats, draws = bootstrap(frame)
    stats["fits_total"] = len(table)
    stats["fits_not_ok"] = table.status.ne("ok").sum()
    stats["zero_eligible_fits"] = (table.status.eq("ok") & table.eligible.eq(0)).sum()
    stats["pairs_with_gap"] = by_pair.mean_gap_closed.count()
    stats["gaps_defined"] = frame.gap_closed.count()
    stats["gaps_below_5pp"] = frame.gap_status.eq("below_5pp").sum()
    stats["gaps_missing"] = frame.gap_status.isin(["missing_bound", "missing_fit"]).sum()
    stats["paired_defined"] = frame.paired_pp.count()
    out.mkdir(exist_ok=True, parents=True)
    for name, result in (("all_fits", table.reset_index()), ("seed_target", frame),
                         ("per_target", by_pair), ("per_seed_stats", by_seed),
                         ("bootstrap", draws), ("confirm_stats", stats)):
        result.assign(run_label=d.LABEL).to_csv(out / f"{name}.csv", index=False)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("inputs", nargs=2, type=Path)
    args = parser.parse_args()
    data = pd.concat([pd.read_csv(p) for p in args.inputs], ignore_index=True)
    print(analyze(data, args.out).to_string(index=False))


if __name__ == "__main__":
    main()
