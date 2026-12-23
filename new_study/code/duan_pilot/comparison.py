"""Descriptive rates for the four fixed model versions."""
import numpy as np
import pandas as pd

CONDITIONS = {
    "own": "own_hemibrain",
    "swap": "swap_fafb_no_refit",
    "drop10": "hemibrain_drop10pct",
    "shuffle": "within_type_shuffle",
}


def rates(frame):
    if frame.empty:
        return dict(starts=0, eligible=0, own_exclusion_pct=np.nan,
                    **{name + "_intact_pct": np.nan for name in CONDITIONS})
    own = frame.loc[frame.condition.eq(CONDITIONS["own"])]
    result = dict(starts=len(own), eligible=int((~own.excluded_control).sum()),
                  own_exclusion_pct=100 * own.excluded_control.mean())
    for name, condition in CONDITIONS.items():
        subset = frame.loc[frame.condition.eq(condition)]
        # Avoid the tautological 100% own intact rate after filtering controls.
        if name != "own":
            subset = subset.loc[~subset.excluded_control]
        result[name + "_intact_pct"] = 100 * subset.classification.eq("intact").mean()
    return result


def summarize(model, frame, seeds, failures):
    rows = []
    for seed in range(seeds):
        subset = frame if frame.empty else frame.loc[frame.seed.eq(seed)]
        values = rates(subset)
        if seed in failures:
            status = "training_failed"
        elif not values["eligible"]:
            status = "no_eligible_controls"
        else:
            status = "completed"
        rows.append(dict(model=model, seed=seed, status=status,
                         reason=failures.get(seed, ""), **values))
    failed = sum(row["status"] == "training_failed" for row in rows)
    unusable = sum(row["status"] == "no_eligible_controls" for row in rows)
    status = "completed"
    if failed + unusable:
        status = "partial" if failed + unusable < seeds else "no_usable_fits"
    pooled = dict(model=model, seed="all", status=status,
                  reason=f"{failed} training failures, {unusable} without eligible controls",
                  **rates(frame))
    return pd.DataFrame([pooled, *rows])
