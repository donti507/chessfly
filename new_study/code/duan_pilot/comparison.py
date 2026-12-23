"""Descriptive rates for the four fixed model versions."""
import numpy as np
import pandas as pd

CONDITIONS = {
    "own": "own_hemibrain",
    "swap": "swap_fafb_no_refit",
    "drop10": "hemibrain_drop10pct",
    "drop10_rescaled": "hemibrain_drop10pct_rescaled",
    "shuffle": "within_type_shuffle",
}


def rates(frame, target):
    if frame.empty:
        return dict(starts=0, eligible=0, own_exclusion_pct=np.nan,
                    **{name + "_intact_pct": np.nan for name in CONDITIONS})
    own = frame.loc[frame.condition.eq(CONDITIONS["own"])]
    result = dict(starts=len(own), eligible=int((~own.excluded_control).sum()),
                  own_exclusion_pct=100 * own.excluded_control.mean())
    for name, condition in CONDITIONS.items():
        if name == "swap":
            condition = f"swap_{target}_no_refit"
        subset = frame.loc[frame.condition.eq(condition)]
        # Avoid the tautological 100% own intact rate after filtering controls.
        if name != "own":
            subset = subset.loc[~subset.excluded_control]
        result[name + "_intact_pct"] = 100 * subset.classification.eq("intact").mean()
    return result


def summarize(model, frame, seeds, failures, target="fafb"):
    rows = []
    for seed in range(seeds):
        subset = frame if frame.empty else frame.loc[frame.seed.eq(seed)]
        values = rates(subset, target)
        if seed in failures:
            status = "training_failed"
        elif not values["eligible"]:
            status = "no_eligible_controls"
        else:
            status = "completed"
        rows.append(dict(model=model, target=target, seed=seed, status=status,
                         reason=failures.get(seed, ""), **values))
    failed = sum(row["status"] == "training_failed" for row in rows)
    unusable = sum(row["status"] == "no_eligible_controls" for row in rows)
    status = "completed"
    if failed + unusable:
        status = "partial" if failed + unusable < seeds else "no_usable_fits"
    pooled = dict(model=model, target=target, seed="all", status=status,
                  reason=f"{failed} training failures, {unusable} without eligible controls",
                  **rates(frame, target))
    return pd.DataFrame([pooled, *rows])


def target_reports(model, frame, seeds, failures, checks):
    """Repeat the shared control rates without duplicating any per-start data."""
    reports = []
    for target, check in checks.items():
        report = summarize(model, frame, seeds, failures, target)
        report["alignment_status"] = check["status"]
        report["alignment_reason"] = check.get("reason", "")
        report["circular_agreement"] = check.get("circular_agreement", np.nan)
        reports.append(report)
    return pd.concat(reports, ignore_index=True)
