"""EXPLORATORY X7: unperturbed controls and fixed-score P3 outcome sensitivity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from confirm_p3_early_warning import (
    K, OUTPUT_DIR, auc_or_missing, cases as p3_cases, load_set_b, load_set_n, load_wirings,
    prepare, replay as p3_replay, source_fly,
)
from x1_bumploss_types import SCALES, cases as x2_cases, relative_heading
from x2_bumploss_predictors import pb_profiles, replay as x2_replay
from x2b_early_warning import analyze_case as x2b_replay, cue_cases as x2b_cases, final_shapes, endpoint_classes
from drift_check1 import STUDY_DIR

LABEL = "EXPLORATORY"
OUTCOMES = ("intact", "deformed", "collapse", "runaway", "diverged", "shape_unavailable")
LOSS = ("collapse", "runaway", "diverged")
P3_OUTCOMES = ("intact", "collapse", "runaway")
POLICIES = ("deformed_as_intact", "deformed_as_loss", "registered_excluded")
KEY = ["network", "target", "scale", "start"]
SIDE_COLUMNS = ["shape_corr_left", "shape_corr_right"]


def unique_networks(cases, network_id):
    visited = set()
    for case in cases:
        key = network_id(case)
        if key not in visited:
            visited.add(key)
            yield case


def zero_weights(weights):
    # The frozen replay helpers have four scale slots. Identical unperturbed
    # weights occupy all four, and identical copies collapse to one start.
    return np.repeat(weights[None], len(SCALES), axis=0)


def one_null_copy(rows, pipeline, cohort):
    source = rows.source.iat[0]
    compare = ["classification", "control_lost200", "epg_norm_ratio200", *SIDE_COLUMNS]
    if "already_lost_by_K" in rows:
        compare.append("already_lost_by_K")
    first = rows.loc[rows.scale.eq(SCALES[0])].sort_values("start").reset_index(drop=True)
    for scale in SCALES[1:]:
        duplicate = rows.loc[rows.scale.eq(scale)].sort_values("start").reset_index(drop=True)
        pd.testing.assert_frame_equal(first[compare], duplicate[compare], check_exact=True)
    columns = ["network", "source", "source_fly", "start", *compare]
    return first[columns].assign(analysis=LABEL, pipeline=pipeline, cohort=cohort, scale=0.0, target=source)


def zero_x2(ring, profiles):
    final, angle, ratios, lost, _, _ = x2_replay(ring, zero_weights(ring.weights))
    observed, _ = relative_heading(angle, ring.theta)
    shape = final_shapes(final, ring.epg, profiles)
    outcome = endpoint_classes(final[1:], ratios[1:], shape)
    outcome[~np.isfinite(observed)] = "diverged"
    n = len(ring.theta)
    rows = pd.DataFrame(dict(
        network=ring.network, source=ring.source, source_fly=source_fly(ring.source),
        scale=np.repeat(SCALES, n), start=np.tile(np.arange(n), len(SCALES)),
        epg_norm_ratio200=ratios[1:].ravel(), control_lost200=np.tile(lost[0], len(SCALES)),
        shape_corr_left=shape[..., 0].ravel(), shape_corr_right=shape[..., 1].ravel(),
        classification=outcome.ravel(),
    ))
    return one_null_copy(rows, "X2_settled", "dev")


def zero_at_offset(case, pipeline):
    null = dict(case, perturbed=zero_weights(case["weights"]))
    if pipeline == "X2b_cue_offset":
        rows = x2b_replay(null)
        rows = rows.loc[rows.K.eq(K)]
        cohort = "dev"
    else:
        rows = p3_replay(null)
        cohort = case["set"]
    return one_null_copy(rows.rename(columns={
        "shape_corr_left_pb200": "shape_corr_left", "shape_corr_right_pb200": "shape_corr_right",
    }), pipeline, cohort)


def zero_job(task):
    pipeline, item = task
    if pipeline == "X2_settled":
        ring, profiles = item
        return zero_x2(ring, profiles)
    return zero_at_offset(item, pipeline)


def zero_controls(checkpoints, workers):
    labels = pd.read_csv(STUDY_DIR / "raw/glom_instance_labels.csv", dtype={"bodyId": str})
    lookup = {name: {row.bodyId: row for row in table.itertuples(index=False)} for name, table in labels.groupby("dataset")}
    cached = {}
    tasks = []
    for ring, _, _, _ in unique_networks(x2_cases(False), lambda case: case[0].network):
        if ring.source not in cached:
            cached[ring.source] = pb_profiles(ring.source, ring.epg, lookup)[0]
        tasks.append(("X2_settled", (ring, cached[ring.source])))
    tasks.extend(("X2b_cue_offset", case)
                 for case in unique_networks(x2b_cases(), lambda case: case["network"]))
    wirings = load_wirings()
    included, actual_screen = prepare([*load_set_n(), *load_set_b(checkpoints)], wirings)
    saved_screen = pd.read_csv(OUTPUT_DIR / "p3_networks.csv").set_index("network").sort_index()
    generated = actual_screen.set_index("network").sort_index()
    pd.testing.assert_series_equal(generated.screen, saved_screen.screen)
    np.testing.assert_allclose(generated.own_test40_deg, saved_screen.own_test40_deg, rtol=0, atol=1e-10)
    tasks.extend(("P3_cue_offset", case)
                 for case in unique_networks(p3_cases(included, wirings), lambda case: case["network"]))
    result = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, starts in enumerate(pool.map(zero_job, tasks), start=1):
            result.append(starts)
            if i % 12 == 0:
                print(f"{LABEL} X7 completed {i}/{len(tasks)} null network replays", flush=True)
    rows = pd.concat(result, ignore_index=True)
    if rows.groupby(["pipeline", "cohort"]).network.nunique().to_dict() != {
        ("P3_cue_offset", "B"): 10, ("P3_cue_offset", "N"): 21,
        ("X2_settled", "dev"): 18, ("X2b_cue_offset", "dev"): 18,
    } or not rows.groupby(["pipeline", "cohort", "network"]).size().eq(64).all():
        raise ValueError("Incomplete X7 zero-scale roster")
    return rows


def zero_summary(starts):
    rows = []
    for (pipeline, cohort), data in starts.groupby(["pipeline", "cohort"]):
        for denominator, group in (("all_starts", data), ("control_intact", data.loc[~data.control_lost200])):
            for outcome in (*OUTCOMES, "any_loss"):
                count = int((group.classification.isin(LOSS) if outcome == "any_loss"
                             else group.classification.eq(outcome)).sum())
                rows.append(dict(analysis=LABEL, pipeline=pipeline, cohort=cohort, denominator=denominator,
                                 outcome=outcome, n_starts=len(group), n_outcome=count,
                                 fraction=count / len(group) if len(group) else np.nan))
    return pd.DataFrame(rows)


def archived_rows():
    p3 = pd.read_csv(OUTPUT_DIR / "p3_starts.csv", float_precision="round_trip")
    x2 = pd.read_csv(OUTPUT_DIR / "x2_starts.csv", float_precision="round_trip").assign(
        pipeline="X2_settled", cohort="dev")
    x2b = pd.read_csv(OUTPUT_DIR / "x2b_starts.csv", float_precision="round_trip")
    x2b = x2b.loc[x2b.K.eq(K)].assign(pipeline="X2b_cue_offset", cohort="dev")
    p3 = p3.assign(pipeline="P3_cue_offset", cohort=p3["set"])
    names = {
        "shape_corr_left_pb": "shape_corr_left", "shape_corr_right_pb": "shape_corr_right",
        "shape_corr_left_pb200": "shape_corr_left", "shape_corr_right_pb200": "shape_corr_right",
    }
    return tuple(table.rename(columns=names) for table in (x2, x2b, p3))


def pb_shapes(nulls, nonzero):
    columns = ["pipeline", "cohort", "source", "source_fly", "scale", "control_lost200", *SIDE_COLUMNS]
    data = pd.concat([nulls[columns], *[table.loc[table.scale.eq(0.02), columns] for table in nonzero]])
    # The minimum is defined only with two measured halves. It is the
    # statistic compared with 0.7 when both halves have usable correlations.
    data["minimum_of_both"] = data[SIDE_COLUMNS].min(axis=1, skipna=False)
    label_data = pd.read_csv(OUTPUT_DIR / "x2_pb_labels.csv", dtype={"body_id": str})
    label_data["source_fly"] = label_data.source.map(source_fly)
    rows = []
    for unit in ("source_fly", "source"):
        for (pipeline, cohort, scale, name), group in data.groupby(["pipeline", "cohort", "scale", unit]):
            anatomy = label_data.loc[label_data[unit].eq(name)].drop_duplicates("body_id")
            coverage = dict(n_labeled_epg=anatomy.pb_glomerulus.notna().sum(), n_epg=len(anatomy))
            for denom, selected in (("all_starts", group), ("control_intact", group.loc[~group.control_lost200])):
                for side in (*SIDE_COLUMNS, "minimum_of_both"):
                    x = selected[side].to_numpy()
                    valid = x[np.isfinite(x)]
                    summary = np.quantile(valid, (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)) if len(valid) else np.full(7, np.nan)
                    rows.append(dict(
                        analysis=LABEL, pipeline=pipeline, cohort=cohort, scale=scale,
                        grouped_by=unit, source_group=name, denominator=denom, statistic=side, **coverage,
                        n_starts=len(x), n_finite=len(valid), n_undefined=len(x)-len(valid),
                        n_below_0_70=int((valid < .7).sum()),
                        fraction_below_0_70=float((valid < .7).mean()) if len(valid) else np.nan,
                        **dict(zip(("min", "p05", "q1", "median", "q3", "p95", "max"), summary)),
                    ))
    return pd.DataFrame(rows)


def auc_sensitivity(p3):
    healthy = ~p3.already_lost_by_K & ~p3.control_lost200
    supported = p3.classification.isin((*P3_OUTCOMES, "deformed"))
    available = p3.loc[healthy & supported]
    if not np.isfinite(available.prob_any_loss).all():
        raise ValueError("A P3 sensitivity start lacks the saved frozen any-loss score")
    pd.testing.assert_series_equal(
        (healthy & p3.classification.isin(P3_OUTCOMES)).rename("eligible"), p3.eligible,
    )
    registered = pd.read_csv(OUTPUT_DIR / "p3_H1.csv").set_index("set")
    rows = []
    for cohort, data in [("pooled", available), *available.groupby("cohort")]:
        for scale, group in [("all", data), *data.groupby("scale")]:
            for policy in POLICIES:
                selected = group.loc[group.classification.ne("deformed")] if policy == "registered_excluded" else group
                event = selected.classification.isin(("collapse", "runaway"))
                if policy == "deformed_as_loss":
                    event = event | selected.classification.eq("deformed")
                n_event = int(event.sum())
                n_deformed = int(selected.classification.eq("deformed").sum())
                auc = auc_or_missing(event.to_numpy(), selected.prob_any_loss.to_numpy())
                if scale == "all" and policy == "registered_excluded":
                    old = registered.loc[cohort]
                    np.testing.assert_allclose([auc, n_event, len(selected) - n_event],
                                               [old.auc, old.n_events, old.n_intact], rtol=0, atol=1e-12)
                rows.append(dict(analysis=LABEL, cohort=cohort, scale=scale, policy=policy, auc=auc,
                                 n_starts=len(selected), n_events=n_event, n_non_events=len(selected)-n_event,
                                 n_deformed_included=n_deformed))
    return pd.DataFrame(rows)


def early_loss(nulls, x2b, p3):
    attrs = ["cohort", "scale", "already_lost_by_K"]
    rows = pd.concat([nulls.loc[nulls.pipeline.ne("X2_settled"), attrs], x2b[attrs], p3[attrs]], ignore_index=True)
    pool = rows.loc[rows.cohort.isin(("N", "B"))].assign(cohort="pooled")
    table = pd.concat([rows, pool], ignore_index=True).groupby(["cohort", "scale"]).agg(
        n_starts=("already_lost_by_K", "size"), n_lost_by_step10=("already_lost_by_K", "sum"),
    ).reset_index()
    table["fraction_lost_by_step10"] = table.n_lost_by_step10 / table.n_starts
    archive = pd.read_csv(OUTPUT_DIR / "p3_counts.csv")
    archive = archive.loc[archive.scale.ne("all")].assign(scale=lambda d: d.scale.astype(float)).set_index(["set", "scale"])
    check = table.loc[table.cohort.ne("dev") & table.scale.ne(0)].set_index(["cohort", "scale"])
    np.testing.assert_array_equal(check[["n_starts", "n_lost_by_step10"]],
                                  archive.loc[check.index, ["n_starts", "n_already_lost_by_K"]])
    return table.assign(analysis=LABEL)


def report(zero, shape, sensitivity, timing):
    label_counts = zero.loc[zero.denominator.eq("all_starts")].pivot(
        index=["pipeline", "cohort", "n_starts"], columns="outcome", values="fraction") * 100
    healthy = zero.loc[zero.denominator.eq("control_intact")].pivot(
        index=["pipeline", "cohort", "n_starts"], columns="outcome", values="fraction") * 100
    flywire = shape.loc[shape.grouped_by.eq("source_fly") & shape.source_group.eq("fafb")
                        & shape.denominator.eq("all_starts") & shape.statistic.eq("minimum_of_both")]
    pooled = sensitivity.loc[sensitivity.cohort.eq("pooled")]
    aucs = pooled.pivot(index="scale", columns="policy", values="auc").loc[["all", *SCALES]]
    rates = timing.pivot(index="scale", columns="cohort", values="fraction_lost_by_step10") * 100
    summary = (
        "EXPLORATORY X7 outcome-rule checks\n"
        "The s=0 controls use identical source weights in both branches. One null trajectory is recorded "
        "per network and start because the target makes no difference. X2 starts at the old settled ring. "
        "X2b and P3 start at cue offset. The frozen X2 and P3 rules compare endpoint amplitude "
        "to that branch's initial amplitude and compare PB shape to the matched control endpoint. "
        "Thus a zero-scale amplitude classification can reflect an intrinsic amplitude change. "
        "P3 classifies late non-finite endpoints as runaway. The X2 and X2b pipelines keep divergence separate.\n"
        "The shape table includes each PB half and their minimum when both are finite, by source fly and wiring. "
        "The s=0.02 rows come from the corresponding saved X2, X2b or P3 run and include all target wirings. "
        "FlyWire left and right profiles cover all 18 PB glomeruli using 34 of 51 labeled EPGs.\n"
        "The AUC sensitivity uses saved frozen P3 probabilities. Every policy excludes early loss, lost "
        "controls and unresolved endpoints. Only deformed endpoints change labels or eligibility. "
        "The registered row reproduces the archived P3 result. Step-10 loss fractions use all starts, "
        "including starts later ineligible because their control lost the bump or their shape was unresolved.\n\n"
        + "Zero perturbation, percent of all starts\n" + label_counts.round(3).to_string()
        + "\n\nZero perturbation, percent of control-intact starts\n" + healthy.round(3).to_string()
        + "\n\nFlyWire, minimum of the two shape correlations\n"
        + flywire[["pipeline", "cohort", "scale", "n_finite", "n_undefined", "p05", "median", "p95",
                   "fraction_below_0_70"]].round(4).to_string(index=False)
        + "\n\nP3-H1 pooled sensitivity AUC\n" + aucs.round(4).to_string()
        + "\n\nStarts lost by step 10, percent of all starts\n" + rates.round(3).to_string()
        + "\n"
    )
    return "\n".join(line.rstrip() for line in summary.splitlines()) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=OUTPUT_DIR / "addB_checkpoints")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    nulls = zero_controls(args.checkpoints, args.workers)
    x2, x2b, p3 = archived_rows()
    zero = zero_summary(nulls)
    shape = pb_shapes(nulls, (x2, x2b, p3))
    sensitivity = auc_sensitivity(p3)
    timing = early_loss(nulls, x2b, p3)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("zero_starts", nulls), ("zero_outcomes", zero), ("pb_shape", shape),
                        ("auc_sensitivity", sensitivity), ("early_loss", timing)):
        table.to_csv(args.out / f"x7_{name}.csv", index=False)
    summary = report(zero, shape, sensitivity, timing)
    (args.out / "x7_summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
