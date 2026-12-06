"""EXPLORATORY X2b on the 18 archived H3 development networks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from confirm_h1_h3 import PARAMETERS, load_maps, target_in_source_order
from drift_check1 import ALPHA, CUE_STEPS, LONG_STEPS, MICRO, NETWORK_DIR, N_HEADINGS, OUTPUT_DIR, STUDY_DIR
from drift_check1 import advance, load_wirings, read_heading
from drift_check1c import perturbed_radii
from x1_bumploss_types import LABEL, SCALES, shape_correlation
from x2_bumploss_predictors import KEY, MULTI_CLASSES, auc_record, pb_profiles
from x3_linear_response_check import microstep, quotient

WINDOWS = (5, 10, 20)
SELECTION_TOLERANCE = 0.02
FEATURES = ("rho_current", "epg_activity_mask_change", "log_scale")
PREDICTORS = (*FEATURES[:2], "multinomial_oof")
CONTRASTS = ("runaway", "collapse", "pooled")
CLASSES = (*MULTI_CLASSES, "deformed", "diverged", "shape_unavailable")


def cue_cases(smoke=False):
    """Reuse the H3 roster and mapping, starting at literal cue offset."""
    saved = pd.read_csv(OUTPUT_DIR / "x2_starts.csv", usecols=KEY + ["source", "source_fly"])
    roster = saved[["network", "source", "source_fly", "target"]].drop_duplicates()
    if (len(roster) != 108 or roster.network.nunique() != 18
            or not roster.network.str.endswith("|0.0").all()
            or roster.groupby("network").target.nunique().ne(6).any()):
        raise ValueError("X2b requires exactly the 18 archived clean H3 networks and their targets")
    if smoke:
        roster = roster.loc[roster.network.eq("mcns|neuron|0|0.0") & roster.target.eq("hemibrain")]
    wirings = load_wirings()
    counts = {name: len(data[0]) for name, data in wirings.items()}
    maps = load_maps(NETWORK_DIR)
    labels = pd.read_csv(STUDY_DIR / "raw/glom_instance_labels.csv", dtype={"bodyId": str})
    lookup = {name: {row.bodyId: row for row in table.itertuples(index=False)}
              for name, table in labels.groupby("dataset")}
    cue_headings = np.linspace(-np.pi, np.pi, N_HEADINGS + 1, dtype=np.float32)[:-1]
    cue = np.column_stack((np.cos(cue_headings), np.sin(cue_headings), np.ones_like(cue_headings)))
    profiles = {}
    requested = set(roster.network)
    with np.load(OUTPUT_DIR / "stage4d_params.npz", allow_pickle=False) as archive:
        indices = {name: i for i, name in enumerate(archive["conds"]) if name in requested}
        params = {name: archive[name] for name in PARAMETERS}
        for network, targets in roster.groupby("network", sort=False):
            index = indices[network]
            source, source_fly = targets[["source", "source_fly"]].iloc[0]
            base, cell_type, _ = wirings[source]
            epg, er, pen = cell_type == "EPG", cell_type == "ER", cell_type == "PEN"
            if source not in profiles:
                profiles[source] = pb_profiles(source, epg, lookup)[0]
            n = len(base)
            gain = np.exp(params["g_neuron"][index, :n])[:, None]
            weights = base * gain
            bc, bv = params["bc"][index, :n], params["bv"][index, :n]
            bias = bc * er + bv * pen
            cue_bias = (cue @ params["Wc"][index, :, :n] + bc) * er + bv * pen
            readout, offset = params["R"][index, :n][epg], params["r"][index]
            initial = np.zeros_like(cue_bias)
            for _ in range(CUE_STEPS):
                initial = advance(initial, weights, cue_bias)
            for target in targets.target:
                mapped = target_in_source_order(maps, counts, source, target)
                if mapped is None:
                    raise ValueError(f"No H3 transplant map for {source} to {target}")
                target_weights = wirings[target][0][np.ix_(mapped, mapped)] * gain
                delta = target_weights.astype(np.float64) - weights
                perturbed = (weights + np.asarray(SCALES)[:, None, None] * delta).astype(weights.dtype)
                yield dict(network=network, source=source, source_fly=source_fly, target=target,
                           weights=weights, perturbed=perturbed, initial=initial, bias=bias, epg=epg,
                           readout=readout, offset=offset, cue_headings=cue_headings, profiles=profiles[source])


def radii_at_window(state, perturbed, lost):
    values = np.full(lost.shape, np.nan)
    for i, weights in enumerate(perturbed):
        eligible = np.flatnonzero(~lost[i])
        if not len(eligible):
            continue
        masks, ids = np.unique(state[i, eligible] > 0, axis=0, return_inverse=True)
        radii = [perturbed_radii(weights[None], mask)[0] for mask in masks]
        values[i, eligible] = np.asarray(radii)[ids]
    return values


def final_shapes(state, epg, profiles):
    with np.errstate(invalid="ignore"):
        activity = np.maximum(state[..., epg], 0).astype(np.float64)
        pb = [activity @ membership for membership in profiles]
    shape = np.full((len(SCALES), state.shape[1], 2), np.nan)
    finite = np.isfinite(state).all(axis=-1)
    for i in range(len(SCALES)):
        for j in np.flatnonzero(finite[0] & finite[i + 1]):
            shape[i, j] = [shape_correlation(side[i + 1, j], side[0, j]) for side in pb]
    return shape


def endpoint_classes(state, ratio, shape):
    diverged = ~np.isfinite(state).all(axis=-1)
    classes = np.full(ratio.shape, "shape_unavailable", dtype=object)
    in_range = np.isfinite(ratio) & (ratio >= 0.5) & (ratio <= 2)
    classes[in_range & np.isfinite(shape).all(axis=-1)] = "intact"
    classes[in_range & (shape < 0.7).any(axis=-1)] = "deformed"
    classes[ratio < 0.5] = "collapse"
    classes[ratio > 2] = "runaway"
    classes[diverged] = "diverged"
    return classes


def analyze_case(case):
    weights, perturbed, initial, bias, epg, readout, offset = (
        case[field] for field in ("weights", "perturbed", "initial", "bias", "epg", "readout", "offset")
    )
    matrices = np.concatenate((weights[None], perturbed), axis=0)
    state = np.broadcast_to(initial, (len(matrices), *initial.shape)).copy()
    decoded_at_offset, initial_amp = read_heading(initial, epg, readout, offset)
    start_activity = np.maximum(initial[:, epg], 0).astype(np.float64)
    changed = np.zeros((len(perturbed), *start_activity.shape), dtype=bool)
    lost = np.broadcast_to(~np.isfinite(initial_amp) | (initial_amp <= 0), state.shape[:2]).copy()
    evidence = []
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(1, LONG_STEPS + 1):
            if step <= WINDOWS[-1]:
                for _ in range(MICRO):
                    before = state[1:, :, epg] > 0
                    state = microstep(state, matrices, bias)
                    changed |= before != (state[1:, :, epg] > 0)
            else:
                state = advance(state, matrices, bias)
            _, amplitude = read_heading(state, epg, readout, offset)
            ratio = quotient(amplitude, initial_amp)
            lost |= (ratio < 0.5) | (ratio > 2) | ~np.isfinite(ratio) | ~np.isfinite(state).all(axis=-1)
            if step in WINDOWS:
                mask_fraction = quotient((changed * start_activity).sum(axis=-1), start_activity.sum(axis=-1))
                mask_fraction[lost[1:]] = np.nan
                rho = radii_at_window(state[1:], perturbed, lost[1:])
                evidence.append(pd.DataFrame(dict(
                    K=step, already_lost_by_K=lost[1:].ravel().copy(), control_lost_by_K=np.tile(lost[0], len(SCALES)),
                    epg_norm_ratio_K=ratio[1:].ravel(), rho_current=rho.ravel(),
                    epg_activity_mask_change=mask_fraction.ravel(),
                )))

    shape = final_shapes(state, epg, case["profiles"])
    classifications = endpoint_classes(state[1:], ratio[1:], shape)
    metadata = {field: case[field] for field in ("network", "source", "source_fly", "target")}
    headings = len(case["cue_headings"])
    outcome = pd.DataFrame(dict(
        analysis=LABEL, **metadata, scale=np.repeat(SCALES, headings),
        start=np.tile(np.arange(headings), len(SCALES)),
        cue_heading_rad=np.tile(case["cue_headings"], len(SCALES)),
        decoded_at_offset_rad=np.tile(decoded_at_offset, len(SCALES)),
        epg_norm_ratio200=ratio[1:].ravel(), control_epg_norm_ratio200=np.tile(ratio[0], len(SCALES)),
        control_lost200=np.tile(lost[0], len(SCALES)), h3_style_lost200=lost[1:].ravel(),
        shape_corr_left_pb200=shape[..., 0].ravel(), shape_corr_right_pb200=shape[..., 1].ravel(),
        classification=classifications.ravel(),
    ))
    outcome["log_scale"] = np.log(outcome.scale)
    starts = pd.concat([pd.concat([outcome, frame], axis=1) for frame in evidence], ignore_index=True)
    starts["eligible"] = (~starts.already_lost_by_K & ~starts.control_lost200
                          & starts.classification.isin(MULTI_CLASSES))
    starts["valid_features"] = np.isfinite(starts[list(FEATURES)]).all(axis=1)
    return starts


def estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, solver="lbfgs"))


def fit(train):
    if set(train.classification) != set(MULTI_CLASSES):
        raise ValueError("All three endpoint classes required in each training fold")
    model = estimator()
    model.fit(train[list(FEATURES)], train.classification)
    return model


def oof_predictions(starts):
    data = starts.loc[starts.eligible].copy()
    for name in MULTI_CLASSES:
        data[f"prob_{name}"] = np.nan
    train_counts = {}
    for K, group in data.groupby("K"):
        for fly, cohort in group.groupby("source_fly"):
            train = group.loc[group.valid_features & group.source_fly.ne(fly)]
            test = cohort.loc[cohort.valid_features]
            model = fit(train)
            if len(test):
                p = model.predict_proba(test[list(FEATURES)])
                for i, name in enumerate(model.classes_):
                    data.loc[test.index, f"prob_{name}"] = p[:, i]
            train_counts[K, fly] = len(train)
    data["prob_pooled"] = data.prob_collapse + data.prob_runaway
    return data, train_counts


def score_table(predictions, train_counts):
    rows = []
    for K, window in predictions.groupby("K"):
        for evaluation_fly, fly_rows in [("pooled", window), *window.groupby("source_fly")]:
            scaled = [(scale, fly_rows.loc[fly_rows.scale.eq(scale)]) for scale in SCALES]
            for scale, group in [("all", fly_rows), *scaled]:
                for predictor in PREDICTORS:
                    for failure in CONTRASTS:
                        field = f"prob_{failure}" if predictor == "multinomial_oof" else predictor
                        rows.append(dict(
                            analysis=LABEL, K=int(K), scale=scale, predictor=predictor,
                            evaluation_source_fly=evaluation_fly, failure=failure,
                            n_train=train_counts.get((K, evaluation_fly)) if predictor == "multinomial_oof" else None,
                            **auc_record(group, field, failure),
                        ))
    return pd.DataFrame(rows)


def counts_table(starts):
    counts = starts.assign(
        n_other_outcomes=~starts.classification.isin(MULTI_CLASSES),
        n_eligible_unscored=starts.eligible & ~starts.valid_features,
    )
    return counts.groupby(["K", "scale"]).agg(
        n_total=("start", "size"), n_already_lost_by_K=("already_lost_by_K", "sum"),
        n_control_lost200=("control_lost200", "sum"), n_other_outcomes=("n_other_outcomes", "sum"),
        n_eligible=("eligible", "sum"), n_eligible_unscored=("n_eligible_unscored", "sum"),
    ).reset_index().assign(analysis=LABEL)


def select_and_freeze(starts, aucs):
    # Give each development source fly equal weight, using its across-scale
    # any-loss vs intact AUC. All windows must have the same valid fly set.
    eligible = aucs.loc[aucs.predictor.eq("multinomial_oof") & aucs.failure.eq("pooled")
                        & aucs.scale.eq("all") & aucs.evaluation_source_fly.ne("pooled")]
    wide = eligible.pivot(index="K", columns="evaluation_source_fly", values="auc")
    common = wide.dropna(axis=1)
    if common.shape != (len(WINDOWS), 4):
        raise ValueError("K selection requires an any-loss AUC for each development fly at every K")
    means = common.mean(axis=1)
    best = means.max()
    K = int(means.loc[means.ge(best - SELECTION_TOLERANCE - 1e-12)].index.min())
    selection = pd.DataFrame(dict(
        K=means.index, mean_source_fly_auc=means.to_numpy(), delta_from_best=(best - means).to_numpy(),
        within_tolerance=means.ge(best - SELECTION_TOLERANCE - 1e-12).to_numpy(),
        selected=means.index == K, analysis=LABEL,
    ))
    train = starts.loc[starts.K.eq(K) & starts.eligible & starts.valid_features]
    model = fit(train)
    scaler = model.named_steps["standardscaler"]
    logistic = model.named_steps["logisticregression"]
    frozen = dict(
        schema_version=1, analysis=LABEL, purpose="Development-only X2b model", K=K,
        feature_order=list(FEATURES), classes=logistic.classes_.tolist(),
        coefficients=logistic.coef_.tolist(), intercept=logistic.intercept_.tolist(),
        scaler=dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist()),
        probability_link="softmax", any_loss_classes=["collapse", "runaway"],
        score_direction="Larger score predicts the named failure",
        protocol=dict(
            cue_steps=CUE_STEPS, micro_steps_per_model_step=MICRO, perturb_at="cue_offset",
            endpoint_model_step=LONG_STEPS, scales=SCALES, alpha=ALPHA,
            label_rule="X2 PB half profile taxonomy and endpoint norm relative to cue offset",
            training_eligibility="No loss by K, intact control through 200, known intact/collapse/runaway endpoint",
            mask_feature="Initial rectified EPG activity fraction in units which changed sign in micro-steps 1 through 2K",
            radius_feature="Spectral radius of the micro-step row Jacobian with perturbed weights and the start's current mask at K",
            scale_feature="Natural log of transplant scale",
        ),
        selection=dict(
            metric="Mean across the four leave-one-source-fly-out, across-scale any-loss AUCs",
            tolerance=SELECTION_TOLERANCE, scores={int(k): float(v) for k, v in means.items()},
        ),
        model=dict(solver="lbfgs", regularization="L2", C=logistic.C, sklearn_version=sklearn.__version__),
        training_rows=len(train), development_networks=sorted(starts.network.unique()),
        networks_with_training_rows=sorted(train.network.unique()),
        training_rows_by_class={label: int(count) for label, count in train.classification.value_counts().items()},
    )
    # Validate that the JSON alone reproduces the fitted probabilities.
    probe = train[list(FEATURES)].iloc[:64].to_numpy()
    scores = (probe - np.asarray(frozen["scaler"]["mean"])) / frozen["scaler"]["scale"]
    logits = scores @ np.asarray(frozen["coefficients"]).T + frozen["intercept"]
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    np.testing.assert_allclose(exp / exp.sum(axis=1, keepdims=True), model.predict_proba(
        train[list(FEATURES)].iloc[:64]), atol=1e-12, rtol=0)
    return selection, frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, data in enumerate(pool.map(analyze_case, cue_cases(args.smoke)), start=1):
            frames.append(data)
            if args.smoke or i % 12 == 0:
                print(f"{LABEL} X2b completed {i} pairs", flush=True)
    starts = pd.concat(frames, ignore_index=True)
    counts = counts_table(starts)
    if args.smoke:
        print(counts.to_string(index=False))
        return
    if len(starts) != 108 * 64 * 4 * len(WINDOWS) or starts.duplicated([*KEY, "K"]).any():
        raise ValueError("Incomplete X2b roster")
    predictions, train_counts = oof_predictions(starts)
    aucs = score_table(predictions, train_counts)
    selection, model = select_and_freeze(starts, aucs)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("starts", starts), ("exclusions", counts), ("auc", aucs),
                       ("oof_predictions", predictions[[*KEY, "K", "source_fly", "classification",
                                                        "prob_intact", "prob_collapse", "prob_runaway", "prob_pooled"]]),
                       ("selection", selection)):
        data.assign(analysis=LABEL).to_csv(args.out / f"x2b_{name}.csv", index=False)
    (args.out / "x2b_frozen_model.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")

    pooled = aucs.loc[aucs.evaluation_source_fly.eq("pooled") & aucs.scale.ne("all")]
    selected_fold = aucs.loc[aucs.K.eq(model["K"]) & aucs.predictor.eq("multinomial_oof")
                             & aucs.evaluation_source_fly.ne("pooled") & aucs.scale.eq("all")]
    summary = (
        "EXPLORATORY X2b on the 18 H3 development networks\n"
        "The original source weights drive the five-step ER cue. The mapped perturbation starts at cue offset, "
        "and scores are computed from the resulting first K model steps. Endpoints are regenerated at 200 steps "
        "on those same trajectories. The radius uses each start's mask at K, and sign flips are weighted by initial "
        "rectified EPG activity. Scales are standardized on the natural log scale for the multinomial.\n"
        "Starts with an amplitude excursion outside [0.5, 2] relative to cue offset, or a nonfinite state, by K "
        "are excluded. We also exclude controls with an amplitude excursion or nonfinite state through 200 and "
        "deformed, diverged or unresolved endpoints. Class labels use the X2 PB profiles and the final amplitude "
        "ratio, so pooled loss is collapse or runaway. The exclusion counts can overlap.\n"
        "The multinomial uses the current radius, sign-flip score and log(s). Scaling and fitting within each "
        "cross-validation fold use only the other three development flies. To pick K, the across-scale any-loss "
        "AUCs are averaged equally over the four omitted development flies. The smallest K within 0.02 of the "
        "best mean is refit on all eligible development starts.\n\n"
        + counts.to_string(index=False) + "\n\nK selection\n" + selection.to_string(index=False)
        + "\n\nPer-scale AUCs, pooled over starts\n"
        + pooled.pivot(index=["K", "scale", "predictor"], columns="failure", values="auc").round(3).to_string()
        + "\n\nSelected K, leave-one-source-fly-out AUCs across scales\n"
        + selected_fold.pivot(index="evaluation_source_fly", columns="failure", values="auc").round(3).to_string()
        + f"\n\nFrozen model uses K = {model['K']}, {model['training_rows']} eligible starts "
        + f"from {len(model['networks_with_training_rows'])} development networks.\n"
    )
    summary = "\n".join(line.rstrip() for line in summary.splitlines()) + "\n"
    (args.out / "x2b_summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
