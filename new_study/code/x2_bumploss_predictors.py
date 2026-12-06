"""EXPLORATORY X2 on the archived H3 development roster.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 from new_study/. A work
directory retains independently validated source-target files for restart.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigvals, svdvals
from scipy.sparse.linalg import LinearOperator, eigsh
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from confirm_h1_h3 import NETWORK_DIR, OUTPUT_DIR
from drift_check1 import ALPHA, LONG_STEPS, MICRO, STUDY_DIR, advance, read_heading
from drift_check1c import auc
from glom_avg_distances import glomerulus
from x1_bumploss_types import LABEL, SCALES, cases, relative_heading, shape_correlation, starts_frame, verify_overlap
from x3_linear_response_check import microstep, norm, quotient

EARLY_STEPS = 20
POWER_LIMIT = 50
SPECTRAL_TOL = 1e-8
FAILURES = ("collapse", "runaway", "deformed")
MULTI_CLASSES = ("intact", "collapse", "runaway")
PREDICTORS = (
    "rho_max", "rho_abs_distance_to_one", "rho_perturbed_endpoint",
    "max_transient_growth", "epg_activity_mask_change20", "bilinear_ratio20",
)
FEATURES = ("rho_max", "rho_abs_distance_to_one", "max_transient_growth", "epg_activity_mask_change20")
KEY = ["network", "target", "scale", "start"]


def pb_profiles(source, epg, lookup):
    neurons = pd.read_csv(NETWORK_DIR / source / "subnetwork_neurons.csv", dtype={"bodyId": str}).loc[epg]
    version = {"mcns_neuprint": "mcns", "fafb_unfiltered": "fafb", "fafb_buhmann": "fafb"}.get(source, source)
    supplements = lookup.get(version, {})
    rows = []
    for row in neurons.itertuples(index=False):
        item = supplements.get(row.bodyId)
        label = glomerulus(getattr(row, "instance", None))
        evidence = "network_instance" if label else "unavailable"
        if not label and item is not None:
            label = glomerulus(item.instance)
            evidence = item.evidence
        if label and (len(label) != 2 or label[0] not in "LR"):
            raise ValueError(f"{source} EPG {row.bodyId} has an ambiguous PB label {label}")
        rows.append(dict(analysis=LABEL, source=source, body_id=row.bodyId, pb_glomerulus=label,
                         label_evidence=evidence))
    table = pd.DataFrame(rows)
    groups = []
    for side in "LR":
        membership = np.column_stack([table.pb_glomerulus.eq(f"{side}{j}") for j in range(1, 10)])
        counts = membership.sum(axis=0)
        if (counts == 0).any():
            raise ValueError(f"{source} has an unlabelled PB glomerulus on side {side}")
        groups.append(membership / counts)
    return groups, table


def replay(ring, perturbed):
    matrices = np.concatenate((ring.weights[None], perturbed), axis=0)
    state = np.broadcast_to(ring.states, (len(matrices), *ring.states.shape)).copy()
    _, starting_amp = read_heading(ring.states, ring.epg, ring.readout, ring.offset)
    start_activity = np.maximum(ring.states[:, ring.epg], 0).astype(np.float64)
    changed = np.zeros((len(perturbed), *start_activity.shape), dtype=bool)
    lost = np.broadcast_to(starting_amp <= 0, state.shape[:2]).copy()
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(1, LONG_STEPS + 1):
            if step <= EARLY_STEPS:
                for micro in range(1, MICRO + 1):
                    if step == EARLY_STEPS and micro == MICRO:
                        control, treated = state[0].astype(np.float64), state[1:].astype(np.float64)
                        dh = treated - control
                        masked = dh * (control > 0)
                        delta = perturbed.astype(np.float64) - ring.weights
                        linear = (1 - ALPHA) * dh + ALPHA * (masked @ ring.weights)
                        forcing = ALPHA * (np.maximum(control, 0) @ delta)
                        bilinear = quotient(norm(ALPHA * (masked @ delta)), norm(linear) + norm(forcing))
                    before = state[1:, :, ring.epg] > 0
                    state = microstep(state, matrices, ring.bias)
                    changed |= before != (state[1:, :, ring.epg] > 0)
                if step == EARLY_STEPS:
                    fraction = quotient((changed * start_activity).sum(axis=-1), start_activity.sum(axis=-1))
                    fraction[~np.isfinite(state[1:]).all(axis=-1)] = np.nan
            else:
                state = advance(state, matrices, ring.bias)
            angle, amplitude = read_heading(state, ring.epg, ring.readout, ring.offset)
            ratio = quotient(amplitude, starting_amp)
            lost |= (ratio < 0.5) | (ratio > 2) | ~np.isfinite(ratio)
    return state, angle, ratio, lost, fraction, bilinear


def action_norm(top, decay, initial, n_active):
    n = top.shape[1]

    def gram(vector):
        result = top.T @ (top @ vector)
        result[n_active:] += decay**2 * vector[n_active:]
        return result

    operator = LinearOperator((n, n), matvec=gram, dtype=np.float64)
    value, vector = eigsh(operator, k=1, which="LA", v0=initial, tol=SPECTRAL_TOL)
    return np.sqrt(max(float(value[0]), 0)), vector[:, 0]


def stability(weights, active, validate=False):
    """Fixed endpoint-mask row Jacobian and its induced norms, n=1,...,50."""
    m = int(active.sum())
    decay = 1 - ALPHA
    if not m:
        return decay, decay, 1, 0.0 if validate else np.nan
    order = np.r_[np.flatnonzero(active), np.flatnonzero(~active)]
    top = ALPHA * weights[np.ix_(order[:m], order)].astype(np.float64)
    diagonal = np.arange(m)
    top[diagonal, diagonal] += decay
    square, cross = top[:, :m], top[:, m:]
    rho = max(np.abs(eigvals(square, check_finite=False)).max(), decay if m < len(order) else 0)
    powers = top.copy()
    initial = np.random.default_rng(0).standard_normal(len(order))
    vector = initial
    best, where = 0.0, 0
    worst_validation = 0.0
    for step in range(1, POWER_LIMIT + 1):
        diagonal_power = decay**step
        # The inactive block is diagonal. This is a safe upper bound on the
        # norm and saves a solve after strongly contracting powers.
        upper = np.sqrt(np.square(powers).sum() + (len(order) - m) * diagonal_power**2)
        solved = step == 1 or upper > best
        if solved:
            value, vector = action_norm(powers, diagonal_power, vector + 1e-3 * initial, m)
            if value > best:
                best, where = value, step
        if validate:
            full = np.zeros((len(order), len(order)))
            full[:m] = powers
            i = np.arange(m, len(order))
            full[i, i] = diagonal_power
            exact = svdvals(full, check_finite=False)[0]
            if solved:
                worst_validation = max(worst_validation, abs(exact - value) / max(exact, 1e-30))
            if exact > best * (1 + 1e-7):
                raise ValueError("Lanczos missed a larger transient norm")
        if step < POWER_LIMIT:
            powers = square @ powers
            powers[:, m:] += diagonal_power * cross
    if validate and worst_validation > 1e-7:
        raise ValueError(f"Transient norm disagrees with direct SVD: {worst_validation:.3g}")
    return rho, best, where, worst_validation if validate else np.nan


def endpoints(ring, target, perturbed, saved, profiles, prior, x3, verify_norm):
    state, angle, ratio, lost, mask_fraction, bilinear = replay(ring, perturbed)
    observed, control = relative_heading(angle, ring.theta)
    verify_overlap(observed, control, lost[1:], lost[0], ring, saved)
    np.testing.assert_array_equal(lost[1:].ravel(), prior.h3_bump_lost200)
    np.testing.assert_array_equal(np.tile(lost[0], len(SCALES)), prior.control_lost200)
    np.testing.assert_allclose(ratio[1:].ravel(), prior.epg_norm_ratio, rtol=2e-6, atol=2e-6, equal_nan=True)
    np.testing.assert_allclose(observed.ravel(), prior.observed_change200_rad, rtol=0, atol=2e-6, equal_nan=True)
    np.testing.assert_allclose(np.nanmedian(bilinear, axis=1), x3.median_bilinear_ratio, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(np.isfinite(bilinear).sum(axis=1), x3.n_valid)

    activity = np.maximum(state[..., ring.epg], 0).astype(np.float64)
    with np.errstate(invalid="ignore"):
        pb = [activity @ membership for membership in profiles]
    rows = []
    for i, scale in enumerate(SCALES):
        finite = np.isfinite(state[i + 1]).all(axis=-1) & np.isfinite(observed[i])
        unique, mask_ids = np.unique(state[i + 1, finite] > 0, axis=0, return_inverse=True)
        scores = np.full((len(ring.theta), 4), np.nan)
        for mask_id, active in enumerate(unique):
            scores[np.flatnonzero(finite)[mask_ids == mask_id]] = stability(
                perturbed[i], active, validate=verify_norm and mask_id == 0
            )
        for j in range(len(ring.theta)):
            amp = ratio[i + 1, j]
            shape = [np.nan, np.nan]
            if finite[j] and np.isfinite(state[0, j]).all():
                shape = [shape_correlation(side[i + 1, j], side[0, j]) for side in pb]
            if not finite[j]:
                classification = "diverged"
            elif amp < 0.5:
                classification = "collapse"
            elif amp > 2:
                classification = "runaway"
            elif np.isfinite(amp) and np.any(np.asarray(shape) < 0.7):
                classification = "deformed"
            elif np.isfinite(amp) and np.isfinite(shape).all():
                classification = "intact"
            else:
                classification = "shape_unavailable"
            rho, growth, power, svd_error = scores[j]
            rows.append(dict(
                classification=classification, epg_norm_ratio=amp,
                shape_corr_left_pb=shape[0], shape_corr_right_pb=shape[1],
                h3_bump_lost200=lost[i + 1, j], control_lost200=lost[0, j],
                rho_perturbed_endpoint=rho, max_transient_growth=growth,
                transient_peak_micro_step=power, transient_svd_max_relative_error=svd_error,
                epg_activity_mask_change20=mask_fraction[i, j], bilinear_ratio20=bilinear[i, j],
            ))
    inputs = starts_frame(ring, target, saved).reset_index(drop=True)
    np.testing.assert_array_equal(inputs[KEY].to_numpy(), prior[KEY].to_numpy())
    return pd.concat([inputs, pd.DataFrame(rows)], axis=1).assign(
        rho_max=prior.rho_max.to_numpy(), rho_abs_distance_to_one=(prior.rho_max - 1).abs().to_numpy())


def run_case(ring, target, perturbed, saved, profiles, prior, x3, out, verify_norm):
    table = endpoints(ring, target, perturbed, saved, profiles, prior, x3, verify_norm)
    temporary = out.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(out)
    return f"{ring.network} → {target}"


def auc_record(group, column, failure, contrast="versus_intact"):
    if failure == "pooled":
        selected = group
        score = group[column]
        positives = ~group.classification.eq("intact")
    else:
        selected = group if contrast == "one_vs_rest" else group.loc[group.classification.isin((failure, "intact"))]
        score = selected[column]
        positives = selected.classification.eq(failure)
    good = np.isfinite(score)
    values = score[good].to_numpy()
    labels = positives[good].to_numpy()
    return dict(auc=auc(labels, values), n_positive=int(labels.sum()), n_negative=int((~labels).sum()),
                n_unscored=int((~good).sum()))


def individual_auc(usable):
    rows = []
    for scale, group in usable.groupby("scale"):
        for predictor in PREDICTORS:
            for failure in (*FAILURES, "pooled"):
                rows.append(dict(analysis=LABEL, scale=scale, predictor=predictor, failure=failure,
                                 **auc_record(group, predictor, failure)))
    return pd.DataFrame(rows)


def multinomial(usable):
    data = usable.loc[usable.classification.isin(MULTI_CLASSES)].copy()
    data["valid_features"] = np.isfinite(data[list(FEATURES)]).all(axis=1)
    result, rows = [], []
    for fly, cohort in data.groupby("source_fly"):
        cohort = cohort.copy()
        train = data.loc[data.source_fly.ne(fly) & data.valid_features]
        test = cohort.loc[cohort.valid_features]
        if set(train.classification) != set(MULTI_CLASSES):
            raise ValueError(f"Cannot fit all three training classes omitting {fly}")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        model.fit(train[list(FEATURES)], train.classification)
        probability = pd.DataFrame(model.predict_proba(test[list(FEATURES)]), columns=model.classes_, index=test.index)
        for name in MULTI_CLASSES:
            cohort.loc[probability.index, f"prob_{name}"] = probability[name]
        cohort["prob_failure"] = cohort.prob_collapse + cohort.prob_runaway
        result.append(cohort[[*KEY, "source_fly", "classification", "valid_features", "prob_intact",
                              "prob_collapse", "prob_runaway", "prob_failure"]].copy())
        for scale, part in [("all", cohort), *cohort.groupby("scale")]:
            for failure in ("collapse", "runaway"):
                for contrast in ("versus_intact", "one_vs_rest"):
                    rows.append(dict(analysis=LABEL, held_out_source_fly=fly, scale=scale,
                                     failure=failure, contrast=contrast, n_train=len(train),
                                     **auc_record(part, f"prob_{failure}", failure, contrast)))
            rows.append(dict(analysis=LABEL, held_out_source_fly=fly, scale=scale,
                             failure="pooled", contrast="versus_intact", n_train=len(train),
                             **auc_record(part, "prob_failure", "pooled")))
    return pd.concat(result, ignore_index=True).assign(analysis=LABEL), pd.DataFrame(rows)


def process(args):
    prior = pd.read_csv(OUTPUT_DIR / "x1_starts.csv", float_precision="round_trip")
    x3 = pd.read_csv(OUTPUT_DIR / "x3_timing.csv", float_precision="round_trip")
    priors = {k: g.sort_values(["scale", "start"]).reset_index(drop=True)
              for k, g in prior.groupby(["network", "target"])}
    timings = {k: g.sort_values("scale") for k, g in x3.loc[x3.model_step.eq(EARLY_STEPS)].groupby(["network", "target"])}
    labels = pd.read_csv(STUDY_DIR / "raw/glom_instance_labels.csv", dtype={"bodyId": str})
    lookup = {name: {row.bodyId: row for row in table.itertuples(index=False)}
              for name, table in labels.groupby("dataset")}
    digest = sha256()
    code = Path(__file__).parent
    inputs = [Path(__file__), OUTPUT_DIR / "x1_starts.csv", OUTPUT_DIR / "x3_timing.csv",
              OUTPUT_DIR / "confirm_h1_h3.csv", OUTPUT_DIR / "stage4d_params.npz",
              STUDY_DIR / "raw/glom_instance_labels.csv"]
    inputs.extend(code / name for name in (
        "confirm_h1_h3.py", "drift_check1.py", "drift_check1c.py",
        "x1_bumploss_types.py", "x3_linear_response_check.py", "glom_avg_distances.py",
    ))
    for path in inputs:
        digest.update(path.read_bytes())
    scratch = args.work / digest.hexdigest()[:16]
    scratch.mkdir(parents=True, exist_ok=True)
    outputs, profiles, pending = [], {}, set()
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (ring, target, perturbed, saved) in enumerate(cases(args.smoke)):
            if ring.source not in profiles:
                profiles[ring.source] = pb_profiles(ring.source, ring.epg, lookup)
            key = ring.network, target
            out = scratch / f"{sha256(repr(key).encode()).hexdigest()[:16]}.csv"
            outputs.append(out)
            if out.exists():
                continue
            validate_norm = args.smoke or index % 27 == 0
            pending.add(pool.submit(run_case, ring, target, perturbed, saved, profiles[ring.source][0],
                                    priors[key], timings[key], out, validate_norm))
            if len(pending) >= args.workers * 2:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    print(f"{LABEL} X2 finished {future.result()} ({perf_counter() - started:.1f} s)", flush=True)
        for future in pending:
            print(f"{LABEL} X2 finished {future.result()} ({perf_counter() - started:.1f} s)", flush=True)
    starts = pd.concat([pd.read_csv(out, float_precision="round_trip") for out in outputs], ignore_index=True)
    pb = pd.concat([value[1] for value in profiles.values()], ignore_index=True)
    return starts, pb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--work", type=Path, required=True, help="Restartable work directory outside tracked outputs.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    starts, pb = process(args)
    if args.smoke:
        print(starts.groupby(["scale", "classification"]).size().to_string())
        print(f"Maximum audited Lanczos relative error: {starts.transient_svd_max_relative_error.max():.3g}")
        return
    if len(starts) != 18 * 6 * 4 * 64 or starts.duplicated(KEY).any() or starts.network.nunique() != 18:
        raise ValueError("Incomplete X2 development roster")
    counts = starts.groupby(["scale", "classification"]).size().rename("n_starts").reset_index().assign(analysis=LABEL)
    eligible = starts.loc[~starts.control_lost200 & starts.classification.isin(("intact", *FAILURES))]
    comparison = individual_auc(eligible)
    predictions, cv = multinomial(eligible)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("starts", starts), ("pb_labels", pb), ("counts", counts),
                        ("auc", comparison), ("multinomial_predictions", predictions), ("multinomial_auc", cv)):
        table.to_csv(args.out / f"x2_{name}.csv", index=False)

    pooled = comparison.pivot(index=["scale", "predictor"], columns="failure", values="auc")
    all_cv = cv.loc[cv.scale.eq("all") & cv.contrast.eq("versus_intact")]
    text = (
        "EXPLORATORY X2 bump-loss predictors on the 18 H3 development networks\n"
        "The endpoint EPG norm is relative to the ring start. For in-range norms, a shape correlation below 0.7 "
        "in either PB half is deformation. We averaged activity within each of the nine glomeruli per side and "
        "aligned each side to its own maximum before computing Pearson correlation. All glomeruli are covered. "
        "The FlyWire profiles use the 34 of 51 EPGs with archived PB labels transferred from published matches. "
        "Peak counts are unused. Undefined shape is reported when neither side establishes deformation.\n"
        "The signed score is the archived rho_max with larger values indicating higher predicted failure. "
        "The two endpoint stability scores use the fixed perturbed Jacobian at model step 200 for each start. "
        "Transient growth uses its largest singular norm over powers 1–50, with a Lanczos solve and "
        "direct-SVD spot checks. Endpoint-derived scores require the trajectory and are post-hoc diagnostics.\n"
        "The sign-flip score sums initial rectified EPG activity in neurons whose activation mask "
        "changed at least once within the first 20 model steps, divided by total initial EPG activity. "
        "The per-start X3 bilinear ratio is measured at micro-step 40, using its original denominator. "
        "The recreated per-unit medians and valid counts are checked against the saved X3 snapshot.\n"
        "Individual AUCs compare each failure type, or the three types pooled, against intact starts, "
        "with control-loss, divergence and unresolved shapes excluded. Empty comparisons are unavailable. "
        "The multinomial uses the two scores in (a), transient growth and weighted mask change, with "
        "L2-regularized logistic regression and training-fold-only standardization. Each fold holds out "
        "one of the four development source flies, fits across scales, and reports per-scale and overall AUCs.\n\n"
        + counts.pivot(index="scale", columns="classification", values="n_starts").fillna(0).to_string()
        + "\n\nIndividual AUCs\n" + pooled.round(3).to_string()
        + "\n\nMultinomial AUCs across scales, each failure versus intact\n"
        + all_cv.pivot(index="held_out_source_fly", columns="failure", values="auc").round(3).to_string() + "\n"
    )
    text = "\n".join(line.rstrip() for line in text.splitlines()) + "\n"
    (args.out / "x2_summary.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
