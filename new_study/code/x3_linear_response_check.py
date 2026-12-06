"""EXPLORATORY X3: verify the row Jacobian and quantify linear-response remainders."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from confirm_h1_h3 import drift_predictions
from drift_check1 import ALPHA, LONG_STEPS, MICRO, OUTPUT_DIR, advance, read_heading, wrap
from x1_bumploss_types import ARCHIVED, COHORT_KEYS, LABEL, SCALES, cases, relative_heading, starts_frame, verify_overlap

MICRO_STEPS = LONG_STEPS * MICRO
SNAPSHOTS = (1, 2, 5, 10, 20, 40, 100, 200, MICRO_STEPS)


def microstep(state, weights, bias):
    return (1 - ALPHA) * state + ALPHA * (np.maximum(state, 0) @ weights + bias)


def jacobian_check(ring):
    import torch

    torch.set_num_threads(1)
    weights = ring.weights.astype(np.float64)
    bias = ring.bias.astype(np.float64)
    weights_t, bias_t = torch.from_numpy(weights), torch.from_numpy(bias)
    eye = np.eye(len(weights))
    rows = []
    for start in np.linspace(0, len(ring.states) - 1, 5, dtype=int):
        state = ring.states[start].astype(np.float64)
        active = state > 0
        row_j = (1 - ALPHA) * eye + ALPHA * active[:, None] * weights
        h = torch.from_numpy(state)
        jac = torch.autograd.functional.jacobian(
            lambda x: (1 - ALPHA) * x + ALPHA * (x.relu() @ weights_t + bias_t), h, vectorize=True,
        ).numpy()
        # Perturb one coordinate into its own activation region. At zero use
        # the inactive-side derivative, which is also the Torch convention.
        step = np.where(active, 1e-4, -1e-4)
        fd = (microstep(state + step[:, None] * eye, weights, bias) - microstep(state, weights, bias)) / step[:, None]
        err_auto = np.max(np.abs(row_j - jac.T))
        err_fd = np.max(np.abs(row_j - fd))
        if err_auto > 1e-12 or err_fd > 1e-7:
            raise ValueError(f"X3 Jacobian mismatch at {ring.network}, start {start}")
        rows.append(dict(analysis=LABEL, network=ring.network, source=ring.source, start=start,
                         heading_rad=ring.theta[start], n_neurons=len(state), n_active=int(active.sum()),
                         n_at_zero=int((state == 0).sum()), finite_difference_step=abs(step[0]),
                         max_abs_autograd_error=err_auto, max_abs_finite_difference_error=err_fd))
    return pd.DataFrame(rows)


def norm(values):
    return np.linalg.norm(values, axis=-1)


def quotient(numerator, denominator):
    denominator = np.broadcast_to(denominator, numerator.shape)
    return np.divide(numerator, denominator, where=(denominator > 0) & np.isfinite(denominator),
                     out=np.full_like(denominator, np.nan))


def median_finite(values):
    values = np.asarray(values)
    good = values[np.isfinite(values)]
    return float(np.median(good)) if len(good) else np.nan


def measure_trajectory(ring, perturbed):
    matrices = np.concatenate((ring.weights[None], perturbed), axis=0)
    state = np.broadcast_to(ring.states, (len(matrices), *ring.states.shape)).copy()
    np.testing.assert_array_equal(microstep(microstep(state, matrices, ring.bias), matrices, ring.bias),
                                  advance(state, matrices, ring.bias))
    original = state > 0
    _, starting_amp = read_heading(ring.states, ring.epg, ring.readout, ring.offset)
    lost = np.broadcast_to(starting_amp <= 0, state.shape[:2]).copy()
    shape = state[1:].shape[:2]
    first = np.zeros(shape, dtype=int)
    first_relative = first.copy()
    first_control = np.zeros(shape[1], dtype=int)
    n_valid = first.copy()
    total_bilinear = np.zeros(shape)
    peak_bilinear = np.full(shape, np.nan)
    peak_mask = peak_bilinear.copy()
    peak_identity = peak_bilinear.copy()
    fixed_weights = ring.weights.astype(np.float64)
    moved_weights = perturbed.astype(np.float64)
    delta_weights = moved_weights - fixed_weights
    linear_delta = np.zeros_like(state[1:], dtype=np.float64)
    snapshots = []
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(1, MICRO_STEPS + 1):
            control, treated = state[0].astype(np.float64), state[1:].astype(np.float64)
            active = control > 0
            positive = np.maximum(control, 0)
            dh = treated - control
            masked_difference = dh * active
            linear_state = (1 - ALPHA) * dh + ALPHA * (masked_difference @ fixed_weights)
            forcing = ALPHA * (positive @ delta_weights)
            bilinear = ALPHA * (masked_difference @ delta_weights)
            mask_term = ALPHA * ((np.maximum(treated, 0) - positive - masked_difference) @ moved_weights)
            l_size = norm(linear_state) + norm(forcing)
            ratio = quotient(norm(bilinear), l_size)
            mask_ratio = quotient(norm(mask_term), l_size)
            linear_delta = (1 - ALPHA) * linear_delta + ALPHA * ((linear_delta * active) @ fixed_weights) + forcing

            state = microstep(state, matrices, ring.bias)
            active_after = state > 0
            control_finite = np.isfinite(state[0]).all(axis=-1)
            treated_finite = np.isfinite(state[1:]).all(axis=-1)
            for timing, flipped, good in (
                (first, (active_after[1:] != original[1:]).any(axis=-1), treated_finite),
                (first_relative, (active_after[1:] != active_after[0]).any(axis=-1), treated_finite & control_finite),
                (first_control, (active_after[0] != original[0]).any(axis=-1), control_finite),
            ):
                timing[(timing == 0) & flipped & good] = step

            control_end, treated_end = state[0].astype(np.float64), state[1:].astype(np.float64)
            residual = treated_end - control_end - (linear_state + forcing + bilinear + mask_term)
            identity = quotient(norm(residual), norm(treated_end) + norm(control_end))
            peak_identity = np.fmax(peak_identity, np.where(np.isfinite(identity), identity, np.nan))
            good = np.isfinite(ratio)
            n_valid += good
            total_bilinear += np.where(good, ratio, 0)
            peak_bilinear = np.fmax(peak_bilinear, np.where(good, ratio, np.nan))
            peak_mask = np.fmax(peak_mask, np.where(np.isfinite(mask_ratio), mask_ratio, np.nan))
            if step in SNAPSHOTS:
                for i, scale in enumerate(SCALES):
                    snapshots.append(dict(scale=scale, micro_step=step, model_step=step / MICRO,
                                          n_valid=int(good[i].sum()), median_bilinear_ratio=median_finite(ratio[i]),
                                          median_mask_ratio=median_finite(mask_ratio[i])))
            if step % MICRO == 0:
                angle, amplitude = read_heading(state, ring.epg, ring.readout, ring.offset)
                amplitude_ratio = quotient(amplitude, starting_amp)
                lost |= (amplitude_ratio < 0.5) | (amplitude_ratio > 2) | ~np.isfinite(amplitude_ratio)
        angle, _ = read_heading(state, ring.epg, ring.readout, ring.offset)
        linear_angle, _ = read_heading(state[0] + linear_delta, ring.epg, ring.readout, ring.offset)
        linear_error = np.abs(wrap(linear_angle - angle[1:]))
        dh_end = state[1:].astype(np.float64) - state[0]
        state_error = quotient(norm(linear_delta - dh_end), norm(dh_end))

    finite_identity = peak_identity[np.isfinite(peak_identity)]
    if not len(finite_identity) or finite_identity.max() > 2e-6:
        raise ValueError(f"X3 piecewise-affine identity exceeds float32 tolerance for {ring.network}")
    metrics = dict(
        first_perturbed_mask_exit_micro=np.where(first > 0, first, np.nan).ravel(),
        first_perturbed_mask_exit_step=np.where(first > 0, first / MICRO, np.nan).ravel(),
        first_relative_mask_change_micro=np.where(first_relative > 0, first_relative, np.nan).ravel(),
        first_control_mask_exit_micro=np.tile(np.where(first_control > 0, first_control, np.nan), len(SCALES)),
        n_finite_bilinear_ratios=n_valid.ravel(),
        mean_bilinear_ratio=quotient(total_bilinear, n_valid.astype(float)).ravel(),
        max_bilinear_ratio=peak_bilinear.ravel(), max_mask_remainder_ratio=peak_mask.ravel(),
        max_identity_relative_residual=peak_identity.ravel(),
        moving_baseline_linear_error_rad=linear_error.ravel(), moving_baseline_state_relative_error=state_error.ravel(),
    )
    return angle, lost, pd.DataFrame(metrics), pd.DataFrame(snapshots)


def analyze_case(ring, target, perturbed, saved):
    angle, lost, measures, timing = measure_trajectory(ring, perturbed)
    observed, control = relative_heading(angle, ring.theta)
    verify_overlap(observed, control, lost[1:], lost[0], ring, saved)
    posthoc, _ = drift_predictions(ring, perturbed[len(ARCHIVED):])
    predicted = np.r_[saved.predicted_change200.to_numpy().reshape(len(ARCHIVED), -1), posthoc]
    rows = starts_frame(ring, target, saved).assign(
        predicted_change200_rad=predicted.ravel(), observed_change200_rad=observed.ravel(),
        frozen_linear_response_error_rad=np.abs(wrap(observed - predicted)).ravel(),
        h3_bump_lost200=lost[1:].ravel(), control_lost200=np.tile(lost[0], len(SCALES)),
        diverged=~np.isfinite(observed.ravel()),
    )
    timing = timing.assign(analysis=LABEL, network=ring.network, source=ring.source,
                           source_fly=saved.source_fly.iat[0], target=target)
    return pd.concat([rows, measures], axis=1), timing


def summarize(trajectories):
    predictors = ("mean_bilinear_ratio", "first_perturbed_mask_exit_micro", "first_relative_mask_change_micro")
    outcomes = ("frozen_linear_response_error_rad", "moving_baseline_linear_error_rad")
    rows, scales = [], []
    for scale, group in trajectories.groupby("scale"):
        eligible = group.loc[~group.control_lost200 & ~group.diverged]
        intact = eligible.loc[~eligible.h3_bump_lost200]
        for cohort, data in (("control_intact", eligible), ("both_intact", intact)):
            scales.append(dict(scale=scale, cohort=cohort, n_starts=len(data),
                               median_mean_bilinear_ratio=median_finite(data.mean_bilinear_ratio),
                               median_max_bilinear_ratio=median_finite(data.max_bilinear_ratio),
                               median_first_exit_micro=median_finite(data.first_perturbed_mask_exit_micro),
                               median_first_relative_change_micro=median_finite(data.first_relative_mask_change_micro),
                               n_no_observed_exit=int(data.first_perturbed_mask_exit_micro.isna().sum()),
                               median_frozen_error_rad=median_finite(data.frozen_linear_response_error_rad),
                               median_moving_baseline_error_rad=median_finite(data.moving_baseline_linear_error_rad)))
            for outcome in outcomes:
                for predictor in predictors:
                    usable = data[[predictor, outcome]].copy()
                    if predictor.startswith("first_"):
                        usable[predictor] = usable[predictor].fillna(MICRO_STEPS + 1)
                    usable = usable.loc[np.isfinite(usable).all(axis=1)]
                    correlation = spearmanr(usable[predictor], usable[outcome]).statistic if (
                        usable[predictor].nunique() > 1 and usable[outcome].nunique() > 1) else np.nan
                    rows.append(dict(scale=scale, cohort=cohort, predictor=predictor, outcome=outcome,
                                     n_starts=len(usable), spearman_rho=correlation))
    return pd.DataFrame(scales).assign(analysis=LABEL), pd.DataFrame(rows).assign(analysis=LABEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    jac, frames, snapshots = None, [], []
    network = None
    for ring, target, perturbed, saved in cases(args.smoke):
        if jac is None:
            jac = jacobian_check(ring)
        if ring.network != network:
            network = ring.network
            print(f"{LABEL} X3 processing {network}", flush=True)
        rows, timing = analyze_case(ring, target, perturbed, saved)
        frames.append(rows)
        snapshots.append(timing)
    trajectories = pd.concat(frames, ignore_index=True)
    timing = pd.concat(snapshots, ignore_index=True)
    scales, correlations = summarize(trajectories)
    print(jac.to_string(index=False))
    print(scales.loc[scales.cohort.eq("both_intact")].to_string(index=False))
    if args.smoke:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("jacobian", jac), ("trajectories", trajectories), ("timing", timing),
                        ("scales", scales), ("correlations", correlations)):
        table.to_csv(args.out / f"x3_{name}.csv", index=False)
    (args.out / "x3_summary.txt").write_text(
        "EXPLORATORY X3 linear-response diagnostics\n"
        "The row Jacobian was compared with the transpose of the autograd Jacobian and with "
        "one-sided in-region coordinate differences at five evenly spaced starts of the first archived ring.\n"
        "At each micro-step, D is the contemporaneous unperturbed mask. The bilinear numerator is "
        "the norm of alpha times (dh * D) @ dW. The denominator is the sum of the norms of dh @ J and the "
        "linear forcing alpha * ReLU(h) @ dW. The mask remainder uses the difference between the actual "
        "rectified change and dh * D, multiplied by the perturbed weights. The exact identity is checked "
        "against the float32 model trajectory.\n"
        "Mask exit compares with the initial perturbed mask. Relative mask change compares with the "
        "control at the same micro-step. Two micro-steps make one model step. Missing event times are "
        "right-censored beyond micro-step 400 and ranked at 401 only for the exploratory correlations.\n"
        "Circular error is scored against both the frozen phase prediction and a first-order state "
        "response along the moving control. Saved frozen predictions are used at 0.02 and 0.05. "
        "The other scales use the identical frozen predictor. Correlations over starts are descriptive.\n\n"
        + jac.to_string(index=False) + "\n\n"
        + scales.loc[scales.cohort.eq("both_intact")].to_string(index=False) + "\n\n"
        + correlations.loc[correlations.cohort.eq("both_intact")].to_string(index=False) + "\n"
    )


if __name__ == "__main__":
    main()
