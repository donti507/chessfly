"""CONFIRMATORY P3. Apply the committed X2b predictor without fitting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import subprocess

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from confirm_h1_h3 import source_fly
from drift_check1 import SETTLE_STEPS, VERSIONS, wrap
from integration_addendum_b import FITS, PROTOCOL, checkpoint_path, identity_for, read_states
from x2b_early_warning import (
    ALPHA, CUE_STEPS, FEATURES, LONG_STEPS, MICRO, NETWORK_DIR, N_HEADINGS, OUTPUT_DIR,
    PARAMETERS, SCALES, STUDY_DIR, advance, endpoint_classes, final_shapes, load_maps, load_wirings,
    microstep, pb_profiles, perturbed_radii, quotient, radii_at_window, read_heading, target_in_source_order,
)

CONFIRMATORY = "CONFIRMATORY"
FROZEN_COMMIT = "82b92d915f0a970d2b8bb702563a25838b5f36e8"
FROZEN_PATH = OUTPUT_DIR / "x2b_frozen_model.json"
PREREGISTRATION = STUDY_DIR / "PREREGISTRATION_P3.md"
SET_N_PARAMS = OUTPUT_DIR / "stage4d_params.npz"
SET_N_SCREEN = STUDY_DIR / "raw/stage4d_results.csv"
SET_B_GATE = OUTPUT_DIR / "addB_gate.csv"
K = 10
OWN_ERROR_LIMIT = 80.0
CLUSTERS = ("mcns", "hemibrain", "fafb", "banc")
RESAMPLES = 2000
BOOTSTRAP_SEED = 0
N_TEST = 2000
SCREEN_SEED = 1001
SCREEN_STEPS = 40
CLASSES = ("collapse", "intact", "runaway")
H1_CRITERION = 0.75
H1_MIN_EVENTS = 100
H2_CRITERIA = {"runaway": 0.80, "collapse": 0.75}
H2_MIN_EVENTS = 30


def git(*args):
    return subprocess.check_output(["git", "-C", str(STUDY_DIR.parent), *args])


def committed_inputs(expected):
    path = Path(__file__).resolve().relative_to(STUDY_DIR.parent).as_posix()
    revision = git("log", "-1", "--format=%H", "--", path).decode().strip()
    if revision != expected or not revision or git("show", f"{revision}:{path}") != Path(__file__).read_bytes():
        raise SystemExit("STOP: use the intact committed confirmatory script and its full recorded hash.")
    if git("status", "--porcelain", "--", path):
        raise SystemExit("STOP: the confirmatory script has staged or unstaged changes.")
    for candidate in (FROZEN_PATH, STUDY_DIR / "code/x2b_early_warning.py"):
        relative = candidate.relative_to(STUDY_DIR.parent).as_posix()
        if git("show", f"{FROZEN_COMMIT}:{relative}") != candidate.read_bytes():
            raise SystemExit(f"STOP: {relative} does not match the frozen X2b commit.")
    if git("show", f"{revision}:{PREREGISTRATION.relative_to(STUDY_DIR.parent).as_posix()}") != PREREGISTRATION.read_bytes():
        raise SystemExit("STOP: the local preregistration differs from the pre-run commit.")
    frozen = json.loads(FROZEN_PATH.read_text())
    contract = frozen["protocol"]
    if (frozen["K"] != K or tuple(frozen["feature_order"]) != FEATURES
            or tuple(frozen["classes"]) != CLASSES or tuple(contract["scales"]) != SCALES
            or contract["cue_steps"] != CUE_STEPS or contract["micro_steps_per_model_step"] != MICRO
            or contract["endpoint_model_step"] != LONG_STEPS or contract["alpha"] != ALPHA
            or contract["perturb_at"] != "cue_offset" or frozen["probability_link"] != "softmax"):
        raise SystemExit("STOP: P3 and the frozen model contract differ.")
    return frozen


def load_set_n():
    screen = pd.read_csv(SET_N_SCREEN, float_precision="round_trip")
    screen = screen.loc[screen.own & screen.condition.eq("clean") & screen.level.eq(0.5)
                        & screen.gains.eq("neuron") & screen.source.eq(screen.target)]
    screen = screen.set_index(["source", "seed"], verify_integrity=True).test40
    expected = {(source, seed) for source in VERSIONS for seed in range(3)}
    if set(screen.index) != expected or not np.isfinite(screen).all():
        raise ValueError("Set N must have 21 finite archived own-wiring Stage 4d screens.")
    models = {}
    with np.load(SET_N_PARAMS, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in PARAMETERS}
        for index, name in enumerate(archive["conds"]):
            source, gain_type, seed, noise = name.split("|")
            if float(noise) != 0.5:
                continue
            key = source, int(seed)
            if gain_type != "neuron" or key in models or key not in expected:
                raise ValueError(f"Unexpected Set N archive entry {name}")
            models[key] = dict(set="N", network=name, source=source, source_fly=source_fly(source),
                               seed=int(seed), parameters={field: values[index] for field, values in arrays.items()},
                               archived_own40_deg=float(screen.at[key]), best_update=None)
    if set(models) != expected:
        raise ValueError("Set N is missing an archived fit.")
    return list(models.values())


def load_set_b(checkpoints):
    gate = pd.read_csv(SET_B_GATE).set_index(["wiring", "seed"], verify_integrity=True)
    if set(gate.index) != set(FITS):
        raise ValueError("Set B requires all ten archived Addendum B fits.")
    states = read_states(checkpoints, {key: identity_for(NETWORK_DIR, *key, PROTOCOL) for key in FITS})
    models = []
    for (source, seed), state in states.items():
        best_update = int(gate.at[(source, seed), "best_update"])
        if (state is None or state["update"] != PROTOCOL.updates or state["best_params"] is None
                or state["best_update"] != best_update or state["gate"] is None
                or state["gate"]["best_update"] != best_update):
            raise ValueError(f"Set B checkpoint missing or inconsistent for {source} seed {seed}.")
        parameters = {field: state["best_params"][field].detach().cpu().numpy() for field in PARAMETERS}
        models.append(dict(set="B", network=f"addB|{source}|{seed}", source=source, source_fly=source_fly(source),
                           seed=seed, parameters=parameters, archived_own40_deg=None, best_update=best_update))
    return models


def cue_states(headings, weights, bias, cue_weights, er):
    cue = np.column_stack((np.cos(headings), np.sin(headings), np.ones_like(headings)))
    stimulus = (cue @ cue_weights) * er + bias
    state = np.zeros_like(stimulus)
    for _ in range(CUE_STEPS):
        state = advance(state, weights, stimulus)
    return state


def screen_set_b(weights, bias, cue_weights, er, epg, readout, offset):
    """Stage 4d test40 uses 2,000 seed-1001 headings, with 35 post-cue samples."""
    headings = np.random.default_rng(SCREEN_SEED).uniform(-np.pi, np.pi, N_TEST).astype(np.float32)
    errors = []
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, N_TEST, 500):
            cue = headings[start:start + 500]
            state = cue_states(cue, weights, bias, cue_weights, er)
            for _ in range(SCREEN_STEPS - CUE_STEPS):
                state = advance(state, weights, bias)
                theta, _ = read_heading(state, epg, readout, offset)
                errors.append(np.rad2deg(np.abs(wrap(theta - cue))))
    return float(np.mean(errors))


def prepare(models, wirings):
    """Finish all own-wiring screens before constructing a perturbation."""
    included, screens = [], []
    for model in models:
        source = model["source"]
        normalized, groups, _ = wirings[source]
        n = len(groups)
        p = model["parameters"]
        er, pen, epg = groups == "ER", groups == "PEN", groups == "EPG"
        gain = np.exp(p["g_neuron"][:n])[:, None]
        weights = normalized * gain
        bias = p["bc"][:n] * er + p["bv"][:n] * pen
        cue_weights = p["Wc"][:, :n]
        readout, offset = p["R"][:n][epg], p["r"]
        identity = {key: model[key] for key in ("set", "network", "source", "source_fly", "seed", "best_update")}
        own40 = model["archived_own40_deg"]
        if own40 is None:
            # A zero velocity makes the trained velocity input identically zero.
            own40 = screen_set_b(weights, bias, cue_weights, er, epg, readout, offset)
        passed = bool(np.isfinite(own40) and own40 <= OWN_ERROR_LIMIT)
        screens.append(dict(analysis=CONFIRMATORY, **identity, own_test40_deg=own40,
                            screen="included" if passed else "excluded", threshold_deg=OWN_ERROR_LIMIT,
                            screen_input="archived_stage4d" if model["set"] == "N" else "stage4d_hold_trials_velocity_zero",
                            exclusion_reason="" if passed else "nonfinite_test40" if not np.isfinite(own40) else "test40_gt_80"))
        if passed:
            included.append(dict(**identity, weights=weights, gain=gain, bias=bias, cue_weights=cue_weights,
                                 er=er, epg=epg, readout=readout, offset=offset))
    table = pd.DataFrame(screens)
    print(table[["set", "network", "own_test40_deg", "screen", "exclusion_reason"]].to_string(index=False), flush=True)
    return included, table


def cases(included, wirings):
    counts = {name: len(data[0]) for name, data in wirings.items()}
    maps = load_maps(NETWORK_DIR)
    labels = pd.read_csv(STUDY_DIR / "raw/glom_instance_labels.csv", dtype={"bodyId": str})
    lookup = {name: {row.bodyId: row for row in table.itertuples(index=False)} for name, table in labels.groupby("dataset")}
    profiles = {}
    cue_headings = np.linspace(-np.pi, np.pi, N_HEADINGS + 1, dtype=np.float32)[:-1]
    for net in included:
        source = net["source"]
        if source not in profiles:
            profiles[source] = pb_profiles(source, net["epg"], lookup)[0]
        weights, bias = net["weights"], net["bias"]
        initial = cue_states(cue_headings, weights, bias, net["cue_weights"], net["er"])
        # H3 used the maximum spectral radius over the old ring masks,
        # after 300 further model steps of unperturbed settling.
        settled = initial
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(SETTLE_STEPS):
                settled = advance(settled, weights, bias)
        masks = np.unique(settled > 0, axis=0)
        n_h3_nonfinite = int((~np.isfinite(settled).all(axis=-1)).sum())
        for target in wirings:
            if target == source:
                continue
            mapped = target_in_source_order(maps, counts, source, target)
            if mapped is None:
                continue
            target_weights = wirings[target][0][np.ix_(mapped, mapped)] * net["gain"]
            delta = target_weights.astype(np.float64) - weights
            perturbed = (weights + np.asarray(SCALES)[:, None, None] * delta).astype(weights.dtype)
            yield dict(**net, target=target, perturbed=perturbed, initial=initial, cue_headings=cue_headings,
                       profiles=profiles[source], h3_masks=masks, n_h3_nonfinite=n_h3_nonfinite)


def replay(case):
    weights, perturbed, initial, bias, epg, readout, offset = (
        case[field] for field in ("weights", "perturbed", "initial", "bias", "epg", "readout", "offset")
    )
    matrices = np.concatenate((weights[None], perturbed), axis=0)
    state = np.broadcast_to(initial, (len(matrices), *initial.shape)).copy()
    decoded_at_offset, initial_amp = read_heading(initial, epg, readout, offset)
    start_activity = np.maximum(initial[:, epg], 0).astype(np.float64)
    changed = np.zeros((len(perturbed), *start_activity.shape), dtype=bool)
    lost = np.broadcast_to(~np.isfinite(initial_amp) | (initial_amp <= 0), state.shape[:2]).copy()
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(1, LONG_STEPS + 1):
            if step <= K:
                for _ in range(MICRO):
                    before = state[1:, :, epg] > 0
                    state = microstep(state, matrices, bias)
                    changed |= before != (state[1:, :, epg] > 0)
            else:
                state = advance(state, matrices, bias)
            _, amplitude = read_heading(state, epg, readout, offset)
            ratio = quotient(amplitude, initial_amp)
            lost |= (ratio < 0.5) | (ratio > 2) | ~np.isfinite(ratio) | ~np.isfinite(state).all(axis=-1)
            if step == K:
                early_lost = lost[1:].copy()
                early_ratio = ratio[1:].copy()
                score = quotient((changed * start_activity).sum(axis=-1), start_activity.sum(axis=-1))
                score[early_lost] = np.nan
                rho = radii_at_window(state[1:], perturbed, early_lost)
    shape = final_shapes(state, epg, case["profiles"])
    classifications = endpoint_classes(state[1:], ratio[1:], shape)
    endpoint_nonfinite = classifications == "diverged"
    classifications[endpoint_nonfinite] = "runaway"  # P3 §3.
    radii_h3 = np.max([perturbed_radii(perturbed, mask) for mask in case["h3_masks"]], axis=0)
    metadata = {field: case[field] for field in ("set", "network", "source", "source_fly", "target", "seed")}
    headings = len(case["cue_headings"])
    frame = pd.DataFrame(dict(
        analysis=CONFIRMATORY, **metadata, scale=np.repeat(SCALES, headings),
        start=np.tile(np.arange(headings), len(SCALES)), cue_heading_rad=np.tile(case["cue_headings"], len(SCALES)),
        decoded_at_offset_rad=np.tile(decoded_at_offset, len(SCALES)),
        epg_norm_ratio_K=early_ratio.ravel(), already_lost_by_K=early_lost.ravel(),
        epg_norm_ratio200=ratio[1:].ravel(), control_epg_norm_ratio200=np.tile(ratio[0], len(SCALES)),
        control_lost200=np.tile(lost[0], len(SCALES)), endpoint_nonfinite=endpoint_nonfinite.ravel(),
        shape_corr_left_pb200=shape[..., 0].ravel(), shape_corr_right_pb200=shape[..., 1].ravel(),
        classification=classifications.ravel(), rho_current=rho.ravel(), epg_activity_mask_change=score.ravel(),
        rho_h3=np.repeat(radii_h3, headings), h3_nonfinite_unperturbed_ring_states=case["n_h3_nonfinite"],
    ))
    frame["log_scale"] = np.log(frame.scale)
    frame["eligible"] = (~frame.already_lost_by_K & ~frame.control_lost200 & frame.classification.isin(CLASSES))
    return frame


def frozen_probabilities(rows, model):
    # Both the scale transform and coefficient order come from the frozen JSON.
    features = rows[list(model["feature_order"])].to_numpy(dtype=float)
    check = rows.eligible.to_numpy()
    if not np.isfinite(features[check]).all() or not np.isfinite(rows.loc[check, "rho_h3"]).all():
        raise ValueError("A registered eligible start is missing a frozen feature or comparator.")
    mask = np.isfinite(features).all(axis=1)
    scaler = model["scaler"]
    z = (features[mask] - scaler["mean"]) / scaler["scale"]
    prob = softmax(z @ np.asarray(model["coefficients"]).T + model["intercept"], axis=1)
    for i, label in enumerate(model["classes"]):
        rows[f"prob_{label}"] = np.nan
        rows.loc[mask, f"prob_{label}"] = prob[:, i]
    rows["prob_any_loss"] = 1 - rows.prob_intact
    return rows


def auc_or_missing(labels, scores):
    if len(labels) and np.unique(labels).size == 2:
        return float(roc_auc_score(labels, scores))
    return np.nan


def percentile_ci(group, label_column, score_column):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    by_fly = [group.loc[group.source_fly.eq(fly), [label_column, score_column]].to_numpy(dtype=float)
              for fly in CLUSTERS]
    samples = rng.integers(len(CLUSTERS), size=(RESAMPLES, len(CLUSTERS)))
    # Repeated compositions resample the exact same four whole flies.
    compositions = np.stack([(samples == i).sum(axis=1) for i in range(len(CLUSTERS))], axis=1)
    unique, expand = np.unique(compositions, axis=0, return_inverse=True)
    estimates = []
    for weights in unique:
        draw = np.concatenate([np.tile(rows, (int(n), 1)) for n, rows in zip(weights, by_fly)])
        estimates.append(auc_or_missing(draw[:, 0], draw[:, 1]))
    distribution = np.asarray(estimates)[expand]
    valid = distribution[np.isfinite(distribution)]
    bounds = np.quantile(valid, (0.025, 0.975)) if len(valid) else (np.nan, np.nan)
    return dict(ci_low=bounds[0], ci_high=bounds[1], bootstrap_draws=RESAMPLES,
                bootstrap_valid_draws=len(valid), bootstrap_seed=BOOTSTRAP_SEED,
                n_source_flies=group.source_fly.nunique())


def summarize_auc(rows, outcome, feature, dataset, hypothesis, scale, threshold=None, min_events=None):
    if outcome == "any_loss":
        group = rows.copy()
        group["event"] = group.classification.ne("intact")
    else:
        group = rows.loc[rows.classification.isin(("intact", outcome))].copy()
        group["event"] = group.classification.eq(outcome)
    n_event = int(group.event.sum())
    n_intact = int((~group.event).sum())
    score = auc_or_missing(group.event.to_numpy(), group[feature].to_numpy())
    status = "DESCRIPTIVE"
    if dataset == "pooled" and threshold is not None:
        status = ("UNTESTABLE" if n_event < min_events or not np.isfinite(score)
                  else "PASS" if score >= threshold else "FAIL")
    result = dict(analysis=CONFIRMATORY, hypothesis=hypothesis, set=dataset, scale=scale,
                  outcome=outcome, score=feature, n_events=n_event, n_intact=n_intact, auc=score,
                  auc_threshold=threshold, minimum_events=min_events, status=status)
    if hypothesis == "P3-H1":
        result.update(percentile_ci(group, "event", feature))
    return result


def summarize(starts):
    data = starts.loc[starts.eligible]
    h1, h2, h3, counts = [], [], [], []
    sets = [(name, starts.loc[starts.set.eq(name)]) for name in ("N", "B")]
    for dataset, raw in [("pooled", starts), *sets]:
        group = data if dataset == "pooled" else data.loc[data.set.eq(dataset)]
        h1.append(summarize_auc(group, "any_loss", "prob_any_loss", dataset, "P3-H1", "all",
                                H1_CRITERION, H1_MIN_EVENTS))
        h3.append(summarize_auc(group, "any_loss", "rho_h3", dataset, "P3-H3", "all"))
        for scale, selected in [("all", group), *((s, group.loc[group.scale.eq(s)]) for s in SCALES)]:
            for outcome, criterion in H2_CRITERIA.items():
                h2.append(summarize_auc(selected, outcome, f"prob_{outcome}", dataset, "P3-H2", scale,
                                        criterion, H2_MIN_EVENTS))
        for scale, subset in [("all", raw), *((s, raw.loc[raw.scale.eq(s)]) for s in SCALES)]:
            eligible = subset.loc[subset.eligible]
            counts.append(dict(
                analysis=CONFIRMATORY, set=dataset, scale=scale, n_starts=len(subset),
                n_already_lost_by_K=int(subset.already_lost_by_K.sum()), n_control_lost200=int(subset.control_lost200.sum()),
                n_deformed=int(subset.classification.eq("deformed").sum()),
                n_unresolved=int(subset.classification.eq("shape_unavailable").sum()),
                n_endpoint_nonfinite=int(subset.endpoint_nonfinite.sum()),
                n_eligible=len(eligible), n_intact=int(eligible.classification.eq("intact").sum()),
                n_runaway=int(eligible.classification.eq("runaway").sum()),
                n_collapse=int(eligible.classification.eq("collapse").sum()),
                n_eligible_endpoint_nonfinite=int(eligible.endpoint_nonfinite.sum()),
            ))
    return [pd.DataFrame(table) for table in (h1, h2, h3, counts)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script-commit", required=True, help="Record the full script commit before P3 execution.")
    parser.add_argument("--checkpoints", type=Path, default=OUTPUT_DIR / "addB_checkpoints")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    frozen = committed_inputs(args.script_commit)
    print(f"CONFIRMATORY P3 committed script {args.script_commit}", flush=True)
    artifacts = dict(preregistration=PREREGISTRATION, frozen_model=FROZEN_PATH, stage4d_parameters=SET_N_PARAMS,
                     stage4d_screen=SET_N_SCREEN, addendum_b_gate=SET_B_GATE)
    artifacts.update({f"addendum_b_{source}_s{seed}": checkpoint_path(args.checkpoints, source, seed)
                      for source, seed in FITS})
    provenance = pd.DataFrame([
        dict(analysis=CONFIRMATORY, script_commit=args.script_commit, frozen_model_commit=FROZEN_COMMIT,
             input=name, filename=path.name, sha256=sha256(path.read_bytes()).hexdigest())
        for name, path in artifacts.items()
    ])
    wirings = load_wirings()
    heldout = [*load_set_n(), *load_set_b(args.checkpoints)]
    if {model["network"] for model in heldout}.intersection(frozen["development_networks"]):
        raise ValueError("A P3 network belongs to the X2b development roster.")
    included, roster = prepare(heldout, wirings)
    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, frame in enumerate(pool.map(replay, cases(included, wirings)), start=1):
            frames.append(frame)
            if i % 12 == 0:
                print(f"CONFIRMATORY P3 completed {i} source–target pairs", flush=True)
    starts = frozen_probabilities(pd.concat(frames, ignore_index=True), frozen)
    key = ["set", "network", "target", "scale", "start"]
    if (starts.duplicated(key).any() or starts.network.nunique() != len(included)
            or not starts.groupby(["set", "network", "target"]).size().eq(len(SCALES) * N_HEADINGS).all()):
        raise ValueError("P3 held-out start roster is incomplete or duplicated.")
    h1, h2, h3, counts = summarize(starts)
    nonfinite_ring = starts.groupby("network").h3_nonfinite_unperturbed_ring_states.first()
    summary = (
        "CONFIRMATORY P3 early warning on held-out trained networks\n"
        f"Pre-run script commit {args.script_commit}\n"
        f"Frozen X2b model commit {FROZEN_COMMIT}. K = {K}. P3 deposit doi:10.5281/zenodo.24908545.\n"
        "Held out refers to X2b predictor development. Earlier mechanism tests used Stage 4d noise-trained "
        "networks, and the Addendum B fits had a separate zero-shot transfer evaluation.\n"
        "The original source weights drive the five-step cue. The perturbation begins at cue offset. "
        "Set N is evaluated without training noise. Set B runs with velocity exactly zero. The own-wiring "
        "screen uses the archived Stage 4d result for N and the identical test40 heading stream and horizon for B.\n"
        "Endpoint non-finite states count as runaway. Starts already lost through K, controls lost through "
        "200, and deformed or unresolved endpoints are excluded. The counts can overlap.\n"
        "H1 intervals are percentile intervals from 2,000 whole-source-fly bootstrap draws with seed 0. "
        "The AUC criterion alone determines pass once the required event count and an intact comparison are available. "
        "Separate N and B outcomes are descriptive.\n"
        "The original H3 score takes the maximum spectral radius over the unperturbed 300-step ring masks, "
        "using the perturbed weights as in H3. "
        f"{int(nonfinite_ring.gt(0).sum())} included networks had non-finite states in that unperturbed ring.\n\n"
        + roster[["set", "network", "own_test40_deg", "screen", "exclusion_reason"]].to_string(index=False)
        + "\n\nP3-H1\n" + h1[["set", "n_events", "n_intact", "auc", "ci_low", "ci_high",
                                  "bootstrap_valid_draws", "status"]].round(4).to_string(index=False)
        + "\n\nP3-H2, type-specific vs intact\n" + h2[["set", "scale", "outcome", "n_events", "n_intact", "auc",
                                                        "status"]].round(4).to_string(index=False)
        + "\n\nP3-H3, original H3 score vs any loss\n"
        + h3[["set", "n_events", "n_intact", "auc"]].round(4).to_string(index=False)
        + "\n\nEligibility counts\n" + counts.drop(columns="analysis").to_string(index=False) + "\n"
    )
    summary = "\n".join(line.rstrip() for line in summary.splitlines()) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("starts", starts), ("networks", roster), ("H1", h1), ("H2", h2), ("H3", h3),
                        ("counts", counts), ("provenance", provenance)):
        table.to_csv(args.out / f"p3_{name}.csv", index=False)
    (args.out / "p3_summary.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
