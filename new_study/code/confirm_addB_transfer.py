"""Preregistration V2 Addendum B §§3–4, with separately labelled sensitivity tests."""

import argparse
from itertools import combinations, permutations, product
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import torch

from confirm_h1_h3 import load_maps, source_fly, transplant_indices
from integration_addendum_b import (
    FITS, PROTOCOL, REQUIRED_QUALIFYING, SEEDS, WIRINGS, atomic_write, cpu_count,
    identity_for, read_states,
)
from integration_pilot import (
    CUE_STEPS, STUDY_DIR, TRAIN_HORIZON, Trials, angle, load_network, make_trials, run,
)

# The committed Addendum B train_fit calls the clean integration_pilot.run
# without any weight, activity or input jitter. This is Stage 4d level 0.0.
TRAINING_NOISE = 0.0
PARAMETERS = ("g_neuron", "Wc", "bc", "bv", "R", "r")
HOLD_STEPS = 200
# Exact test200 headings in Fix C hold_set(N_TEST, 200, 1001 + 2).
HOLD_TRIALS = 2000
HOLD_SEED = 1003
OU_SEED = 1001  # Same held-out OU test stream as the Addendum B own-wiring gate.
BATCH = 128
HB1_ALPHA = 0.05
HB1_MEDIAN_MIN = 10.0
HB2_GAIN_MIN = 0.80
ORDERED_PAIRS = tuple(permutations(WIRINGS, 2))
HOLD_TRAINED = "hold_trained"
INTEGRATION_TRAINED = "integration_trained"


def stage4d_parameters(path):
    fit_indices = {}
    with np.load(path, allow_pickle=False) as archive:
        for index, condition in enumerate(archive["conds"]):
            wiring, gains, seed, level = condition.split("|")
            fit = (wiring, int(seed))
            if fit in FITS and gains == "neuron":
                fit_indices.setdefault(fit, {}).setdefault(float(level), []).append(index)
        levels = sorted({level for fit in fit_indices.values() for level in fit})
        matched = TRAINING_NOISE if TRAINING_NOISE in levels else None
        print(f"CONFIRMATORY training noise: Addendum B = {TRAINING_NOISE}; "
              f"matched Stage 4d = {matched}; Stage 4d levels available = {levels}", flush=True)
        if matched != TRAINING_NOISE or any(
            len(fit_indices.get(fit, {}).get(TRAINING_NOISE, [])) != 1 for fit in FITS
        ):
            raise SystemExit("STOP: an exact and unique Stage 4d training-noise match is required for every fit.")
        arrays = {name: archive[name] for name in PARAMETERS}
        return {
            fit: {name: torch.as_tensor(values[fit_indices[fit][matched][0]])
                  for name, values in arrays.items()}
            for fit in FITS
        }


def best_checkpoints(networks, checkpoints, gate_path):
    identities = {fit: identity_for(networks, *fit, PROTOCOL) for fit in FITS}
    states = read_states(checkpoints, identities)
    for fit, state in states.items():
        if (state is None or state["update"] != PROTOCOL.updates
                or state["best_params"] is None or state["gate"] is None):
            raise SystemExit(f"STOP: completed Addendum B checkpoint required for {fit}.")
    gate = pd.read_csv(gate_path, dtype={"qualifies": str, "gate_pass": str})
    if len(gate) != len(FITS) or set(zip(gate.wiring, gate.seed)) != set(FITS):
        raise SystemExit("STOP: the committed gate must contain exactly the ten Addendum B fits.")
    gate = gate.set_index(["wiring", "seed"])
    for fit, state in states.items():
        for key in ("best_update", "qualifies"):
            if gate.at[fit, key] != state["gate"][key]:
                raise SystemExit(f"STOP: the gate and checkpoint disagree for {fit}, {key}.")
    qualified = gate.loc[gate.qualifies.eq("yes")]
    if (not gate.gate_pass.eq("yes").all() or len(qualified) < REQUIRED_QUALIFYING
            or set(qualified.index.get_level_values("wiring")) != set(WIRINGS)):
        raise SystemExit("STOP: the committed Addendum B own-wiring gate did not pass.")
    print(f"CONFIRMATORY own-wiring gate: PASS ({len(qualified)}/{len(FITS)} qualify). "
          f"All {len(FITS)} fits enter transfer.", flush=True)
    return states, len(qualified)


def transplant(params, indices, device):
    # Fix C zeroshot gathers each learned gain and neuron-indexed parameter
    # within cell type using the archived angle-ranked correspondence.
    moved = {name: params[name].index_select(0, indices).to(device)
             for name in ("g_neuron", "bc", "bv", "R")}
    moved["Wc"] = params["Wc"].index_select(1, indices).to(device)
    moved["r"] = params["r"].to(device)
    # Integration has one shared weight per PEN side. With the target PEN
    # masks supplied by load_network, each weight stays with its type and side.
    moved["log_velocity_gain"] = params["log_velocity_gain"].to(device)
    return moved


def decoded_batches(trials, model, params):
    for start in range(0, len(trials.heading), BATCH):
        batch = trials[start:start + BATCH]
        output = run(batch, model, params)
        diverged = ~torch.isfinite(output).all(dim=(1, 2))
        yield batch, angle(output), diverged


def hold_outcomes(trials, model, params):
    frames = []
    for batch, decoded, diverged in decoded_batches(trials, model, params):
        delta = decoded[:, -1] - batch.heading
        errors = torch.rad2deg((torch.remainder(delta + np.pi, 2 * np.pi) - np.pi).abs())
        diverged = diverged | ~torch.isfinite(errors)
        frames.append(pd.DataFrame({
            "heading_rad": batch.heading.cpu().numpy(),
            "hold_error200_deg": torch.where(diverged, 180.0, errors).cpu().numpy(),
            "diverged": diverged.cpu().numpy(),
        }))
    starts = pd.concat(frames, ignore_index=True)
    starts.insert(0, "start", np.arange(len(starts)))
    return starts


def turning_outcomes(trials, model, params):
    errors = []
    rotations = []
    n_diverged = 0
    for batch, decoded, diverged in decoded_batches(trials, model, params):
        target = batch.target()[:, CUE_STEPS:]
        delta = decoded[:, CUE_STEPS:] - target
        error = torch.rad2deg((torch.remainder(delta + np.pi, 2 * np.pi) - np.pi).abs())
        diverged = diverged | ~torch.isfinite(error).all(dim=1)
        n_diverged += int(diverged.sum().item())
        error = torch.where(diverged[:, None], 180.0, error)
        errors.append(error.cpu().numpy())
        if not diverged.any().item():
            # Same pooled least-squares gain as integration_pilot.evaluate,
            # measured relative to the last cue sample before the OU motion.
            unwrapped = np.unwrap(decoded[:, CUE_STEPS - 1:].cpu().numpy().astype(np.float64), axis=1)
            rotations.append((unwrapped[:, 1:] - unwrapped[:, :1]).ravel())
    gain = np.nan
    if n_diverged == 0:
        actual = np.cumsum(trials.velocity.cpu().numpy(), axis=1, dtype=np.float64).ravel()
        predicted = np.concatenate(rotations)
        actual -= actual.mean()
        gain = float(np.dot(actual, predicted - predicted.mean()) / np.dot(actual, actual))
    return dict(ou80_error_deg=float(np.concatenate(errors).mean(dtype=np.float64)),
                integration_gain=gain, ou80_diverged_starts=n_diverged)


@torch.no_grad()
def transfer_all(networks, hold_params, states, device):
    maps = load_maps(networks)
    models = {wiring: load_network(networks, wiring, device)[0] for wiring in WIRINGS}
    counts = {wiring: model[0].shape[0] for wiring, model in models.items()}
    mapping = {}
    for pair in ORDERED_PAIRS:
        indices = transplant_indices(maps, counts, *pair)
        if indices is None:
            raise ValueError(f"Missing Fix C transplant map for {pair}")
        mapping[pair] = torch.as_tensor(indices, dtype=torch.long)

    heading = np.random.default_rng(HOLD_SEED).uniform(-np.pi, np.pi, HOLD_TRIALS)
    hold = Trials(torch.tensor(heading, dtype=torch.float32, device=device),
                  torch.zeros((HOLD_TRIALS, HOLD_STEPS), dtype=torch.float32, device=device))
    ou = make_trials(PROTOCOL.test_trials, TRAIN_HORIZON, OU_SEED, device)
    starts, turning = [], []
    for source, target in ORDERED_PAIRS:
        model = models[target]
        indices = mapping[source, target]
        for seed in SEEDS:
            fit = source, seed
            state = states[fit]
            # Stage 4d has no trained velocity input in its hold forward model.
            # The shared runner receives zero post-cue velocity for both models.
            comparator = {**hold_params[fit], "log_velocity_gain": torch.zeros(2)}
            for kind, params, best_update in (
                (HOLD_TRAINED, comparator, None),
                (INTEGRATION_TRAINED, state["best_params"], state["best_update"]),
            ):
                moved = transplant(params, indices, device)
                outcomes = hold_outcomes(hold, model, moved)
                identifiers = dict(source=source, target=target, seed=seed, training_noise=TRAINING_NOISE)
                starts.append(outcomes.assign(**identifiers, training=kind, best_update=best_update))
                if kind == INTEGRATION_TRAINED:
                    turning.append(dict(**identifiers, best_update=best_update,
                                        **turning_outcomes(ou, model, moved)))
        print(f"CONFIRMATORY transfer {source} -> {target} complete", flush=True)
    starts = pd.concat(starts, ignore_index=True)
    starts["best_update"] = starts["best_update"].astype("Int64")
    return starts, pd.DataFrame(turning)


def sign_flip(values):
    values = np.asarray(values, dtype=float)
    signs = np.asarray(list(product((-1, 1), repeat=len(values))))
    observed = values.mean()
    null = (signs * values).mean(axis=1)
    return float(observed), float((null >= observed - 1e-12).mean())


def summarize_hb1(starts):
    # Each fit saw the same headings. Average seeds within heading first,
    # then compare the medians of those seed-averaged heading errors.
    medians = (starts.groupby(["source", "target", "training", "start"]).hold_error200_deg.mean()
               .groupby(level=["source", "target", "training"]).median().unstack("training"))
    medians = medians.rename(columns={
        HOLD_TRAINED: "hold_trained_median_error_deg",
        INTEGRATION_TRAINED: "integration_trained_median_error_deg",
    }).rename_axis(columns=None)
    medians["d_deg"] = medians.hold_trained_median_error_deg - medians.integration_trained_median_error_deg
    unordered = pd.DataFrame([
        dict(source=a, target=b, d_deg=(medians.at[(a, b), "d_deg"] + medians.at[(b, a), "d_deg"]) / 2)
        for a, b in combinations(WIRINGS, 2)
    ])
    mean, p = sign_flip(unordered.d_deg)
    median = float(unordered.d_deg.median())
    passed = p < HB1_ALPHA and median >= HB1_MEDIAN_MIN
    test = dict(mean_d_deg=mean, median_d_deg=median, p_one_sided=p,
                n_units=len(unordered), n_sign_patterns=2**len(unordered), hb1_pass=passed)
    table = pd.concat([medians.reset_index().assign(row_type="ordered_pair"),
                       unordered.assign(row_type="unordered_pair"),
                       pd.DataFrame([dict(row_type="test", **test)])], ignore_index=True)
    return medians.reset_index(), table, test


def summarize_hb2(turning):
    rows = []
    for (source, target), seeds in turning.groupby(["source", "target"], sort=False):
        rows.append(dict(row_type="ordered_pair", source=source, target=target,
                         pair_type="within_fly" if source_fly(source) == source_fly(target) else "between_fly",
                         integration_gain=seeds.integration_gain.mean(skipna=False),
                         ou80_error_deg=seeds.ou80_error_deg.mean(),
                         ou80_diverged_starts=seeds.ou80_diverged_starts.sum()))
    pairs = pd.DataFrame(rows)
    pairs["gain_ge_0_80"] = pairs.integration_gain.ge(HB2_GAIN_MIN)
    groups = []
    for pair_type, group in pairs.groupby("pair_type", sort=False):
        groups.append(dict(row_type="fraction", pair_type=pair_type,
                           n_pairs=len(group), n_pairs_gain_ge_0_80=int(group.gain_ge_0_80.sum()),
                           fraction_gain_ge_0_80=group.gain_ge_0_80.mean()))
    strata = pd.DataFrame(groups)
    seeds = turning.assign(row_type="seed", pair_type=np.where(
        turning.source.map(source_fly) == turning.target.map(source_fly), "within_fly", "between_fly"))
    return pd.concat([seeds, pairs, strata], ignore_index=True), strata


def summarize_sensitivity(ordered):
    source_wirings = ordered.groupby("source").d_deg.mean()
    # Collapse source and target versions to animals before averaging over
    # target animals. The within-FAFB contrast has no cross-animal counterpart.
    animals = ordered.assign(source=ordered.source.map(source_fly), target=ordered.target.map(source_fly))
    between = animals[animals.source != animals.target]
    source_animals = between.groupby(["source", "target"]).d_deg.mean().groupby(level="source").mean()
    rows = []
    for analysis, values in (("source_wiring", source_wirings), ("merged_source_animal", source_animals)):
        rows.extend(dict(analysis=analysis, row_type="unit", unit=unit, d_deg=value)
                    for unit, value in values.items())
        mean, p = sign_flip(values)
        rows.append(dict(analysis=analysis, row_type="test", n_units=len(values),
                         n_sign_patterns=2**len(values), mean_d_deg=mean,
                         median_d_deg=values.median(), p_one_sided=p))
    return pd.DataFrame(rows).assign(status="EXPLORATORY")


def script_hash():
    repo = STUDY_DIR.parent
    path = Path(__file__).resolve().relative_to(repo)
    revision = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(path)], cwd=repo, text=True,
    ).strip()
    if not revision or subprocess.check_output(
        ["git", "status", "--porcelain", "--", str(path)], cwd=repo, text=True,
    ).strip():
        raise SystemExit("STOP: commit this script before running the transfer.")
    return revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--networks", type=Path, default=STUDY_DIR / "networks")
    parser.add_argument("--checkpoints", type=Path, default=STUDY_DIR / "results_v3/addB_checkpoints")
    parser.add_argument("--stage4d-params", type=Path, default=STUDY_DIR / "results_v3/stage4d_params.npz")
    parser.add_argument("--gate", type=Path, default=STUDY_DIR / "results_v3/addB_gate.csv")
    parser.add_argument("--out", type=Path, default=STUDY_DIR / "results_v3")
    args = parser.parse_args()
    revision = script_hash()
    hold_params = stage4d_parameters(args.stage4d_params)
    print(f"CONFIRMATORY committed script: {revision}", flush=True)
    states, qualified = best_checkpoints(args.networks, args.checkpoints, args.gate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(cpu_count())
    starts, turning = transfer_all(args.networks, hold_params, states, device)
    ordered, hb1, test = summarize_hb1(starts)
    hb2, strata = summarize_hb2(turning)
    sensitivity = summarize_sensitivity(ordered)

    n_diverged = int(starts.diverged.sum())
    summary = [
        "CONFIRMATORY Addendum B transfer",
        f"Script commit {revision}",
        f"Training noise {TRAINING_NOISE} for both Addendum B and the matched Stage 4d fits.",
        f"Own-wiring gate PASS ({qualified}/{len(FITS)} qualified; all {len(FITS)} transferred).",
        f"HB1 used {HOLD_TRIALS} Fix C headings per fit and target, scoring the endpoint "
        f"{HOLD_STEPS} steps after cue offset. Seed errors were averaged within each heading.",
        f"HB1 {'PASS' if test['hb1_pass'] else 'FAIL'}. Median d = {test['median_d_deg']:.3f} deg, "
        f"mean d = {test['mean_d_deg']:.3f} deg, one-sided exact p = {test['p_one_sided']:.9f} "
        f"over {test['n_units']} unordered pairs; required p < {HB1_ALPHA} and median d ≥ {HB1_MEDIAN_MIN:g} deg.",
        f"HB1 retained {n_diverged}/{len(starts)} divergent starts with error set to 180 deg.",
        "HB2 descriptive (gain ≥ 0.80; fraction of ordered pairs after averaging the two seeds).",
    ]
    for row in strata.itertuples(index=False):
        summary.append(f"  {row.pair_type}: {row.n_pairs_gain_ge_0_80}/{row.n_pairs} "
                       f"({row.fraction_gain_ge_0_80:.1%}).")
    summary.append(f"HB2 divergent OU starts: {turning.ou80_diverged_starts.sum()}.")
    summary.append("EXPLORATORY source-level sensitivity")
    summary.append("The merged analysis averages detector variants within each directed cross-animal contrast.")
    for row in sensitivity[sensitivity.row_type.eq("test")].itertuples(index=False):
        summary.append(f"  {row.analysis}: {int(row.n_units)} units, mean d = {row.mean_d_deg:.3f} deg, "
                       f"median d = {row.median_d_deg:.3f} deg, exact one-sided p = {row.p_one_sided:.6f}.")
    summary_text = "\n".join(summary) + "\n"

    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("transfer", starts), ("HB1", hb1), ("HB2", hb2), ("sensitivity", sensitivity)):
        atomic_write(args.out / f"addB_{name}.csv", lambda handle: table.to_csv(handle, index=False), "w")
    atomic_write(args.out / "addB_summary.txt", lambda handle: handle.write(summary_text), "w")
    print(summary_text, end="")


if __name__ == "__main__":
    main()
