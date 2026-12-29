"""Explicit CPU entry point. Run as python -O -m duan_pilot.runner from code/."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import comparison, pilot, scoring, settle_scan, swap
from x1_bumploss_types import LONG_STEPS

ARCHIVE = Path(__file__).resolve().parents[2] / "networks" / "hd_networks_all.zip"
OWN = "own_hemibrain"
TARGETS = ("fafb", "mcns", "banc")
SHUFFLE = "within_type_shuffle"


def load_networks(archive, output, names):
    with ZipFile(archive) as z:
        for name in names:
            for suffix in ("adjacency.npz", "neurons.csv", "nt.csv"):
                z.extract(f"networks/{name}/subnetwork_{suffix}", output)
    return [pilot.load(name, output / "networks") for name in names]


def prepare_targets(args, hb, names=TARGETS):
    targets, checks = {}, {}
    for name in names:
        check = dict(hemibrain_counts=dict(Counter(hb["types"].tolist())))
        try:
            net, = load_networks(args.archive, args.out, (name,))
            net["model"] = args.model
            check["target_counts"] = dict(Counter(net["types"].tolist()))
            missing = set(pilot.TYPES) - set(check["target_counts"])
            check["types_match"] = set(check["target_counts"]) == set(pilot.TYPES)
            if missing:
                raise ValueError(f"Missing types: {sorted(missing)}")
            check.update(scoring.alignment(hb, net))
        except (ValueError, KeyError, OSError, IndexError, FloatingPointError, np.linalg.LinAlgError) as exc:
            check.update(status="skipped", reason=str(exc))
        else:
            check["status"] = "aligned"
            targets[name] = net
        checks[name] = check
        print(name, {k: v for k, v in check.items() if k != "target_to_source"}, flush=True)
    (args.out / "alignment.json").write_text(json.dumps(checks, indent=2, allow_nan=False))
    return targets, checks


def hold_trace(params, net, cues, settle, *, full=False):
    states, finite = pilot.run(params, net, jnp.asarray(cues), t_hold=settle + LONG_STEPS,
                               trace="full" if full else True)
    # Include the last cued state for the cue-off diagnostic.
    start = pilot.T_CUE - 1
    return states[start:], finite[start:]


def evaluate(params, net, cues, settle, transform=None):
    mirror = False
    if transform is not None:
        mirror = transform["mirrored"]
        cues = (cues - transform["rotation_rad"]) * (-1 if mirror else 1)
    states, finite = hold_trace(params, net, cues, settle)
    return scoring.measure(states, net["angles"], finite, mirror, settle=settle)


def export_control(args, seed, params, hb, cues, checks):
    """Record the same own evaluation's settled full state before evaluating swaps."""
    states, finite = hold_trace(params, hb, cues, args.settle, full=True)
    maps = {f"pairs_{k}": check["target_to_source"] for k, check in checks.items()
            if check["status"] == "aligned"}
    np.savez_compressed(args.out / f"baseline_{args.model}_{seed}.npz",
                        analysis="exploratory", model=args.model, seed=seed, settle=args.settle,
                        states=states[args.settle], **params, **maps)
    return scoring.measure(states[:, :, hb["epg"]], hb["angles"], finite, settle=args.settle)


def scan_controls(hb, cues, seeds):
    for seed in range(seeds):
        try:
            params, _ = pilot.train(hb, seed, iters=1500)
        except pilot.TrainingFailure as exc:
            yield seed, None, str(exc)
            continue
        states, finite = hold_trace(params, hb, cues, max(settle_scan.OFFSETS))
        yield seed, np.asarray(states), np.asarray(finite)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=10,
                        help="Number of seeds starting at 0 (default: 10)")
    parser.add_argument("--save-baselines", action="store_true",
                        help="Save fitted parameters and full own bumps for exploratory analysis")
    parser.add_argument("--model", choices=pilot.MODELS, help="2x2 variant (default A)")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--settle-scan", action="store_true",
                        help="Only own hemibrain, testing 20, 50, 100 and 150 uncued steps")
    timing.add_argument("--settle", type=int,
                        help="Uncued steps before the 200-step window (default: 50 with --model, otherwise 20)")
    args = parser.parse_args(argv)
    if args.settle is None:
        args.settle = 50 if args.model else 20
    args.model = args.model or "A"
    if args.save_baselines and (args.settle_scan or args.settle != 50):
        parser.error("--save-baselines requires a settle-50 comparison")
    if args.settle < 0:
        parser.error("--settle must be nonnegative")
    if args.seeds < 1:
        parser.error("--seeds must be a positive integer")
    return args


def main():
    args = parse_args()
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU required")
    args.out.mkdir(parents=True, exist_ok=True)
    hb, = load_networks(args.archive, args.out, ("hemibrain",))
    if set(hb["types"]) != set(pilot.TYPES):
        raise ValueError("Expected the six pilot types in hemibrain")
    hb["model"] = args.model
    cues = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    if args.settle_scan:
        traces = scan_controls(hb, cues, args.seeds)
        report = settle_scan.summarize(traces, hb["angles"], args.model)
        report.to_csv(args.out / "settle_scan.csv", index=False)
        print(f"exploratory | {args.model} own-hemibrain exclusions by settling time and seed")
        print(report.to_string(index=False, formatters={"exclusion_rate": "{:.2%}".format}))
        return

    targets, checks = prepare_targets(args, hb)
    rows = []
    failures = {}
    for seed in range(args.seeds):
        try:
            params, _ = pilot.train(hb, seed, iters=1500)
        except pilot.TrainingFailure as exc:
            failures[seed] = str(exc)
            print(f"Model {args.model} seed {seed} training failed: {exc}", flush=True)
            continue
        rng_drop, rng_shuffle = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
        if args.save_baselines:
            controls = export_control(args, seed, params, hb, cues, checks)
        else:
            controls = evaluate(params, hb, cues, args.settle)
        dropped, rescaled = swap.paired_drop10(hb, rng_drop)
        conditions = {OWN: ("hemibrain", controls)}
        for name, net in targets.items():
            check = checks[name]
            transferred = swap.transfer(params, hb, net, check["target_to_source"])
            items = evaluate(transferred, net, cues, args.settle, check)
            conditions[f"swap_{name}_no_refit"] = (name, items)
        for condition, net in (("hemibrain_drop10pct", dropped),
                               ("hemibrain_drop10pct_rescaled", rescaled),
                               (SHUFFLE, swap.shuffle(hb, rng_shuffle))):
            conditions[condition] = ("hemibrain", evaluate(params, net, cues, args.settle))
        for name, (target, items) in conditions.items():
            for i, cue in enumerate(cues):
                rows.append(dict(model=args.model, target=target, seed=seed, condition=name,
                                 start=i, cue_rad=cue, settle_steps=args.settle,
                                 **scoring.score(items[i], controls[i])))
    frame = pd.DataFrame(rows)
    report = comparison.target_reports(args.model, frame, args.seeds, failures, checks)
    report.to_csv(args.out / "comparison.csv", index=False)
    if frame.empty:
        print(report.to_string(index=False))
        return
    summary = scoring.summarize(frame)
    summary.insert(0, "target", summary.condition.map(frame.groupby("condition").target.first()))
    summary.insert(0, "model", args.model)
    frame.to_csv(args.out / "results.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    own = frame.loc[frame.condition.eq(OWN), "excluded_control"]
    print(f"Own-wiring exclusion rate (hemibrain): {own.mean():.2%} "
          f"({int(own.sum())}/{len(own)} seed/start pairs excluded)")
    print(report.to_string(index=False))
    print(summary.to_string(index=False))
    # Do not change classifications or reroll a shuffle to force a desired result.
    shuffled = frame.loc[frame.condition.eq(SHUFFLE) & ~frame.excluded_control]
    if not shuffled.empty and shuffled.classification.eq("intact").all():
        raise RuntimeError("No eligible shuffle failures. Inspect the saved results.")


if __name__ == "__main__":
    main()
