"""Explicit CPU entry point. Run as python -O -m duan_pilot.runner from code/."""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import pilot, scoring, settle_scan, swap
from x1_bumploss_types import LONG_STEPS

ARCHIVE = Path(__file__).resolve().parents[2] / "networks" / "hd_networks_all.zip"
OWN = "own_hemibrain"
SHUFFLE = "within_type_shuffle"


def load_networks(archive, output, names):
    with ZipFile(archive) as z:
        for name in names:
            for suffix in ("adjacency.npz", "neurons.csv", "nt.csv"):
                z.extract(f"networks/{name}/subnetwork_{suffix}", output)
    return [pilot.load(name, output / "networks") for name in names]


def hold_trace(params, net, cues, settle):
    states, finite = pilot.run(params, net, jnp.asarray(cues), t_hold=settle + LONG_STEPS, trace=True)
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


def scan_controls(hb, cues, seeds):
    for seed in range(seeds):
        params, _ = pilot.train(hb, seed, iters=1500)
        states, finite = hold_trace(params, hb, cues, max(settle_scan.OFFSETS))
        yield seed, np.asarray(states), np.asarray(finite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=10,
                        help="Number of seeds starting at 0 (default: 10)")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--settle-scan", action="store_true",
                        help="Only own hemibrain, testing 20, 50, 100 and 150 uncued steps")
    timing.add_argument("--settle", type=int, default=20,
                        help="Uncued steps before the 200-step window (default: 20, legacy: 0)")
    args = parser.parse_args()
    if args.settle < 0:
        parser.error("--settle must be nonnegative")
    if args.seeds < 1:
        parser.error("--seeds must be a positive integer")
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU required")
    args.out.mkdir(parents=True, exist_ok=True)
    names = ("hemibrain",) if args.settle_scan else ("hemibrain", "fafb")
    networks = load_networks(args.archive, args.out, names)
    if any(set(net["types"]) != set(pilot.TYPES) for net in networks):
        raise ValueError("Expected the six pilot types in each network")
    cues = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    if args.settle_scan:
        hb, = networks
        traces = scan_controls(hb, cues, args.seeds)
        report = settle_scan.summarize(traces, hb["angles"])
        report.to_csv(args.out / "settle_scan.csv", index=False)
        print("Own-hemibrain exclusion rates by settling time and seed")
        print(report.to_string(index=False, formatters={"exclusion_rate": "{:.2%}".format}))
        return

    hb, fa = networks
    check = scoring.alignment(hb, fa)
    (args.out / "alignment.json").write_text(json.dumps(check, indent=2, allow_nan=False))
    print(check, flush=True)
    rows = []
    for seed in range(args.seeds):
        params, _ = pilot.train(hb, seed, iters=1500)
        rng_drop, rng_shuffle = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
        controls = evaluate(params, hb, cues, args.settle)
        conditions = {
            OWN: controls,
            "swap_fafb_no_refit": evaluate(params, fa, cues, args.settle, check),
            "hemibrain_drop10pct": evaluate(params, swap.drop(hb, .10, rng_drop), cues, args.settle),
            SHUFFLE: evaluate(params, swap.shuffle(hb, rng_shuffle), cues, args.settle),
        }
        for name, items in conditions.items():
            for i, cue in enumerate(cues):
                rows.append(dict(seed=seed, condition=name, start=i, cue_rad=cue, settle_steps=args.settle,
                                 **scoring.score(items[i], controls[i])))
    frame = pd.DataFrame(rows)
    summary = scoring.summarize(frame)
    frame.to_csv(args.out / "results.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    own = frame.loc[frame.condition.eq(OWN), "excluded_control"]
    print(f"Own-wiring exclusion rate (hemibrain): {own.mean():.2%} "
          f"({int(own.sum())}/{len(own)} seed/start pairs excluded)")
    print(summary.to_string(index=False))
    # Do not change classifications or reroll a shuffle to force a desired result.
    shuffled = frame.loc[frame.condition.eq(SHUFFLE) & ~frame.excluded_control]
    if shuffled.empty or shuffled.classification.eq("intact").all():
        raise RuntimeError("No eligible shuffle failures. Inspect the saved results.")


if __name__ == "__main__":
    main()
