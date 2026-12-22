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

from . import pilot, scoring, swap
from x1_bumploss_types import LONG_STEPS

ARCHIVE = Path(__file__).resolve().parents[2] / "networks" / "hd_networks_all.zip"
OWN = "own_hemibrain"
SHUFFLE = "within_type_shuffle"


def load_networks(archive, output):
    with ZipFile(archive) as z:
        for name in ("hemibrain", "fafb"):
            for suffix in ("adjacency.npz", "neurons.csv", "nt.csv"):
                z.extract(f"networks/{name}/subnetwork_{suffix}", output)
    return [pilot.load(name, output / "networks") for name in ("hemibrain", "fafb")]


def evaluate(params, net, cues, settle, transform=None):
    mirror = False
    if transform is not None:
        mirror = transform["mirrored"]
        cues = (cues - transform["rotation_rad"]) * (-1 if mirror else 1)
    states, finite = pilot.run(params, net, jnp.asarray(cues), t_hold=settle + LONG_STEPS, trace=True)
    # Keep the last cued state for the cue-off diagnostic. Scoring offsets time zero.
    start = pilot.T_CUE - 1
    return scoring.measure(states[start:], net["angles"], finite[start:], mirror, settle=settle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=10,
                        help="Number of seeds starting at 0 (default: 10)")
    parser.add_argument("--settle", type=int, default=20,
                        help="Uncued steps before the 200-step window (default: 20, legacy: 0)")
    args = parser.parse_args()
    if args.settle < 0:
        parser.error("--settle must be nonnegative")
    if args.seeds < 1:
        parser.error("--seeds must be a positive integer")
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU required")
    args.out.mkdir(parents=True, exist_ok=True)
    hb, fa = load_networks(args.archive, args.out)
    if any(set(net["types"]) != set(pilot.TYPES) for net in (hb, fa)):
        raise ValueError("Expected the six pilot types in both networks")
    check = scoring.alignment(hb, fa)
    (args.out / "alignment.json").write_text(json.dumps(check, indent=2, allow_nan=False))
    print(check, flush=True)
    cues = np.linspace(-np.pi, np.pi, 32, endpoint=False)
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
