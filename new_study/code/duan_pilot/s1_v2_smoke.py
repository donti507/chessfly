"""CPU-only reduced smoke: A seed 60, 2 targets, 5 candidates, 6 synthetic shifts."""
import argparse
from pathlib import Path
from time import perf_counter

from . import s1_v2 as v, screens_common as s

import jax
import pandas as pd
import sklearn

from . import confirm_design as design, grid_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    clock = perf_counter()
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    t = perf_counter()
    hb, targets, checks, magnitude = s.prepare_wiring(args.out/"wiring")
    calibration = perf_counter()-t
    print("Wiring-only seven-target calibration", magnitude, flush=True)
    seed, budget = 60, 5
    setting = design.setting("A")
    t = perf_counter()
    if (args.out/"A"/str(seed)/"source.npz").exists():
        raise ValueError("Fresh smoke output required for measured source training time")
    source = s.source_for(args.out, hb, "A", seed,
                          grid_fit.make_update(grid_fit.configured(hb, setting)), (seed,))
    training = perf_counter()-t
    if source is None:
        raise RuntimeError("Source unavailable; no fabricated smoke result")
    t = perf_counter()
    for shift in v.SMOKE_SHIFTS:
        v.synthetic_case(args.out, source, seed, shift, magnitude, budget, smoke=True)
    synthetic = perf_counter()-t
    t = perf_counter()
    predictor, leaky = v.fit_predictors(args.out, (seed,), v.SMOKE_SHIFTS)
    fitting = perf_counter()-t
    t = perf_counter()
    for target in s.TARGETS[:2]:
        v.real_case(args.out, source, seed, targets[target], checks[target], predictor, leaky, budget)
    real = perf_counter()-t
    table, missing = v.synthetic_table(args.out, (seed,), v.SMOKE_SHIFTS)
    methods = pd.concat([pd.read_csv(args.out/"real"/"A"/str(seed)/target/"methods.csv")
                         for target in s.TARGETS[:2]], ignore_index=True)
    heldout = pd.read_csv(args.out/"heldout_family_summary.csv")
    if len(table) != 30 or missing or len(methods) != 12:
        raise RuntimeError("Incomplete smoke grid")
    train_h = 20*training/3600
    synth_h = synthetic*(600*25)/(6*5)/3600
    real_h = real*(70*25)/(2*5)/3600
    projected = train_h+synth_h+real_h+fitting/3600
    text = "\n".join([
        "EXPLORATORY — S1 v2 CPU smoke only; not a winner decision",
        "PASS: model A, seed 60; 2 real targets; 5 shared candidates; 6 synthetic shifts.",
        "Smoke shifts: 0,1,4,5 (F1,F2,F5,F6 singles), 30,31 (composites); chosen to exercise both families and held-out path.",
        f"Backend: {jax.default_backend()}, JAX {jax.__version__}, sklearn {sklearn.__version__}",
        f"Synthetic candidates: {len(table)}; guard passing: {int(s.guard_mask(table).sum())}; missing shifts: {missing}",
        f"Centred labels: {int(table.centred_intact_pct.notna().sum())}; trained on reduced smoke only.",
        f"Real records: {len(methods)}; finite intact: {int(methods.intact_pct.notna().sum())}; fallbacks: {int(methods.status.eq('fallback').sum())}",
        "Real outcomes (smoke only):", methods[["target", "method", "status", "intact_pct"]].to_string(index=False),
        "Held-out family (smoke only; undefined not imputed):", heldout.to_string(index=False),
        f"Calibration seconds: {calibration:.3f}; source preparation seconds: {training:.3f}",
        f"Synthetic seconds: {synthetic:.3f}; predictor seconds: {fitting:.3f}; real seconds: {real:.3f}",
        f"Total smoke wall seconds: {perf_counter()-clock:.3f}",
        f"Projected CPU-equivalent serial hours: 20 source preparations={train_h:.3f}, 15000 synthetic candidates={synth_h:.3f}, 1750 real candidates={real_h:.3f}, total={projected:.3f}.",
        f"GPU-hour planning proxy at assumed equal throughput: {projected:.3f}; NOT a GPU benchmark. Actual GPU speed unknown; launcher is CPU only.",
        "Linear candidate-count extrapolation includes per-case overhead scaled as candidate work; actual predictor fit scales with sample count, compilation/amortization and parallelism differ, so estimate is rough.",
        "No Kaggle/Eagle/GPU or forbidden seeds used. AI-use disclosure: ChatGPT implemented and ran this smoke.",
    ])+"\n"
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
