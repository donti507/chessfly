"""CPU-only smoke: A seed 0, two evaluated real targets, five candidates, six shifts."""
import argparse
from pathlib import Path
from time import perf_counter

import jax
import pandas as pd

from . import confirm_design, grid_fit, screens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Scratch results and source checkpoint")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--training-seconds", type=float, default=None,
                        help="Measured prior seed-0 preparation if source checkpoint already exists")
    parser.add_argument("--prior-synthetic-seconds", type=float, default=0.,
                        help="Measured completed synthetic work from prior interrupted smoke invocation")
    args = parser.parse_args()
    clock = perf_counter()
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    t = perf_counter()
    hb, targets, checks, magnitude = screens.prepare_wiring(args.out/"wiring")
    calibration_seconds = perf_counter()-t
    print("Wiring-only seven-target calibration (two targets evaluated)", magnitude, flush=True)
    setting = confirm_design.setting("A")
    t = perf_counter()
    cached = (args.out/"A"/"0"/"source.npz").exists()
    source = screens.source_for(args.out, hb, "A", 0,
                                grid_fit.make_update(grid_fit.configured(hb, setting)))
    source_seconds = perf_counter()-t
    if source is None:
        raise RuntimeError("Source unavailable; no fabricated smoke result")
    t = perf_counter()
    for shift in range(6):
        screens.synthetic_case(args.out, source, 0, shift, magnitude, budget=5, smoke=True)
    synthetic_seconds = perf_counter()-t + args.prior_synthetic_seconds
    t = perf_counter()
    predictor, leaky = screens.fit_predictors(args.out, seeds=(0,), shifts=6)
    predictor_seconds = perf_counter()-t
    t = perf_counter()
    for target in screens.TARGETS[:2]:
        screens.real_case(args.out, source, 0, targets[target], checks[target], predictor, leaky, budget=5)
    real_seconds = perf_counter()-t
    synthetic, missing = screens.synthetic_table(args.out, (0,), 6)
    methods = pd.concat([pd.read_csv(args.out/"real"/"A"/"0"/target/"methods.csv")
                         for target in screens.TARGETS[:2]], ignore_index=True)
    heldout = pd.read_csv(args.out/"heldout_family_summary.csv")
    if len(synthetic) != 30 or missing or len(methods) != 16:
        raise RuntimeError("Incomplete smoke grid")
    training = args.training_seconds if cached else source_seconds
    # CPU timing extrapolation only; no empirical GPU speedup measured.
    train_hours = None if training is None else 20*training/3600
    synthetic_hours = synthetic_seconds*(150*25)/(6*5)/3600
    real_hours = real_seconds*(140*25)/(2*5)/3600
    projected = None if train_hours is None else train_hours+synthetic_hours+real_hours+predictor_seconds/3600
    report = [
        "EXPLORATORY — January screens CPU smoke only; not a winner decision",
        "PASS: model A, seed 0; 2 real targets; 5 shared candidates, 5 sparse candidates per case; 6 synthetic shifts.",
        f"Synthetic candidates: {len(synthetic)}; guard passing: {int(screens.guard_mask(synthetic).sum())}; missing shifts: {missing}",
        f"Real method records: {len(methods)}; finite intact: {int(methods.intact_pct.notna().sum())}; fallbacks: {int(methods.status.eq('fallback').sum())}",
        "Real outcomes (smoke only):", methods[["target", "method", "status", "intact_pct"]].to_string(index=False),
        "Held-out-family within-shift Spearman (undefined values not imputed):", heldout.to_string(index=False),
        f"Calibration seconds: {calibration_seconds:.3f}; source preparation seconds: {source_seconds:.3f}; cached source: {cached}",
        f"Source training seconds: {training}; synthetic seconds: {synthetic_seconds:.3f}; predictor seconds: {predictor_seconds:.3f}; real seconds: {real_seconds:.3f}",
        f"Smoke wall seconds (this invocation, excluding prior cached source and earlier synthetic work): {perf_counter()-clock:.3f}",
        f"Full CPU-equivalent hours: training={train_hours}, synthetic={synthetic_hours:.3f}, real={real_hours:.3f}, total={projected}",
        f"Kaggle GPU-hour planning proxy at assumed 1x CPU throughput: {projected}; NOT a GPU benchmark, actual GPU throughput unknown; existing launcher is CPU-only.",
        "No Kaggle/Eagle/GPU or forbidden seeds used. AI-use disclosure: ChatGPT implemented and ran this smoke.",
    ]
    text = "\n".join(report)+"\n"
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
