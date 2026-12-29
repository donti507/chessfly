# HTTA v1.1 CONFIRMATION — fixed before results

This is a new-seed confirmation of HTTA-6-meanstd. No model, target,
condition or hyperparameter will be selected from these results. Use the
PR #12 implementation at d3f544e with the following fixed design.

## Primary and secondary results

**Primary.** For each model × target × seed calculate the v1 gap
(HTTA-6-meanstd intact % − no_refit intact %) / (oracle intact % −
no_refit intact %). Do not clip. Denominators below 5 percentage points,
including negative values, are undefined. Exactly 5 qualifies. Retain the
reason and count each undefined gap. Within each of the 28 model × target
pairs take the arithmetic mean of defined seed gaps as in v1. Take the
median of those pair means, giving each estimable pair equal weight.
Report all pairs, including those without a defined gap.

**Success requires the lower bound of the primary 95% bootstrap confidence
interval to be strictly greater than zero.** Report an undefined result if
there are no defined gaps or no estimable bootstrap samples. No secondary
outcome can substitute for the primary.

**Secondary.** Subtract CTIN-static intact % from HTTA-6-meanstd intact %
within the same model, target and seed. Average available paired differences
over model × target pairs for each seed. Report these 10 values and their
mean in percentage points with a 95% seed bootstrap interval. This contrast
does not depend on either oracle performance or gap eligibility.

**Resampling.** Use 1,000 draws of ten seed IDs with replacement from
10–19, NumPy PCG64 random state 11019. Apply each draw jointly to every
model, target and condition, keeping repeated seed IDs and recomputing
both statistics. Use linear-interpolated 2.5th and 97.5th percentiles of
defined replicates. Report undefined replicate counts and retain all draws.
Never resample starts or targets independently. Missing fits, failures or
no eligible starts are missing observations, never zero intact rates.
Reject missing design rows, duplicate keys and out-of-design data before
analysis. Only a complete H3 + H4 design can produce the confirmation call.

## Design

- H3 covers A and B. H4 covers C and Ceq. Use only seeds 10 through 19.
- A, B and C retain v1 base training. Ceq uses model C with 3,000 updates,
  initial learning rate 0.01, bias +0.5 and relative silence floor. This is
  the specified B2 winner C_lr_0.01_bias_0.5. No grid search is run.
- Use fafb, mcns, banc, fafb_buhmann, fafb_unfiltered, banc_v626 and
  mcns_neuprint. Omit mcns_v09. Use the same wiring alignment checks.
- Use no_refit, CTIN-static, HTTA-6-meanstd and oracle only. Follow
  [v1](HTTA.md) for all other settings including the 1e-6 mask, 16 offset
  adaptation headings, constant Adam rate 0.03 for 200 updates, supervised
  oracle, settle 50, 32 evaluation headings and 200 uncued scored steps.
  Compute intact percentages among starts with eligible own controls.
  Keep all statuses, class counts, drift summaries and exclusions.

## Execution and audit files

Attach this repository including its wiring archive as one Kaggle input.
Use [the two CPU cells](htta_confirmation.ipynb) with four available cores.
Each starts up to four pinned workers, with a 5 h 50 min cutoff for the
worker phases. This is a time budget, not a measured runtime. Rerun the
same cell with its saved output directory to resume. Keep H3 and H4
separate. Each directory contains a frozen protocol, training and Adam
checkpoints, fit snapshots, per-start scores and per-seed summaries.

When both directories exist in /kaggle/working, the launcher computes
statistics in htta_v11_stats. For separate sessions, retain both
per_seed.csv files and run from new_study/code with the saved paths:

```bash
python -B -O -m duan_pilot.stats --out htta_v11_stats \
    htta_v11_H3/per_seed.csv htta_v11_H4/per_seed.csv
```

- confirm_stats.csv contains both estimates, intervals, primary decision
  and coverage counts. Blank numeric values denote undefined quantities.
- all_fits.csv preserves all 1,120 status rows, reasons and metrics.
- seed_target.csv records the 280 paired comparisons and gap reasons.
- per_target.csv and per_seed_stats.csv report all 28 pairs and 10 seeds.
- bootstrap.csv retains the seed IDs and estimates for every draw.
