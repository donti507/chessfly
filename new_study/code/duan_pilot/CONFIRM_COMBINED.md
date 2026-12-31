# Combined-objective confirmation, design fixed before results

Base d72171e6423e60de47cc0a8ad4609026589df8f8 (PRs #20 and #21 merged).
Fresh seeds 30–39, models A and C; no results from these seeds used to set
this design. Motivation is exploratory: HTTA-search vs Duan-search was
+0.1 pp [-4.7, 5.1], and B4 found weak ranking among low-loss candidates.
This is a fixed-design follow-up, not a change to the original preregistration.

## Experiment
Train each seed's hemibrain source using exactly PR #13 / search_confirm:
confirm_design.setting(model), grid_fit.make_update/train and htta_runner.source.
Same target ordering (fafb, mcns, banc, fafb_buhmann, fafb_unfiltered,
banc_v626, mcns_neuprint), alignment, 16 adaptation cues, disjoint 32 evaluation
cues, v3 scoring/eligibility, settle/hold lengths and burst/collapse guards.

One shared candidate trace per draw: 200 draws from the existing
tta_baselines.candidates(RandomSearch, model, seed, target), PCG64 seed vector
[11019, seed, original model index, original target index, original RandomSearch
method index + 1]. Six uniform log-gains in [-1.5, 1.5], original order.
Compute HTTA relative mean/std loss and the unchanged PR #21 Duan HOLD loss
(stability, anchor, entropy, small L1/L2) from the same trace; use target counts
as in PR #21. No evaluation cues or labels in selection. Duan loss uses no
source activity statistics. Save the complete candidate table before evaluation.

Methods:
1. no_refit: zero log-gains.
2. HTTA-search: earliest minimum finite HTTA loss among guard-passing draws.
3. Duan-search: earliest minimum finite Duan loss among guard-passing draws.
4. Combined-rank (primary): among guard-passing draws with both losses finite,
   separately assign ordinal ranks (1 best; ties by candidate index). Minimize
   rank_HTTA + rank_Duan; ties by lower HTTA rank then index.
5. Combined-top5-mean: mean the log-gains of the first five in Combined-rank
   ordering (all if fewer than five). Check the same guards on this extra
   forward. If it fails a guard or is nonfinite, use method 4's winner and
   record the fallback. No additional candidate search.
6. HTTA-top10-Duan: take the first ten HTTA-ranked jointly eligible draws
   (all if fewer than ten), minimize Duan loss, ties by index.

The single-loss methods retain their original individual finite-loss
eligibility; combined methods require both losses finite. If no eligible
candidate (or fitting fails), fall back to unadapted transfer, logging why;
no fabricated score for training/alignment/evaluation failures. If source
moments are unavailable, Duan can still select using target-only loss;
HTTA-dependent methods fall back. Rejection indices and flags saved.
Record actual shared fit forwards (200 plus optional mean-check), backwards
(zero), preparation and wall time once per case; method rows reference the
shared cost, not five independent searches. Record training/evaluation costs
separately. Selection checkpoint saved before any target evaluation.

## Pre-stated analysis
Intact percentage, paired target differences averaged within model/seed,
equal model weights. Whole seed IDs resampled jointly over models with
replacement, 2000 PCG64 draws (RANDOM_STATE=11019), 95% percentile CI.
Primary pooled A+C contrasts:
- H4: Combined-rank minus Duan-search > 0.
- H5: Combined-rank minus HTTA-search > 0.
Success iff lower 95% bound > 0.
Secondary (no success label): Combined-rank vs no_refit; Combined-top5-mean
and HTTA-top10-Duan each vs HTTA-search and Duan-search; per-model contrasts
for all pairs. Pooled inference requires all six method rows for all seeds,
models and targets; terminal failed rows are reported as missing outcomes,
not imputed, and only finite paired differences contribute. Report defined
seeds/draws, missing seed IDs and matched targets; draws with an entirely
missing model are undefined. Same seed draws for every contrast.
Optional Oracle-5 on the same saved sources, no retraining, for descriptive
gap closed using the search_confirm ceiling convention and 5pp denominator
threshold; it does not affect H4/H5, selection, or completeness.

## Execution
CB_A / CB_C: training plus six methods, separate combined_confirm root,
CPU, 5h25m per session; preserve root to resume. ORC_A / ORC_C optional,
read saved sources only. Existing training progress and completed case
checkpoints are reused; interrupted incomplete candidate sweeps restart.
Collect per_seed, candidate tables, cost, failures, pending, stats and
optional gap-closed reports. No Kaggle launch before review.
AI provenance: ChatGPT authored this design and implementation under
MD Ali Ashraf Yad's instructions; no changes to references/ or prereg/.

## Results (seeds 30–39, as preregistered)

- H4: +1.5 [−5.1, 7.8]. **Failed.**
- H5: +1.9 [−2.1, 5.8]. **Failed.**
- HTTA − none: +13.1 [10.1, 16.0] (third replication).
- HTTA − Duan: −0.4.
- Secondary, not preregistered as primary: HTTA-top10-Duan +4.1 [0.0, 8.2].
- Model C seed 32 missing.
