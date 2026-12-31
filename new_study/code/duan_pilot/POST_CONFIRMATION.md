# B4 and X6 — exploratory, post-confirmation

Models A/C, seeds 20–29 and the same seven targets as the amended HTTA-search confirmation. These seeds were already seen; neither analysis is confirmatory. No training or changes to the saved confirmation outputs. Use the same network ZIP, source parameters, alignment, 16 adaptation cues, 32 evaluation cues, settle/hold horizons, v3 scoring and own-control eligibility. Reconstruct the own controls only for evaluation. No evaluation score is passed to the candidate loss or selection.

## B4 — many solutions

Recompute all 200 RandomSearch candidates with the original PCG64 seed rule and exact `search_confirm_fit.search_loss`. Retain the earliest finite minimum passing both burst and collapse guards using the original Selection. Verify status, candidate index and gain vector exactly against the saved 200-budget selection; the loss must agree within rtol=1e-6 and atol=1e-8 (allows backend roundoff, never a different winner). If available, also check the saved fitted gains. Mismatch stops the worker before any held-out candidate evaluation; the failure is recorded in error.csv and verification_failure.csv, including attempted fit cost. Missing selection checkpoints defer cases unless the confirmation recorded a failed search.

Among eligible candidates, evaluate the 10 lowest-loss and the midpoint-ranked member of each of ten evenly spaced loss-rank strata (if fewer than ten, use all). Ties break by original candidate index. Overlapping group members are evaluated once. Save every candidate's loss, gains and eligibility in search_scores.csv; candidates.csv contains the selected candidates' unchanged v3 results, intact percentage, gains and group membership. Save each evaluation's cue-level results and status under candidate_<index>/. Report Spearman within each group (undefined for fewer than two valid observations or constant ranks), all top-group Euclidean distances in six-dimensional log-gain space, and the fraction of scored top candidates within five percentage points of the best scored top candidate; also report that fraction relative to the best of both groups. The denominator and missing evaluations are explicit. No evaluation result reselects the search winner.

## X6 — Structural-prior-search

Compute the zero-shot structural-map prediction using the existing signed type-block row fit. Candidate 0 is exactly that gain vector; the other 199 are uniform in [l_struct-0.75,l_struct+0.75], clipped to [-1.5,1.5]. Use PCG64 [11019, seed, original A/B/C/Ceq model index, existing target index, **12**], a new unused method index. Same loss, guards, earliest eligible minimum and zero-gain fallback as HTTA-search; if the prior or objective is unavailable, record fallback and no fabricated candidate scores. Save the selected gain before held-out evaluation. All 200 draws, including the structural candidate, count toward the budget.

Compare X6 minus saved HTTA-search and Structural-map descriptively using the same paired whole-seed bootstrap from search_confirm_design.statistics, 2,000 draws, seed 11019, 95% percentile intervals, equal model weights. Use identical paired model/seed/target rows; no imputed score for failure, and report missing rows and undefined draws. Pooled intervals require both models' complete X6 and corresponding comparator status grids. No hypothesis or success field is emitted.

## Reproduce

From new_study/code after attaching the original ZIP and amended search_confirm root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
python -O -m duan_pilot.post_confirmation --part CAND_A --phase freeze --confirmation /path/search_confirm --out /path/post_confirmation
python -O -m duan_pilot.post_confirmation --part CAND_A --phase run --confirmation /path/search_confirm --out /path/post_confirmation
python -O -m duan_pilot.post_confirmation --part CAND_A --phase collect --confirmation /path/search_confirm --out /path/post_confirmation
```

Repeat for CAND_C, XS_A and XS_C. Existing `launch_post_confirmation(part, code, base, confirmation=Path("/path/search_confirm"))` in kaggle_grids accepts all six B5/B4/X6 parts, 5 h 25 min per session. Resume the same output root; completed cases/individual candidate evaluations are skipped. A partially scored 200-candidate list restarts on resume; a committed ranking does not. Keep source and confirmation selections identical across sessions (per-case hashes cover source, selection where applicable, raw W and alignment).

Outputs under post_confirmation/candidates and post_confirmation/structural_search: per-part frozen JSON, exact worker commands, per-case selection.npz, search_scores.csv, status.csv and cue-level evaluations; X6 also fit.npz. Collection combines available completed rows into summary.csv, search_scores.csv, failures.csv, pending.csv, source_cost.csv; B4 additionally candidates.csv and distances.csv, X6 paired_cases.csv and stats.csv. Fit forward evaluations count candidate objective calls, backward evaluations are zero; evaluation forward calls and shared source/guard preparation are counted separately, with actual wall seconds. Failed composite source preparation has an unknown forward count. Interrupted, uncommitted operations cannot contribute completed cost records; they may be repeated. All outputs have the exploratory label.

## Provenance

MD Ali Ashraf Yad specified the experiments and approved B5 with the Newton amendment. ChatGPT implemented and tested post_confirmation.py, test_post_confirmation.py and this README, extended the existing launcher, and amended theory_check.py, test_theory_check.py and THEORY_CHECK.md. Existing attribution and AI-use disclosures are unchanged. Only synthetic tests were run; no research results or Kaggle runs.
