# January exploratory screens — design fixed before implementation

**Exploratory only.** Three screens; no confirmatory execution is authorized by this document. The winner rule is frozen before implementation, smoke tests or results. Base: `duan-principle-v1` at `e10fd5228ce3358e28b8f0b2f309725406311395`.

## Shared setup

- Model A for S1, and models A and C for S2 and S3. Use exactly the existing source training settings for each model, on hemibrain, development seeds 0–9 only.
- Seven real targets in the existing `confirm_design.TARGETS` order; existing v3 protocol, unchanged source-control eligibility and evaluation denominator, 16 adaptation cues, 32 evaluation cues, settle/hold horizons, alignment, guards (burst, collapse, nonfinite), and unadapted fallback. Do not retrain on real targets.
- One shared candidate set per real case (model, seed, target): the first 25 of the existing HTTA-search generator (`tta_baselines.candidates(RANDOM, model, seed, target)`), uniform log-gains in [−1.5, 1.5]^6, PCG64 seeded as in the existing generator ([11019, seed, model index, target index, HTTA-search method index]). The exact same array, in the same order, is supplied to S1, S2, HTTA, Duan and random selectors; S3 is the explicit separate-pool exception. No additional draws or optimizer starts. A nonfinite score is ineligible for that selector; ties go to the lowest candidate index. If no eligible candidate remains, use zero gains, recording the fallback and every rejection.
- Outcome: v3 intact, `intact_pct` (percentage points), from `htta_report.summarize` using `scoring.score` and the existing eligible source controls. Preserve the existing scoring, including its treatment of excluded controls and missing data. Selectors lock their gains and persist candidate objectives, eligibility and selection before any real evaluation. Candidate-wise evaluation is then used for descriptive rank correlations and the supervised oracle only; neither may change any selection.
- Reuse `htta`, `scoring`, `grid`, `pilot`, `search_confirm_design`, `search_confirm_fit`, `duan_baseline`, `stats.py` and `observability.synthetic_shift`. scikit-learn is the only new dependency.

## Comparators

1. none (unadapted/no_refit, all zero log-gains).
2. HTTA-search: lowest eligible HTTA loss among the shared 25 (`search_confirm_fit.search_loss`).
3. Duan-HOLD: lowest eligible PR #21 Duan-HOLD loss among the shared 25 (`duan_baseline.objective`, unchanged).
4. Random: uniform choice among guard-passing shared candidates using a separate fixed PCG64 stream [11019, seed, model index, target index, 991]; if none pass, the unchanged zero-gain fallback.
5. Oracle best-of-25: highest v3 intact among the shared 25 (same guard eligibility; index tie-break), ceiling for those candidate choices, **evaluation only**. Never use oracle scores or evaluation labels to fit on real targets, set gains, calibrate magnitudes, or select a screen.

## S1 — simulation-trained function predictor (A only)

**S1 is label-free on the target only**, not a fully label-free learning method: training on synthetic hemibrain shifts uses simulated v3 outcomes as supervision. Use `sklearn.ensemble.HistGradientBoostingRegressor()` with all defaults, no tuning, no feature selection based on real outcomes. Train once on the synthetic development data.

- 150 shifts total × 25 candidates = 3,750 candidate examples before exclusions, using source seeds 0–9 (15 shifts per seed; zero-based shift 0–14; assign family F[1 + ((15*seed + shift) mod 6)], 25 shifts per family). The shift RNG is `np.random.Generator(np.random.PCG64(50_000 + 100*seed + shift))`. The real-target ordering is fixed and is used only to assign existing 25-prefix candidate RNG streams deterministically to synthetic cases (target index = shift mod 7); no real outcomes are used. Synthetic candidates use exactly the same six-gain distribution and budget.
- F1 per-type scaling (reuse the R-cell structural perturbation from `observability.synthetic_shift`); F2 independent row scaling; F3 independent column scaling; F4 independent synapse dropout; F5 synapse addition/noise (add to zero slots with independent Bernoulli probability; preserve the presynaptic sign convention); F6 block-sum-preserving rewiring (move weights within their post-by-pre type block, preserving each block sum; reuse the within-block rewiring principle of `synthetic_shift` without its additional column scaling).
- Calibrate magnitudes from the seven real reconstruction differences **using wiring only**. Use anatomical connectivity, source–target type/angle alignment and the mapped source connectivity on the target cell indexing, not activities, trained scores or evaluation. Record observed per-type, per-row and per-column input/output scale differences, edge presence/absence changes and within-type-block edge displacement, and match the corresponding synthetic family magnitude to these empirical scales (record the chosen calibration, rates, units and any clipping for reproducibility). F4/F5 rates refer to eligible existing/empty edges respectively; F6 preserves type-block sums. No calibration on real outcomes. Degenerate or missing calibration measurements are reported, not invented.
- Regression target: existing numeric v3 bump-hold outcome field `intact_pct`, in [0,100], computed using the same v3 evaluation on synthetic cases. This is the continuous-valued regression target in the sense of a graded numerical score rather than a binary per-cue label; finite evaluation cues make it discretized, and the existing v3 code has no separate continuous aggregate bump-hold field. Do not invent a surrogate target or change the v3 scoring.
- Inputs: heading-invariant HTTA per-type activity means/stds and their source-relative residuals, plus the four instantaneous EPG shape statistics defined for S2 aggregated over the same HTTA activity window. No cue angles, decoded heading, evaluation traces or endpoint inputs. Apply the same feature definitions to synthetic and real inputs. No fitting to real outcomes.
- Selection: highest predicted score among the shared 25 eligible candidates. Record predictor scores before evaluation.
- Held-out-family check: independent default regressor fitted only on F1–F4 synthetic examples and tested only on F5–F6, with within-shift Spearman of prediction vs synthetic `intact_pct`; report both family-specific and pooled within-shift summaries, valid and undefined counts. This check is descriptive and does not tune the primary regressor.
- Separate **LEAKY UPPER BOUND** control for S1 may use scorer inputs (including task-specific endpoint/temporal information) for analysis only, under a separate name and data path. It is not target-label-free, not a screen, never a comparator in the winner rule, and never an input to the allowed predictor or its training/features/selection. It is computed only as an evaluation diagnostic.

## S2 — shape-aware label-free objective (A and C; no learning)

For each activity sample (one time and one adaptation cue), calculate EPG shape using anatomical angular positions, not the cue heading: population-vector length (magnitude of activity-weighted angular vector, normalized by total EPG activity), circular variance (one minus that normalized length), bump width at half maximum (angular width above half the instantaneous peak), and circular peak count. Use rotation-invariant definitions, with circular wrap-around, and aggregate each statistic over the same HTTA window and all adaptation cues. Compute source shape set points by the same procedure. Report undefined/degenerate shape samples; do not silently impute them. Population-vector length and circular variance are related, not independent evidence; their inclusion and equal weights are fixed now.

Let s be the vector of the four observed shape statistics and r the corresponding source set points. Define

`L_shape = sum_{j: r_j >= htta.MIN_SETPOINT} ((s_j - r_j)/r_j)^2`.

This is the same squared relative-error convention with near-zero reference exclusion as `htta.relative_loss`, with equal weights for all four shape statistics (and no learned scaling). `L_S2 = L_HTTA + L_shape`, with coefficient 1 for both terms, and unchanged HTTA mean/std convention. Select the lowest combined loss among the shared 25 guard-passing candidates, with the shared tie and fallback rules. Source references are activity-derived, no evaluation cues or labels.

## S3 — adaptive gain selection (A and C)

At zero log-gain, measure the target HTTA moments on the adaptation window. Rank the six cell types by their contributions to the existing HTTA squared relative moment mismatch against source set points (mean term plus 0.5 times std term, unchanged near-zero exclusions); break ties by existing cell type order. Adapt only k = 3 types with largest mismatch. Others remain exactly zero.

Budget matched: 25 candidates drawn uniformly in [−1.5, 1.5]^3 on a PCG64 stream initialized with the existing HTTA-search case seed; expand to six dimensions with zeros on inactive types. Same guards, eligible selection and fallback; select lowest HTTA loss. S3 has its own candidate set, not the shared six-dimensional array; report it against HTTA-search at 25 candidates, and against Duan-HOLD on the shared 25 as specified. Report its own candidate-wise rank correlation.

## Leakage boundary for S1 and S2

The allowed-feature extractor receives only the HTTA activity window (200 samples after `pilot.T_CUE + grid.SETTLE`, the slice used by `htta.activity_stats`), anatomical cell types and EPG angular positions and, where needed, the separately computed allowed source set points. It does not receive cue angles. Features must be heading-invariant and must not compare states across time within the hold: aggregate instantaneous statistics and population moments only. A cyclic shift/rotation of the EPG angular origin cannot change the allowed features.

**Forbidden:** heading change, EPG norm ratio over time, anything relative to the cue angle, end-of-hold profile compared with baseline, any input of `scoring.measure` or `scoring.endpoint` from their evaluation path. Do not call `scoring.measure`, `scoring.endpoint` or `read_heading` from the allowed feature extractor. Anatomical angles and activity samples from the specified HTTA window are permitted solely to compute invariant instantaneous shapes; no evaluation traces or derived scorer inputs enter the allowed pipeline. Scorer inputs may appear only in the separate S1 LEAKY UPPER BOUND diagnostic (and in the unchanged evaluation/label path, never as predictor features). The unchanged Duan-HOLD comparator is not an allowed-feature extractor for S1/S2.

## Exploratory statistics and missing data

For each of S1, S2 and S3 report screen minus HTTA-search and screen minus Duan-HOLD in v3 intact percentage points, paired at model × seed × target. Use the existing whole-seed bootstrap conventions (`stats.py`, `search_confirm_design.statistics`): PCG64 RANDOM_STATE = 11019, 2,000 draws, 95% percentile interval (2.5/97.5), resample whole seeds with replacement preserving the target and model pairings; average over the seven targets within seed and model, equal model weights, then average across seeds. S1 uses A only; S2/S3 pool A and C with equal weights. Report per-model estimates as descriptive. Report missing seed/model/target/method records explicitly, no imputation; incomplete pairs are not used in paired estimates and an incomplete required grid cannot qualify a winner. Preserve all rejections, fallbacks and runtimes.

Also report within-case Spearman rank correlation between each selector's selection score and candidate `intact_pct` after evaluation (negative loss for minimized objectives, predicted score for S1, random ranking for random, own candidate pool for S3; none/oracle without an independent selector score have no meaningful independent correlation). Use average ranks for ties; report undefined correlations (too few valid candidates or constant values), valid case counts and descriptive aggregate of per-case correlations; do not replace undefined values with zeros. Oracle is a ceiling, not evidence of ranking quality.

Records missing for infrastructure reasons (crash, timeout, preempted or expired Kaggle/HPC session, out-of-memory) are rerun with identical code, seeds and inputs before the winner decision, and the rerun is logged. Records that complete with nonfinite values, guard rejections or fallbacks are data and are never rerun. If a cell is still missing after two reruns, it is reported as missing and the incomplete-grid rule applies.

## Winner rule (fixed now)

- Eligible: gain over HTTA-search ≥ 3 intact percentage points with paired 95% CI lower bound > 0 on development seeds 0–9, and mean gain over Duan-HOLD ≥ 0 (on the screen's applicable models). Require the complete paired grids for both contrasts.
- Winner: the eligible screen with the largest mean gain over HTTA-search; exact ties resolve in screen order S1, S2, S3.
- If none is eligible: no confirmatory run. The paper reports the screens as exploratory negatives. Missing required data cannot be interpreted as a negative numerical result; report incompleteness explicitly.

## Confirmatory test (later, only after review; not authorized here)

- Fresh seeds 40–49, same seven targets, models A and C where applicable (A only for S1), winner's code frozen by commit hash; use the same 25-candidate protocol and unchanged v3 outcome. No access to these seeds during this task.
- Pass: ≥ 5 intact percentage points over HTTA-search, paired whole-seed bootstrap 95% CI lower bound > 0; Duan-HOLD is a secondary comparison.
- One test only, no amendments after it runs.
- Multiplicity: three screens were tried. Only one goes forward and is confirmed on fresh seeds. These exploratory eligibility thresholds are not confirmatory evidence.

## Staging and provenance

Stage 1: this design alone, commit before code. Stop for review.
Stage 2 (only after approval): CPU-only `screens.py`, `test_screens.py`, `screens_smoke.py` and `kaggle_grids.launch_screens(part, code, base)` (write but do not launch). Tests as requested, regular Python and python -O; smoke: development seed 0, A, two targets, five candidates, six synthetic shifts, `new_study/results/screens/smoke_summary.txt`, with GPU-hour estimate explicitly extrapolated from CPU timing, not a GPU benchmark. Stop for review. No Kaggle, Eagle, GPU or confirmatory runs; never set CONFIRMATORY; never touch main, references/, prereg/, earlier design or result files. Logs include exact commands, full output including failures, elapsed time and AI-use disclosure.

AI-use disclosure: MD Ali Ashraf Yad specified the experimental design and constraints; ChatGPT read the existing code and authored this design document before implementation or results.
