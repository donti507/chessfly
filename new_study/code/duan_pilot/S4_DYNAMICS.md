# S4 dynamics screen — EXPLORATORY

Does a dynamics-based, label-free score pick better repairs than HTTA’s moment loss?

This Stage 1 design freezes all settings before implementation. No tuning. Reuse the common screen machinery from [PR #28](https://github.com/donti507/chessfly/pull/28) at `db040a87499800fc9e53080ab06d3d7899d8355e`, including `screens.shared_candidates` and the conventions in `SCREENS.md`. Keep that PR separate. S4 explicitly allows temporal comparisons within a hold, extending the earlier instantaneous-feature rules.

## S4 score

S4 is a simplified, DSA-inspired comparison of dynamic mode decomposition (DMD) spectra. It does not implement full DSA.

1. Use exactly HTTA’s adaptation activity window for each of 16 adaptation cues, taking 200 samples starting at `pilot.T_CUE + grid.SETTLE`. The selector receives activity and anatomy only. Exclude cue labels, decoded headings, drift and evaluation outcomes.
2. At every sample form a 21-dimensional state. Average EPG activity within each of 16 equal anatomical angle bins using EPG angles. Append one mean activity for each of the five other cell types in fixed type order. Use the same coordinates across reconstructions.
3. Form five-lag delay vectors within each cue trajectory. Collect adjacent delay-vector pairs within each cue, then concatenate the pairs across all 16 cues. Never fit a transition across cue boundaries. Fit one least-squares linear operator mapping each vector to its successor. Sort eigenvalues by descending magnitude and retain the first eight. Order conjugate pairs consistently by principal argument for equal magnitudes.
4. Repeat the identical computation on the corresponding source network to obtain the reference spectrum. Pair eigenvalues by sorted position. Select the eligible candidate with highest S4, meaning closest to the source dynamics.

$$
S_4=-\sum_{j=1}^{8}\left|\operatorname{Log}(\lambda_{\mathrm{target},j})
-\operatorname{Log}(\lambda_{\mathrm{source},j})\right|.
$$

Use the principal complex logarithm on each eigenvalue separately. Preserve invalid scores and report failures. A cyclic rotation of the EPG bins permutes coordinates in every lag and should leave S4 unchanged.

## Leakage gate before any real-target result

Use S1 v1 synthetic families and generation rules from PR #28, source model A, seeds 0–9, 15 shifts per seed and 25 candidates per shift. Across the 150 shifts × 25 candidates compute one pooled Spearman rho between S4 and the scorer’s graded heading drift. Compute drift exclusively on the evaluation path for this gate. Never feed it into candidate selection.

Report signed rho, valid count out of 3,750 and any exclusions before inspecting real-target results. Use average ranks for ties. If |rho| > 0.8, declare S4 **LEAKY**, report it only as a leaky control and disqualify it from winning. Equality passes. An undefined correlation or incomplete required grid cannot establish a pass.

## Development screen

Use seeds 0–9, models A and C and the seven real targets in `confirm_design.TARGETS` order. For each of 140 cases reuse the exact same 25 HTTA-search candidates as PR #28. Preserve generation seeds, order, guards, eligibility, fallback and v3 intact denominator. Compare S4 against HTTA-search (minimum eligible moment loss), Duan-HOLD, random, none and oracle best-of-25. The oracle uses evaluation outcomes only and provides a ceiling.

Report S4 minus HTTA-search and S4 minus Duan-HOLD in v3 intact percentage points. Pair by model, seed and target. Average the seven targets within each seed and model, weight A and C equally, then average seeds. Bootstrap whole seeds with replacement, keeping methods, models and targets paired, using PCG64 seed 11019 and 2,000 draws. Report 95% percentile intervals (2.5th and 97.5th percentiles). List missing cells, rejections and fallbacks without imputation.

After evaluation, also report within-case Spearman correlations of candidate selection scores against candidate `intact_pct`, orienting scores higher-is-better. Use average ranks for ties. Give per-case results, descriptive aggregate, valid counts and undefined cases. None and oracle have no independent ranking score. This diagnostic is separate from the synthetic drift gate.

## Decision and review

S4 qualifies only if the leakage gate passes, required grids are complete, the gain over HTTA-search is at least 3 intact percentage points with a 95% CI lower bound strictly above zero, and the gain over Duan-HOLD is at least zero. Report an incomplete screen explicitly.

Only a qualifying result may advance to the separate, reviewed confirmation in `SCREENS.md`. Freeze the winner by commit and run once on fresh seeds 40–49 with the same models, targets and candidate protocol. Require at least 5 intact points over HTTA-search and a paired 95% CI lower bound above zero. Duan-HOLD is secondary. No confirmation seeds may be accessed in this screen.

Stop for design review. Stage 2 requires approval before implementation, CPU tests in Python and Python -O (including a known linear spectrum and cyclic EPG-bin rotation), CPU smoke, a runtime estimate and a Kaggle launcher written without execution. Stop again for review.

Design specified by the requester and documented by OpenAI Codex.

Model C seeds 0 and 2 have zero eligible cues under the existing source
eligibility rule (as in PR #28). Source-ineligible cells are excluded
from all comparators alike, exactly as PR #28's statistics did, and are
reported. 'Complete grids' means no infrastructure-missing cells (crash,
timeout, expired session, out-of-memory; rerun per the PR #28 rule).
Source-ineligible cells do not make a grid incomplete.
