# Statistical analysis plan for v3

**Draft for review by N.T.N.** The confirmatory family reanalyzes prespecified v2 hypotheses with fly-aware methods. Checks developed after seeing these data remain exploratory. [v2, §4.9 and Tables S12–S14](https://arxiv.org/abs/2610.29205v2) · [Preregistration](https://doi.org/10.5281/zenodo.23382486)

## Units and outcome definitions

- The connectome analysis has **four independent animals** (male CNS, hemibrain, FAFB/FlyWire, BANC). Versions map to those animals. Versions, seeds, noise levels, and target evaluations are repeated observations. A source network is one trained source-version × seed × noise-level × gain-type combination. Keep its repeated target and protocol evaluations together.
- The Noorman darkness analysis has **10 independent flies**, with five trials per fly. Report each fly's diffusion and the median with a 95% percentile CI from 2,000 whole-fly bootstrap resamples. The observed median is 0.0483 rad²/s (95% CI 0.0249–0.0866). The threshold sweep and fly-394 omission are exploratory. [Noorman per-fly results](results_v3/gap4_noorman_D.csv)
- A run is **rescued** if its held-out 40-step error is strictly below 30°. A run **fails** if its held-out 40-step error is strictly above 80° or the run diverges. Include diverged runs in the denominator of scheduled protocol attempts and count them as failures. Tabulate failed, rescued, intermediate, and missing outcomes. Summarize 200-step errors separately as persistence.
- Select restarts and the best eligible protocol using validation error only. Report error on untouched test headings. The candidates are original, long and restart for `best_warm`, with cold added for `best_all`. An all-divergent set counts as a failure. [Fix C protocol summary](results_v3/fixC_summary.csv)

APPROVED as proposed (N.T.N., 2 Dec 2026): Approve the candidate sets, validation tie-break rule and handling of runs missing for reasons other than divergence. Lock the representation of diverged runs for continuous or rank-based tests and report a sensitivity to that choice.

## Confirmatory family and multiplicity

Apply Holm at familywise α = 0.05 across **three** directional tests. Report the effect, the number of animals and contributing pairs, and both raw and Holm-adjusted p-values.

| Hypothesis | Estimand and test |
| --- | --- |
| H2 · Gain parameterization | Test whether neuron-level gains yield larger transplant ratios `R` (median target error divided by median own error). Pair log ratios by directed source–target animal and average contrasts within each source. Test the mean over four source effects with all 16 fly-level sign assignments. Minimum one-sided p is **0.0625**. The symmetric two-sided minimum is 0.125. |
| H3 · Cell-type gains | Greater wiring distance predicts higher 40-step zero-shot error. Collapse seeds within each direction, average the two directions of each unordered pair, and compute Spearman ρ over the six pairs. Enumerate the 24 animal-label permutations of the distance matrix, permuting rows and columns together to preserve shared endpoints. |
| H3 · Neuron-level gains | Repeat the same exact unordered-pair permutation test for neuron-level gains. |

Retain H1's median transplant ratio and H4's mechanism counts as prespecified decision-rule summaries without p-values. Report H5 and the Noorman drift estimates descriptively. [v2 statistics](results/stats_table.csv) · [Fix B](results_v3/fixB_stats.csv)

APPROVED as proposed (N.T.N., 2 Dec 2026): Approve the Holm family, directions, distance metric and H3 endpoint. Use registered zero-shot error as proposed, with the v2 ratio `R` as sensitivity. Confirm any historical convergence exclusions for ratio analyses. Lock any new confirmatory hypothesis and identify independent data or an untouched holdout before evaluation.

## Exploratory analyses and equivalence

- **Distance after refit.** Reproduce Fix B's exact permutation on 10 unordered version pairs after combining directions (ρ = 0.673, nominal p = 0.0195). That pair-label permutation relies on exchangeability of pair summaries despite shared animals. Report it as a conditional sensitivity and use animal-label permutations on the six canonical pairs for an animal-level check. Report leave-one-animal-out effects descriptively. [Fix B](results_v3/fixB_stats.csv)
- **Noise trade-off.** Collapse seeds to one 40-step median per fly × noise level at each endpoint (clean own wiring and weights ×0.95). Permute noise labels within each fly and test the increasing and decreasing Spearman trends in their specified directions. Show the full design and the historical convergence-screened sensitivity. For Monte Carlo permutations, record the exceedance count `b` and draw count `B` and calculate `(b + 1)/(B + 1)`. With zero exceedances in at least 10,000 draws, report **p < 1e-4** and disclose the resolution. For exact tests, include the observed assignment in the reference distribution. [Fix B](results_v3/fixB_stats.csv) · [v2 reconciliation](results_v3/rho083_reconciliation.md)
- **Refit protocols.** Use the Fix C tables as descriptive results. At level 0.5, between-fly rescues were 19/102 for original and 56/101 for `best_all`. Replace the network × target Wilcoxon p-values with fly-level summaries. Pair protocols by source, target, seed and level, collapse seeds and versions within directed animal pairs, then summarize within source fly. Report fly effects and rescue and failure fractions with denominators. Where justified, use exact source-fly sign-flips. Cluster-bootstrap source networks with target and protocol rows intact, nested inside source-animal resampling for across-animal intervals. Single-animal categories support conditional summaries. [Fix C summary](results_v3/fixC_summary.csv) · [Fix C paired output](results_v3/fixC_paired.csv)
- **Equivalence.** Any “no difference” claim requires both one-sided equivalence tests against the prespecified **±15°** margin, or the corresponding 90% CI wholly inside that margin at unadjusted α = 0.05. For a confirmatory equivalence endpoint, enter the larger of the two one-sided p-values into Holm. For detector versus between-fly refit error, resample matched source-network clusters jointly within eligible source animals. The existing Fix B interval of −43.6° to 29.2° does not establish equivalence. The same-fly detector comparison comes from FAFB alone. [Fix B](results_v3/fixB_stats.csv)

APPROVED as proposed (N.T.N., 2 Dec 2026): Approve the fly-level refit aggregation, the prespecified protocol contrasts and levels, and the eligible sources and estimand for each equivalence claim. Confirm that ±15° is scientifically meaningful for those claims.
