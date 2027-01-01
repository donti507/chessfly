# EXPLORATORY — Functionally weighted wiring distance (FWD)

Do wiring differences weighted by how much the trained source model depends on
them predict transfer failure better than plain type-level wiring distance
(`grid.distance`)?

## Source sensitivity and distance

Use CPU only. The primary analysis uses model A trained on hemibrain, development
seeds 0–9 only. Exclude seeds 40–49 from all work.

For each trained source, use `jax.grad` to differentiate the existing supervised
hold loss on the source network with respect to wiring at the source weights.
Keep the other trained parameters fixed. Use source labels only. Never use
target outcomes to compute sensitivities or distances.

$$
S_{ij}=\left|\left.\frac{\partial L_{\mathrm{hold}}}{\partial W_{ij}}\right|_{W=W_S}\right|.
$$

Reuse that sensitivity matrix for all seven real targets. Map each target onto
source indexing with the existing alignment, then compute

$$
\mathrm{FWD}=\frac{\sum_{ij} S_{ij}|W_{T,ij}-W_{S,ij}|}
{\sum_{ij} S_{ij}|W_{S,ij}|}.
$$

## Paired comparison

Read the previously computed v3 `intact_pct` values from the PR #28 screens
output for seeds 0–9, matching model, seed and target. Analyze `none`
(zero-shot) and `HTTA-search` separately. For each outcome, pool the 70
seed × target cases and report both Spearman correlations and their difference

$$
\Delta=\rho_s(\mathrm{FWD},-\mathrm{intact\_pct})
-\rho_s(\text{type distance},-\mathrm{intact\_pct}).
$$

Bootstrap whole seeds with random seed 11019 and 2,000 draws. In each draw,
sample ten seeds with replacement, retaining all seven targets for each
occurrence. Recompute both correlations on the same resample and subtract.
Use the 2.5th and 97.5th percentiles of the differences for a 95% CI.

## Fixed decision

**PASS** only if model A on `none` has observed Δ ≥ 0.10 and the CI lower
bound is strictly positive. Otherwise report **REJECTED** as observed.
Repeat the analysis for model C as secondary and EXPLORATORY. Neither model C
nor `HTTA-search` can change the decision. Report all results as EXPLORATORY.

Design specified by the requester and documented by OpenAI Codex.

## Secondary within-seed analysis (EXPLORATORY)

Type distance is identical across seeds for each target, while FWD can vary
by seed. For each model and outcome, rank the seven targets within each
seed using average ranks for ties. Compute Spearman correlations of FWD and
type distance separately with negative intact percentage within that seed.
Report each correlation averaged equally over the ten seeds and the difference
of those means. This secondary comparison leaves the pooled decision unchanged.
