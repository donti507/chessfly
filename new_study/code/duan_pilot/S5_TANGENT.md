# S5 tangent-defect score — EXPLORATORY

Does reranking HTTA-search repairs by their tangent defect improve v3 intact percentage? **Prediction:** the S5 gain over HTTA-search is larger on model C (ReLU) than on model A. Report both gains and their difference, C minus A.

## L2 information boundary

Report S5 separately from label-free L3 selectors. S5 is L2, task-aware without labels. It may use wiring-derived ring phases, synthetic bump initial states, Jacobians and slow-point searches. Forbid cue values, decoded heading, trained readouts, cued hold trajectories and any scorer input. Output state-space quantities only. Never track bump angles over time.

Source preparation supplies one settled type-wise bump profile from the source model’s own adaptation activity without cue labels. Only the aggregate profile reaches S5. HTTA supplies shortlist identities separately. Lock both S5 choices before evaluation. Scorer outputs enter evaluation and diagnostics only.

## Frozen score and selection

All settings are fixed before implementation. No target-based calibration or tuning.

1. Infer each EPG neuron’s ring phase from wiring alone by classical multidimensional scaling of EPG connectivity. Take the angle of the first two coordinates. For each other neuron use the synapse-weighted circular mean phase of its EPG partners.
2. Construct K = 16 synthetic initial states by circularly shifting the source profile onto the candidate network’s phases at 16 equally spaced angles around the ring.
3. For each candidate gain let F be its one-step zero-input state map. Relax each initial state for 20 input-free steps. Starting there, minimize $q(x)=\\|F(x)-x\\|_2^2$ with SciPy L-BFGS-B, maxiter 200.
4. At each resulting slow point $x_k$, compute $J_k=DF(x_k)$ with `jax.jacfwd`. Choose the multiplier $\\lambda_{1,k}$ closest to 1 in the complex plane. Use unit Euclidean norm left and right eigenvectors satisfying $u_k^*J_k=\\lambda_{1,k}u_k^*$ and $J_kv_k=\\lambda_{1,k}v_k$. The star denotes conjugate transpose. Lower TDS is better.

$$
\\mathrm{TDS}=\\frac{1}{16}\\sum_{k=1}^{16}
\\frac{|u_k^*(F(x_k)-x_k)|}{|u_k^*v_k|}.
$$

5. Require slow-point EPG contrast at least the floor and $|\\log\\lambda_{1,k}|$ at most the bound at every start. Set and record both thresholds **only on the hemibrain source** before target scoring. Reject failed guards and undefined scores. Never average only the surviving starts.
6. **Primary:** freeze HTTA-search’s five best eligible candidates, then select the lowest TDS among bump survivors on that shortlist. Do not backfill from outside it. **Secondary:** minimize TDS across all eligible survivors in the full pool. Use shared candidate order for ties and the existing unadapted fallback if no choice survives. Report rejections and fallbacks. Only the primary can advance.

## Development screen

Reuse `screens_common` and [PR #32](https://github.com/donti507/chessfly/pull/32) at `75641cd6e97dfe5fd04e8fdcc6c3f8075dc7d302` for the case runner, source checkpoints, guards and identical 25 shared candidates per case. Keep PR #28 separate. Use seeds 0–9, models A and C and all seven targets in `confirm_design.TARGETS` order. Compare against HTTA-search, Duan-HOLD, random, none and the evaluation-only best-of-25 oracle.

Audit all 140 cases. Report and exclude source-ineligible cells equally across methods under the existing source rule (model C seeds 0 and 2 have zero eligible cues). These exclusions leave the grid complete. Log and retry infrastructure failures at most twice with identical inputs per PR #28. Outstanding missing cells prevent qualification. Retain completed numerical failures and fallbacks.

Pair methods within model, seed and target. Report v3 intact percentage-point differences. Average targets within each seed and model, then average eligible seeds within each model and weight the models equally. Resample whole seeds with replacement using the same paired indices across targets, models and methods, PCG64 seed 11019, 2,000 draws and a 95% percentile interval.

After selections are locked, report within-case Spearman correlation of raw TDS versus intact percentage among bump-surviving candidates in the full pool. Use average ranks for ties. Report undefined cases and valid counts without zero imputation. Apply the same target, seed and equal-model averaging to defined correlations. **Early kill if the aggregate is below 0.2.** This literal signed criterion penalizes negative correlations even though lower TDS paired with higher intact yields a negative correlation. Report the sign explicitly. No sign flip or absolute value after seeing results.

## Advancement and review boundary

With a complete grid and the early-kill check passed, require all of the following for the primary selector.

- At least 3 intact percentage points over HTTA-search with the paired 95% CI lower bound strictly above zero.
- At least zero points over Duan-HOLD.
- Non-negative gain over HTTA-search on at least five of seven targets, averaging eligible seeds and weighting models equally within each target.

Only after qualification and separate approval, follow PR #28’s `SCREENS.md` for one frozen confirmation on fresh seeds 40–49. Require at least 5 intact points over HTTA-search and a paired 95% CI lower bound above zero. No access to those seeds during development.

Stop for Stage 1 review. Stage 2 requires approval before implementation, CPU tests in Python and Python -O, CPU smoke, a runtime estimate and a Kaggle launcher written without execution. Test a known 2-D slow point, zero TDS on an exactly symmetric toy ring, positive TDS after tangential perturbation, left eigenvectors and rotation invariance. Stop again for review.

Design supplied by the requester and documented by OpenAI Codex.
