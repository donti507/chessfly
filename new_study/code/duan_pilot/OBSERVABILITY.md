# Observability decomposition: frozen design

Design only, fixed before implementation and results. The 240-case experiment requires separate approval after P0 and a code freeze. No experiments have been run for this design.

## Hypothesis

> After label-free gain adaptation (HTTA-search v1.1), residual functional failure tracks the **non-repairable component** of the wiring shift, not the size of the shift. A shift of any size that per-type postsynaptic gains can fully undo should be repaired. A shift with little type-level change but a large non-repairable component should not be.

The type-level wiring distance (`grid.distance`) measures the size of the shift. The structural residual `R_struct` measures the non-repairable part. The claim is supported only if `R_struct` predicts failure beyond type-level distance **and** beyond HTTA's own final label-free loss. In the existing `grid.distance`, the distance is the relative Frobenius difference between unsigned anatomical type-block input matrices, with each block sum divided by its postsynaptic type count; it takes network dictionaries containing `C` and `tid`, not bare fitted weight arrays. The structural residual is instead computed on the aligned effective weights. The synthetic generators must preserve the quantity measured by the existing function, not redefine it.

## Definitions

Source weights `W_S` (hemibrain-trained), target weights `W_T` (same neurons in the synthetic experiment), and type labels `tid` with types k = 1..6. Let `R_k` be the set of rows (postsynaptic neurons) of type k.

Structural gains, the closed-form per-type row projection:

```
g_hat_k = <W_T[R_k,:], W_S[R_k,:]>_F / ||W_T[R_k,:]||_F^2
```

Repairable part: `diag(g_hat) W_T`. Non-repairable component:

```
E_perp = diag(g_hat) W_T - W_S
R_struct = ||E_perp||_F / ||W_S||_F
```

Here `diag(g_hat)` scales each row by its type's gain. `R_struct = 0` exactly when some per-type postsynaptic gains map `W_T` onto `W_S`.

Secondary, report only: the non-repairable share

```
rho = ||E_perp||_F / ||W_T - W_S||_F    (undefined when W_T = W_S)
```

Statistics Jacobian at log-gains `l` (12 × 6: per-type mean and std over the 16 grid cues), by central differences with `h = 1e-4`:

```
J[:, k] = (s(l + h e_k) - s(l - h e_k)) / (2h)
```

Observability index (exploratory): let `P_null` be the projector onto the right-singular vectors of `J` whose singular values are below `1e-3 * sigma_max`. Then

```
omega = ||P_null grad_l F|| / ||grad_l F||
```

where `grad_l F` is computed on the source model by finite differences of v3 intact %.

Gap closure, using the existing `htta_report.gap_closed`:

```
closure = (F_HTTA - F_none) / (F_oracle - F_none),    F = v3 intact %
```

Cases with `F_oracle - F_none < 5` points are reported separately, because closure is undefined there.

## Synthetic shift cells (for the later 240-case experiment)

| Cell   | Generator                                                                                                                                    | Expected type-level distance | Expected R_struct |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- | ----------------- |
| R-low  | W_T = D W_S, log d_k \~ U[−0.3, 0.3]                                                                                                         | low                          | 0                 |
| R-high | W_T = D W_S, log d_k \~ U[−1.0, 1.0]                                                                                                         | high                         | 0                 |
| N-low  | per-neuron row scaling exp(z_i), z_i \~ N(0, σ), rescaled so that exactly what `grid.distance` measures is unchanged                         | ≈ 0                          | high              |
| N-high | per-presynaptic-type column scaling exp(c_k), c_k \~ U[−a, a], plus a 20% edge reshuffle inside each type block that preserves the block sum | high                         | high              |

- RNG: `np.random.Generator(np.random.PCG64(40_000 + 100*seed + draw))`.
- σ and a are calibrated before the experiment, using only the 7 real targets' wiring and never their outcomes, so that the N cells cover the range of `R_struct` seen on real targets. Record the chosen values and how they were obtained.
- Design: 10 seeds (40–49) × 2 models (A, C) × 4 cells × 3 draws = 240 cases.
- The supervised oracle (`htta.oracle_step`) is evaluation only. Its output goes in a separate file that the predictor code never imports.

## Preregistered tests and criteria

Uncertainty: paired whole-seed bootstrap, 2000 draws, `RANDOM_STATE = 11019`, equal model weights.

- **P0 (CPU sanity; must pass before any GPU run):** criteria listed in Stage 3 below.
- **P1, failure locus:** mean closure (R cells) − mean closure (N cells) ≥ 0.15, with the 95% CI lower bound > 0. Descriptive only: R-cell closure ≥ 0.90.
- **P2, decisive:** closure(R-high) − closure(N-low) ≥ 0.10, with the CI lower bound > 0. Also, the partial Spearman correlation between `R_struct` and residual failure (1 − closure), controlling for type-level distance and HTTA final loss, must be ≥ 0.30 with CI lower bound > 0.
- **P3, out-of-sample:** a plain logistic classifier for failure (closure < 0.5), with no tuned regularisation. Fit on seeds 40–44 using the baselines only (type distance, raw distance ||W_T − W_S||\_F/||W_S||\_F, HTTA final loss) and again with `R_struct` added. Test on seeds 45–49. Pass: AUC gain ≥ 0.05, with the bootstrap CI over test seeds excluding 0.
- **P4, cue control:** 20 N cases rerun with 64 grid cues instead of 16. Prediction: closure changes by less than 1 point. This is a check, not a claim.

Decision rules:

- **Go:** P0, P1 and P2 pass, and P3 passes or misses by less than 0.02.
- **Stop:** P0 fails or P2 fails.
- Anything else is reported as is, with no main-track claim.
- No threshold may change after results are seen. Any changed rule is a new exploratory analysis.

## Leakage rules

- Seeds 40–49 are used once, after P0 passes and the code is frozen by commit hash.
- No HTTA-search, `R_struct` or classifier hyperparameter is chosen on seeds 40–49.
- The oracle output file is never read by predictor code.

## Stage 3: P0 (CPU sanity gate; planned only)

- Use **development seeds 0, 1, 2 only** (never 40–49), models A and C, and R-low plus R-high with 10 draws each: 120 cases.
- Use source parameters only if they are already cached locally or can be trained on CPU in under about 10 minutes per seed. If not, stop and report the timing. Do not move to Kaggle.
- For each case, record: seed, model, cell, draw, R_struct, type distance, cond(J), solver success, max |recovered − (−log d)|, and runtime.

### P0 pass/fail criteria (print PASS or FAIL for each line in p0_summary.txt)

- **P0a:** `R_struct < 1e-10` on every R case.
- **P0b:** among cases with `cond(J) < 1e4`, at least 95% have max recovery error < 1e-3. Report the cases with `cond(J) ≥ 1e4` separately, as identifiability limits, not solver failures. Their count is part of the result.
- **P0c:** Jacobian checks as in test 5, on 10 source states per model.
- **P0d:** all unit tests pass.

If any criterion fails: stop. Report it plainly with the numbers. Do not change thresholds, tolerances, solver settings or seeds to make it pass.

### Planned unit tests (all CPU, all must pass under python -O)

1. **Exact repair, toy:** on a 4-type, 48-neuron sigmoid network with W_T = D W_S, `structural_residual < 1e-10`, and `structural_gains` equals −log d to 1e-10.
2. **Exact repair, real wiring:** the same check on the hemibrain `W_S` for 10 random D.
3. **N-low preserves type-level distance:** `grid.distance(W_S, W_T)['distance'] < 1e-8` and `R_struct > 0`.
4. **Cells behave as designed (real wiring):** median type distance of R-high > R-low; median `R_struct` of N-low > 10 × the maximum of R-high.
5. **Jacobian:** finite differences match `jax.jacfwd` to relative error < 1e-4 (model A, sigmoid). For model C (capped ReLU), < 1e-3 at points where no unit lies within 10h of a cap or zero switch. Report the fraction of units near a switch.
6. **Local recovery, toy:** recovers −log d to < 1e-3.
7. **Cue grid has no sampling term (toy, non-repairable shift):** 16 vs 64 grid cues give log-gain estimates within 1e-3. Print the actual difference.
8. **Determinism:** the same seed and draw give a bit-identical W_target.
9. **Leakage:** `observability.py` does not import or reference oracle code. Check this by reading its source text in the test.
10. **Bootstrap plumbing:** the statistics helper gives the known answer on a hand-made table and does not crash when one seed is missing (as with C seed 32).

## Assumptions and limits

- This is first-order theory only; the relationship between the structural residual and functional failure is an empirical hypothesis, not a proof of functional recovery. The closed-form projection assumes nonzero source and target row-block norms; exact recovery by the log-gain parameterization also requires positive gains in the allowed range. For synthetic R cells the generator's log-gain is `log d`; the recovery target is `-log d`. These are limits of interpretation, not changes to the criteria.
- Capped ReLU is non-differentiable at cap and zero switches. Collapse and runaway are discontinuities in F. Settled states need not be equilibria (B5).
- The 4× cue-scaling prediction was dropped because the fixed grid cues with a deterministic simulator have no sampling variance. P4 remains a control check, not a claim.
- Missing or undefined closure values are reported separately, never imputed. The observability index is exploratory, not a primary predictor or a gain-selection criterion.

AI-use disclosure: ChatGPT prepared this design document from MD Ali Ashraf Yad's supplied specification; the criteria and thresholds are fixed as supplied.
