# TTA baselines v1 — exploratory

Exploratory review revision of PR #15, 734ab6e. Fixed before execution. Use **only** PR #13
H3/H4 source.npz files. No retraining or target-based tuning. BL1 covers A
and B, BL2 C and Ceq. BL_A, BL_B, BL_C and BL_Ceq each cover just
the named model with identical settings and shared checkpoints. Use seeds 10–19 and fafb, mcns, banc, fafb_buhmann,
fafb_unfiltered, banc_v626 and mcns_neuprint. Use the existing same-type
transplant for B. Ceq retains its fitted C parameters. Work on CPU.

## Common budget and safeguards

Use PR #13's 16 offset adaptation cues and alignment (rotation and mirror).
The 32 evaluation cues are disjoint. Use v3 scoring after 50 uncued settle
steps and 200 scored steps. Eligibility uses the unmodified own hemibrain
control including control_lost200. Compute adaptation statistics on the
200 post-settle samples over 16 cues. Bias, time constants and base weights
are frozen. All gains multiply postsynaptic recurrent input only.
Adam uses rate .03, betas .9/.999, epsilon 1e-8, 200 updates, zero initial
log-gains unless specified below. No learning rate schedule.

For methods 4–9 optimize u with log gain 3 tanh(u), global L2 gradient
clipping to 1 before Adam. Stop on non-finite activity, objective, gradient
or optimizer state, or any heading's rectified EPG L2 norm above 10 times
its own settled norm during the 200-step hold. Return the lowest finite,
safe adaptation loss among initial, intermediate and final candidates,
keeping earliest ties. Log every stop and fail explicitly if none qualify.
Before fitting methods 4–9 and RandomSearch, compute m0 once per
model, seed and target on the unadapted transferred network. Rectify EPG
activity at the end of 50 uncued settle steps, take its L2 norm separately
for each of the 16 adaptation cues, then average the norms. Apply the
same measurement to every candidate including the final Adam candidate.
For methods 4–9 only, if the mean is strictly below 0.5 × m0, stop and log
"EPG collapse below 0.5x unadapted at i" with zero-based candidate i,
and keep the best earlier safe candidate. Equality passes. No earlier
safe candidate means an explicit failed fit. Track m0 and count each
collapse rejection, including failed fits. No labels enter this guard.
No evaluation scores enter optimization, restarts or candidate selection.

## Methods

1. no_refit uses the unmodified transfer.
2. CTIN-static (BN-adapt analog) uses existing absolute input typenorm.
3. HTTA-6-meanstd uses unchanged PR #13 optimization, including its
   per-term 1e-6 mask and relative squared errors summed across types
   with std weight .5. No clipping, bounding or best-iterate selection.
4. HTTA-6-meanstd-stable applies the safeguards to that same objective.
5. ActMAD-bin-type uses the same relative moment loss over common occupied
   type × angle bins. Use the existing 16 equal bins from zero, EPG anchors
   and anchored angles for other neurons, target angles mapped into the
   source frame, one ER bin. Population moments pool cells, time and cues.
   Use six log-gains. Missing bins contribute nothing.
6. ActMAD-bin-neuron is the identical objective with one gain per target
   neuron (overfitting ablation).
7. CORAL-type uses six gains. Average cells within each type for each
   time/cue sample, then compare the mean and 6 × 6 population covariance
   using ||μ − μs||² / ||μs||² + ||Σ − Σs||²_F / ||Σs||²_F.
   Mask each term independently when its squared source norm is strictly
   below 1e-12. A masked term contributes zero. Record the number of
   masked terms once per fit (0, 1 or 2).
8. TTT-drift uses six gains without source statistics. Minimize mean
   absolute wrapped EPG population-vector angle change (radians per step,
   200 dark transitions starting at settle) plus mean settled L2 residual
   ||−r + phi(GWr+b)||. Zero phase for zero resultant. Unit weights.
9. Entropy (Tent analog) uses six gains. Average natural-log softmax
   entropy over hold samples of the rectified mean EPG profile in 16
   native angular bins, circular linear interpolation for empty bins as
   in v3. Temperature 1.
10. RandomSearch evaluates all 200 independent six-dimensional log-gains
    uniform on [−1.5, 1.5]. Skip candidates with mean settled EPG norm
    below 0.5 × m0 and continue through the last draw. Equality passes.
    Among candidates with finite norm and finite method 3 loss that pass
    this guard, retain the lowest loss, breaking ties by earliest index.
    Raise Collapse only if none qualify. Record the full integer count in
    collapse_rejections and list every zero-based collapsed index in the
    warning, including on failed fits. Report nonfinite candidates separately.
11. Oracle-5 uses five supervised PR #13 oracle fits, 200 updates each.
    Start once at zero and four times uniform on [−1.5, 1.5]. Rank final
    gains only by the existing supervised task loss on the 16 adaptation
    cues (native 180-step training hold). Record failed restarts.
    For 10 and 11 use NumPy PCG64 seeded by [11019, seed, zero-based
    model index A/B/C/Ceq, target index in order above, method number].

## Analysis

At each of the 32 settled evaluation states before adaptation and after
method 4 let W denote the effective recurrent matrix including any fitted
gains. With τ = exp(ltau)[tid] and D evaluated at Wr+b, compute the
continuous-time Jacobian J = diag(1/τ)(−I + D W). Use the sigmoid or
capped ReLU derivative (zero at the ReLU boundaries). Each inactive row
contributes −1/τ_i. Save the five largest-real-part eigenvalues and the
one of smallest modulus, real and imaginary parts separately. In eig.csv
also save discrete_spectral_radius = max over the **entire** spectrum of
|1 + DT λ(J)|. This is the spectral radius of the actual Euler map
I + diag(DT/τ)(−I + D W), using pilot.DT. Never use these for selection.

Report arithmetic mean intact percentage across available target-seed
fits per model and method. Retain exclusions, failure reasons, non-finite
events and elapsed seconds (fit and evaluation, including first JIT,
excluding shared setup and eigenspectra). Within each model/seed/target
use the largest available intact percentage including Oracle-5 as ceiling.
Gap = (method − no_refit)/(ceiling − no_refit). Denominators below 5
percentage points or missing inputs are undefined. This is descriptive.

For each comparator subtract its intact percentage from method 4's on
matched model/seed/target rows. Average matched differences within seed,
then equally weight available seeds. Report per model and across models.
Use the same 1,000 whole-seed resamples with replacement for all contrasts
(PCG64, RANDOM_STATE 11019), 95% linear percentile intervals on defined
draws. Retain missingness and undefined draw counts.

## Running on Kaggle

Use [paired cells](tta_baselines.ipynb) or [single-model cells](tta_single.ipynb) with the branch including
new_study/networks/hd_networks_all.zip. Attach unzipped PR #13 outputs
htta_v11_H3 for BL1/BL_A/BL_B and htta_v11_H4 for BL2/BL_C/BL_Ceq. Preserve each
model/seed/source.npz path. The launcher checks /kaggle/working first,
then /kaggle/input. For renamed roots use confirmation=[Path(...)].
A summary CSV alone cannot substitute for fitted parameters.

Four CPU workers when available. Budget per part is 5 h 25 min including
collection, with no measured completion guarantee. Use a fresh
baselines_v1 directory for this revision because old fits lack the new
guards. The revised output label distinguishes incompatible checkpoints. To resume, keep
baselines_v1 and rerun the same cell with the same inputs. A finished
status skips that method, including previously reported failures. A fit
without a final status resumes at evaluation. An interrupted optimization
can restart the current method. No failed method is silently replaced.

Each successful model/seed/target/method directory has fit.npz,
results.csv and status.csv. Failures are retained as statuses. Each part
directory has per_seed.csv (770 fits per model), summary.csv, failures.csv
(including recovered warnings and evaluation divergence), eig.csv and
stats.csv. Nonfinite counts fits affected by a nonfinite event. The
nonfinite candidate count and indices are retained for random and oracle
searches. per_seed.csv records m0, collapse_rejections and
coral_masked_terms. summary.csv sums both counts by model and method.
A failed spectrum is recorded separately in eig.csv.

The root tables combine all available completed part directories. When
both layouts are present, single-model rows take precedence for overlapping
model/seed/target/method keys. Recompute the paired bootstrap on the
combined rows. For separate sessions copy completed part directories
(including per_seed.csv and eig.csv) under baselines_v1. To combine just
those exports without any raw checkpoints, run from new_study/code

```bash
python -B -O -m duan_pilot.tta_runner --phase combine --out /kaggle/working/baselines_v1
```

Small unit tests use synthetic arrays and mocks only:
`python -B -O -m unittest duan_pilot.test_tta_baselines`.
