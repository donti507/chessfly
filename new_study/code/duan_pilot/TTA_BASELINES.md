# TTA baselines v1 — exploratory

Fixed design before execution. Base PR #14, 426eefb. Use **only** PR #13
H3/H4 source.npz files. No retraining or target-based tuning. BL1 covers A
and B, BL2 C and Ceq. Use seeds 10–19 and fafb, mcns, banc, fafb_buhmann,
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
   time/cue sample, then sum squared mean errors and squared Frobenius
   error of the 6 × 6 population covariance, both with unit weight.
8. TTT-drift uses six gains without source statistics. Minimize mean
   absolute wrapped EPG population-vector angle change (radians per step,
   200 dark transitions starting at settle) plus mean settled L2 residual
   ||−r + phi(GWr+b)||. Zero phase for zero resultant. Unit weights.
9. Entropy (Tent analog) uses six gains. Average natural-log softmax
   entropy over hold samples of the rectified mean EPG profile in 16
   native angular bins, circular linear interpolation for empty bins as
   in v3. Temperature 1.
10. RandomSearch evaluates 200 independent six-dimensional log-gains
    uniform on [−1.5, 1.5], retaining the earliest lowest finite method 3
    loss. Record invalid candidates.
11. Oracle-5 uses five supervised PR #13 oracle fits, 200 updates each.
    Start once at zero and four times uniform on [−1.5, 1.5]. Rank final
    gains only by the existing supervised task loss on the 16 adaptation
    cues (native 180-step training hold). Record failed restarts.
    For 10 and 11 use NumPy PCG64 seeded by [11019, seed, zero-based
    model index A/B/C/Ceq, target index in order above, method number].

## Analysis

At each of the 32 settled evaluation states before adaptation and after
method 4 compute J = −I + D G W with D evaluated at GWr+b. Use sigmoid
derivative or capped ReLU derivative (zero at the boundaries). Save the
five largest-real-part eigenvalues and the one of smallest modulus, real
and imaginary parts separately. Never use these for selection.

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

Use [the two CPU cells](tta_baselines.ipynb) with the branch including
new_study/networks/hd_networks_all.zip. Attach unzipped PR #13 outputs
htta_v11_H3 for BL1 and htta_v11_H4 for BL2. Preserve each
model/seed/source.npz path. The launcher checks /kaggle/working first,
then /kaggle/input. For renamed roots use confirmation=[Path(...)].
A summary CSV alone cannot substitute for fitted parameters.

Four CPU workers when available. Budget per part is 5 h 25 min including
collection, with no measured completion guarantee. To resume, keep
baselines_v1 and rerun the same cell with the same inputs. A finished
status skips that method, including previously reported failures. A fit
without a final status resumes at evaluation. An interrupted optimization
can restart the current method. No failed method is silently replaced.

Each successful model/seed/target/method directory has fit.npz,
results.csv and status.csv. Failures are retained as statuses. Each BL1 or
BL2 directory has per_seed.csv (1,540 fits), summary.csv, failures.csv
(including recovered warnings and evaluation divergence), eig.csv and
stats.csv. Nonfinite counts fits affected by a nonfinite event. The
nonfinite candidate count and indices are retained for random and oracle
searches. A failed spectrum is recorded separately in eig.csv.

The root tables cover the parts present at collection. For separate
sessions, copy the saved BL1 directory under baselines_v1 before running
BL2, or put both directories there and rerun collection from new_study/code
with all BL2 checkpoints available:

```bash
python -B -O -m duan_pilot.tta_runner --part BL2 --phase collect --out /kaggle/working/baselines_v1
```

Small unit tests use synthetic arrays and mocks only:
`python -B -O -m unittest duan_pilot.test_tta_baselines`.
