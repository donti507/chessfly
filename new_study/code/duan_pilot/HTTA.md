# HTTA v1, settings fixed before results

Exploratory protocol based on PR #11, revision `1585be2`. Open
[htta.ipynb](htta.ipynb) on Kaggle, attach this checkout including the
network ZIP, and select CPU. Use the same CPU JAX, NumPy, pandas, SciPy
and Matplotlib environment as the pilot. Running either cell trains models.

| Independent cell | Baseline models | Output under /kaggle/working |
|---|---|---|
| H1 | A sigmoid and C capped ReLU, type-pair gains | htta_v1_H1 |
| H2 | B sigmoid and D capped ReLU, presynaptic gains | htta_v1_H2 |

The launcher schedules four workers when four CPUs are available. Each
cell has a 5 h 50 min wall-clock budget. Completion speed is unmeasured.
On timeout, rerun with the same writable output tree to resume. After a
session restart, restore the saved tree first. Keep the same code and data.
An existing protocol with incompatible settings is rejected.

## Design

1. Use the original four base fits (1,500 normal hemibrain training steps,
   cap 10 for C/D), seeds 0–9. No selection from the saturation or effort grids.
   Targets are fafb, mcns, banc, fafb_buhmann, fafb_unfiltered, banc_v626,
   mcns_v09 and mcns_neuprint. Reuse PR #11's wiring-only alignment and
   no-refit transfer. Skip and report alignment failures.
2. The 32 evaluation cues are −π + k·2π/32. The 16 adaptation cues are
   −π + (2j + 0.5)·2π/32 for j = 0,…,15, offset by 5.625 degrees.
   Use the same physical headings in each aligned frame. Cues stimulate
   the network. The homeostatic objectives receive no task labels.
3. For each trained seed, pool the activity of each type across its cells,
   the 16 adaptation cues and the 200 hold samples following 20 cue steps
   and 50 uncued settling steps. Save the mean and population standard
   deviation. No adaptation heading is excluded using a task score.
4. Start each target method independently from the same transferred W.
   Only additional log-gains are trainable. For six gains multiply each
   postsynaptic row by exp(g[post type]). For 36 gains use
   exp(g[post type, pre type]). Hold bias, time constants, cue, readout,
   original gains and global scale fixed. All fitted variants start at zero
   log-gain and take 200 full-batch Adam updates at constant 0.03 using all
   16 cues. No early stopping, retries, tuning or winner selection.
5. The three unsupervised fits are HTTA-6-mean, HTTA-6-meanstd and
   HTTA-36-mean. Sum squared relative deviations over the six type means.
   For meanstd add half the corresponding sum for standard deviations.
   Use the source value as denominator. Exclude mean and standard deviation terms independently when their
   reference is below 1e-6. Exactly 1e-6 stays eligible. A fit with no
   remaining terms is undefined. Per-type flags and counts appear in
   `setpoints.csv`, per-fit counts in `per_seed.csv` and counts keyed by
   seed in `summary.csv`. Unused terms have blank counts.
6. Compare against unchanged no_refit, CTIN-static (PR #11 absolute input
   per postsynaptic neuron per type pair), and a supervised six-gain oracle.
   The oracle alone uses the task loss on the same 16 adaptation cues and
   the normal training horizon of 180 post-cue steps. The existing original
   gain penalty is constant because those parameters are frozen. The
   oracle is a reference, not a guarantee of higher intact percentage.

## Scoring and reporting

Use the unchanged X1 classifier and paired control eligibility on 32
evaluation starts, settle 50 then score 200. Only intact surviving pairs
contribute drift. Each cell writes the following files.

- `protocol.json` records the fixed grids before fitting. Worker alignment
  files report counts, matches, rotation, reflection and agreement.
- `setpoints.csv` contains per-model, seed and type moments. `results.csv`
  contains target outcomes per method and start, including excluded starts.
- `per_seed.csv` gives class counts and percentages, exclusions, drift
  sample counts and median absolute native and paired drift in degrees.
  `summary.csv` pools eligible class counts and reports the median of seed
  median absolute drifts and mean defined gap by model, target and method.
- For each HTTA method, compute (intact % − no-refit %) divided by
  (oracle % − no-refit %) within each model, target and seed. A denominator
  below five percentage points, including a negative value, gives NaN.
  Exactly five qualifies. No clipping. `gap_below_5pp` counts those
  omissions per method. `gap_missing` separately counts missing rates.
  The three methods share the same bounds, so avoid summing denominator
  counts across methods.
- Training failures, invalid references, non-finite updates and unavailable
  targets receive explicit statuses. Evaluation divergence remains in the
  classifier and is counted separately under `eval_diverged`. No failed
  method receives an invented score.

Each model/seed folder holds source parameters, set points and settled own
states. Target/method folders hold `fit.npz` (effective weights, transferred
parameters, log-gains and map), `settled.npz` (evaluation states), status
and results. Read with `allow_pickle=False`. Checkpoints save source Adam
progress every 250 steps and adaptation Adam progress every 50. Completed
method and seed outputs are reused.

## Static tests

From `new_study/code`, run `python -O -m unittest duan_pilot.test_htta`.
The guard traces abstract JAX shapes with the decoder and task loss set to
raise. Other tests use hand-built arrays and mocked fits, without training
or executing numerical network trajectories.
