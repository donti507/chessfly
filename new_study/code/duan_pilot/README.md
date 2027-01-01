# Duan-style compass pilot

[HTTA v1, settings fixed before results](HTTA.md) · [H1 and H2 Kaggle cells](htta.ipynb)

[Exploratory fixed grids and selection rules](EXPLORATORY.md) · [Three Kaggle cells](exploratory.ipynb)

This is a rebuilt hold model. The uploaded scripts in `original/` and
historical `PILOT_NOTES.md` document the old pilot only.

## Why test on CPU

Attach this checkout to Kaggle with the network ZIP intact. Paste the entire
[`kaggle_why.py`](kaggle_why.py) file into one Python cell. It requires CPU JAX,
NumPy, pandas, SciPy and Matplotlib. The cell creates a fresh directory
under `/kaggle/working` and runs two separate CPU jobs for each model.

- `main/<model>/` uses settle 50 for all four flies and both paired drops.
  The combined `comparison.csv` contains model × swap target summaries.
- `exploratory/<model>/` trains independently with the same seeds and scans
  only own hemibrain. The combined `settle_scan.csv` contains the sensitivity
  results. This second pass adds training time and cannot select a new main offset.

| Model | Activation | Learned gain factor on post i, pre j |
|---|---|---|
| A | Sigmoid | 1 + Z[type i, type j] |
| B | Sigmoid | exp(g[j]) |
| C | ReLU capped at 10 | 1 + Z[type i, type j] |
| D | ReLU capped at 10 | exp(g[j]) |

For one version from `new_study/code`, use
`python -O -m duan_pilot.runner --model B --settle 50 --seeds 10 --out why_B`.
An explicit model defaults to 50 uncued settling steps. The state at step
50 supplies the starting norm and heading for steps 51–250. Omitting both
model and settling options retains the legacy A run with 20 settling steps.
Use `--settle 0` for the original cue-off baseline.

All four versions use seeds 0–9, 32 evaluation headings, 1,500 Adam updates,
20 cue steps, 180 training hold steps, the same six biases and time constants,
global weight, gain initialization scale, sum-of-squares penalty coefficient,
cue sampling and perturbation streams. A and C have 36 gain parameters.
B and D replace those with one presynaptic log-gain per hemibrain cell.
For each cell j in FAFB, male CNS (mcns) or BANC, gather the fitted log-gain of its matched hemibrain
cell from `alignment.json` under the target name in `target_to_source`. The match comes from
the same wiring-only transplant alignment as the cue transform. No refit.

The fixed ReLU cap applies to the activation in both fitting and evaluation.
Non-finite training loss, gradients or final coefficients mark that seed
`training_failed` before swap evaluation. There is no retry or retuning.
A finite fit with every own control excluded is marked `no_eligible_controls`.
This status does not establish whether the optimizer converged.

### Reading comparison.csv

Each model × swap target has one row per seed and one pooled row
(`seed=all`) weighted by start counts. Hemibrain is the common source and
own control. The three target rows share its own, drop and shuffle values.
Count those controls only once. The raw `results.csv` stores each once.
Read `alignment_status` and `alignment_reason` separately from training
status. A skipped target has a blank swap rate, never a zero by default.
Numerically failed seeds have missing rates, a reason and no scored starts.
The pooled status flags partial or entirely unusable fits. Each percentage
is on a 0–100 scale.

- Own intact counts X1 intact **endpoints** over all scored own starts.
  Own exclusion also captures transient loss, so the two percentages need
  not add to 100.
- Swap, both drop10 conditions and shuffle intact percentages use only the paired starts
  eligible under that fit's own control. A zero denominator gives a blank.
  Check the eligible counts when comparing models because the subsets may differ.
- The cell attempts all four versions even if a shuffle check fails. It records
  runner exit codes and flags command failures after saving available reports.
  Inspect status and reason separately for individual training failures.

Run the unit tests from `new_study/code` with
`python -O -m unittest duan_pilot.test_scoring duan_pilot.test_models`.
They use static arrays and mocked calls, with no training or network simulation.

## Optional single-seed Kaggle smoke test

Attach a checkout of this PR as a Kaggle input, retaining the network ZIP.
Select CPU. The cell uses the notebook Python environment with JAX, NumPy,
SciPy, pandas and Matplotlib installed. The cell runs seed 0 as a smoke test.
Set `seeds = 10` for the full run. Omitting `--seeds` also defaults to 10.

```python
from pathlib import Path
import subprocess, sys
[runner] = Path("/kaggle/input").glob("**/new_study/code/duan_pilot/runner.py")
seeds = 1
settle = 20
out = Path(f"/kaggle/working/duan_pilot_{seeds}_settle{settle}")
subprocess.run([sys.executable, "-O", "-m", "duan_pilot.runner",
                "--seeds", str(seeds), "--settle", str(settle), "--out", str(out)],
               cwd=runner.parents[1], check=True)
```

From `new_study/code`, run only the synthetic scoring tests with
`python -O -m unittest duan_pilot.test_scoring`. They require no JAX or network data.

## Exploratory own-hemibrain settling scan

From `new_study/code`, run the following command for the default ten seeds.

```bash
python -O -m duan_pilot.runner --model D --settle-scan --out exploratory_D
```

Choose A, B, C or D. The Kaggle cell runs all four. The two timing flags
are mutually exclusive. Every scan row is labeled `exploratory` with its
model, seed, offset, counts and exclusion rate. Failed seeds have no rate.

The scan trains once per seed and records one 350-step uncued hemibrain
trace for the same 32 headings. It uses steps 20, 50, 100 and 150 as separate
baselines, each followed by exactly 200 scored steps. The existing exclusion
rule includes any control loss during that window or a non-intact endpoint.
The scan skips all other flies, alignment, synapse thinning and shuffle.

The terminal shows pooled percentages first, then each seed's percentages.
`settle_scan.csv` records the same rows with counts and a fractional
`exclusion_rate`. Each pooled row counts each seed/start once for its offset.
The scan leaves the regular run's default settling time unchanged.

## Design

- Fit consecutive seeds starting at 0. Use 32 equally spaced cues per seed, paired across
  all conditions. Transfer the six-type parameters without refitting.
  The supplied drop script masked whole edges. Here each synapse is removed
  independently with probability 0.1, retaining the training normalization.
  `hemibrain_drop10pct_rescaled` reuses that exact draw and divides the
  remaining connectivity by 0.9. This preserves expected input for a fixed
  activity vector, without forcing individual draws to match. Compare
  `drop10_intact_pct` with `drop10_rescaled_intact_pct` in adjacent columns.
  The within-type shuffle permutes outgoing columns of the post-by-pre matrix,
  keeping input and readout identities fixed. Drop and shuffle use separate
  deterministic random streams. No shuffle is rerolled.
- Read all four networks from the repository ZIP. Use the repository copy of
  `networks/transplant_maps.py` in the parent code directory. Its wiring-only
  `align` matches each target neuron to a hemibrain neuron within the six pilot
  groups. Matches can repeat. Each target has its own check. Missing types
  or failed alignments skip only that target, without substitutions.
  `alignment.json` reports source and target type counts,
  matched EPG counts, fitted rotation and reflection, mean residual and
  circular agreement (length of the mean unit vector of paired residuals).
  Agreement is descriptive because angles contribute to the matching.
- Express each cue in the target frame. Bin each network's EPGs using its
  own inferred angles. Reflect the target profile when needed, then use X1's
  peak-aligned shape comparison against the same seed/start's control endpoint.
  Perturbations on hemibrain retain the unperturbed anatomical coordinates.
- In `results.csv` each seed, condition and cue has a row, even if excluded.
  `settle_steps` records the offset. `cue_off_norm` retains the last cued
  norm. The denominator is `start_norm`, the rectified EPG norm at time zero.
  `min_epg_norm_ratio` and `max_epg_norm_ratio` cover only the next 200 steps,
  excluding time zero and settling. Both are blank if no ratio is finite.
  Non-finite ratios still trigger loss. `control_lost200` records a zero starting norm or any ratio outside
  [0.5, 2] or non-finite during steps 1 through 200. Exclude these controls
  and non-intact control endpoints. Keep the raw X1 endpoint class and
  report non-finite outcomes as runaway. A recovered target retains its
  endpoint class but contributes no drift. A missing control profile makes
  shape uninterpretable, and the pair is excluded.
- `drift_deg` is wrapped endpoint minus time-zero heading in the native frame.
  `paired_drift_deg` is wrapped target drift in the hemibrain frame minus
  control drift. Both require intact trajectories. `summary.csv` reports
  eligible endpoint counts, exclusion counts, drift sample size and median
  absolute drifts by condition. Count exclusions once using own hemibrain.
  The runner saves outputs before flagging zero eligible shuffle failures.
  Inspect the actual shuffle failure fraction. No required fraction was specified.

See the [HTTA v1.1 confirmation protocol](CONFIRMATION.md) for H3 and H4.

[PRINCIPLE v1](PRINCIPLE.md) covers coarse-graining and leave-one-fly-out training.

[Exploratory TTA baselines](TTA_BASELINES.md) use PR #13 fitted sources only.

## EXPLORATORY functionally weighted distance

[Design and fixed decision](FW_DISTANCE.md). From `new_study/code` with CPU JAX,
NumPy, SciPy, pandas and Matplotlib installed, run

```bash
python -m unittest duan_pilot.test_fw_distance
python -O -m unittest duan_pilot.test_fw_distance
python -m duan_pilot.fw_distance "/path/SC A.zip" "/path/SC C.zip"
```

Each PR #28 Kaggle archive must contain `screens_jan/per_case.csv` and
`screens_jan/{model}/{seed}/source.npz` for development seeds 0–9.
The runner differentiates `pilot.loss` on the 32 standard source cues.
It uses the reverse `scoring.alignment(target, hemibrain)` gather on both
axes to express each signed target matrix in source order. The forward
map can repeat indices and has no unique inverse. No gains are adapted.

Outputs in `new_study/results/fw_distance` are `cases.csv` (the `none` and
`HTTA-search` columns are v3 intact percentages) and `summary.txt`.
Undefined correlations propagate as NaN and their counts are reported.
OpenAI Codex wrote the design, implementation, tests and these instructions
from the requester's protocol.

## S4 dynamics screen (EXPLORATORY)

See [the frozen design](S4_DYNAMICS.md). Run from `new_study/code` with
the same CPU JAX, NumPy, pandas, SciPy and scikit-learn environment as S1.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest duan_pilot.test_s4_dynamics duan_pilot.test_s1_v2
python -O -m unittest duan_pilot.test_s4_dynamics duan_pilot.test_s1_v2
python -m duan_pilot.s4_smoke --out "$(mktemp -d)"
```

The smoke trains A seed 0, uses wiring-only calibration and exercises five
candidates for one synthetic shift per S1 v1 family. Two of those shifts
exercise all six methods. Target names in smoke records identify the
candidate RNG stream only. No real-target performance is computed.

The five consecutive state blocks in each delay vector give 105 coordinates
and 16 × 195 within-cue transitions. For reproducible linear algebra the
bin containing the first EPG is listed first, a cyclic permutation after
binning. Scores use the principal complex log. Undefined scores are
nonfinite rejections. PR #28's evaluation-only `leaky_change` is the mean
absolute graded drift in degrees across valid v3 cues. Undefined pairs
are counted and excluded from Spearman correlations.

After review, the CPU Kaggle entry point is
`duan_pilot.kaggle_grids.launch_s4("S4", code, base)`, where `code` points
to `new_study/code`. It freezes inputs, runs synthetic cases, writes
`base/s4_dynamics/gate.json` before real evaluation, and collects
`methods.csv` and `summary.json`. A LEAKY result allows control reporting
only. Undefined or incomplete gates block real evaluation. Retain the
output directory across sessions and resume with the identical inputs.
Each interrupted cell has at most two retries. Completed numerical
outcomes, including rejected candidates and fallbacks, stay on disk.

The grid audit checks all 840 method records. The same source eligibility
mask applies to every comparator. The summary separately reports
source-ineligible cases, missing records, and numbers of valid and total
within-case correlations. Bootstrap resampling keeps the same seed draws
for both models, averaging eligible seed means separately within model
before giving A and C equal weight.

OpenAI Codex wrote the S4 modules, tests, launcher, shared helper update,
smoke notes and these instructions using the requester's design and
PR #28 at db040a87499800fc9e53080ab06d3d7899d8355e.
