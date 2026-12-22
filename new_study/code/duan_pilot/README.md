# Duan-style compass pilot

This is a rebuild of a sigmoid hold model. The uploaded scripts in
`original/` and historical `PILOT_NOTES.md` document the old pilot only.
The active code retains the supplied training objective, 20 cue steps, 180
training hold steps and 1,500 Adam updates per hemibrain fit. The evaluation
allows 20 uncued settling steps by default. The state after step 20 is
time zero for both norm and heading. ChessFly X1 then scores uncued steps
21 through 220. Use `--settle 0` to reproduce the original cue-off baseline
and score steps 1 through 200. Training and classification are unchanged.

## Kaggle CPU cell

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

## Own-hemibrain settling scan

From `new_study/code`, run the following command for the default ten seeds.

```bash
python -O -m duan_pilot.runner --settle-scan --out settle_scan
```

For Kaggle, replace `"--settle", str(settle)` in the cell with `"--settle-scan"`,
set `seeds = 10` and choose a separate output directory. The two timing flags
are mutually exclusive.

The scan trains once per seed and records one 350-step uncued hemibrain
trace for the same 32 headings. It uses steps 20, 50, 100 and 150 as separate
baselines, each followed by exactly 200 scored steps. The existing exclusion
rule includes any control loss during that window or a non-intact endpoint.
The scan skips FAFB, alignment, synapse thinning and shuffle.

The terminal shows pooled percentages first, then each seed's percentages.
`settle_scan.csv` records the same rows with counts and a fractional
`exclusion_rate`. Each pooled row counts each seed/start once for its offset.
The scan leaves the regular run's default settling time unchanged.

## Design

- Fit consecutive seeds starting at 0. Use 32 equally spaced cues per seed, paired across
  all four conditions. Transfer the six-type parameters without refitting.
  The supplied drop script masked whole edges. Here each synapse is removed
  independently with probability 0.1, retaining the training normalization.
  The within-type shuffle permutes outgoing columns of the post-by-pre matrix,
  keeping input and readout identities fixed. Drop and shuffle use separate
  deterministic random streams. No shuffle is rerolled.
- Read the two networks from the repository ZIP. Use the repository copy of
  `networks/transplant_maps.py` in the parent code directory. Its wiring-only
  `align` matches each FAFB neuron to a hemibrain neuron within the six pilot
  groups. Matches can repeat. `alignment.json` reports both type counts,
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
