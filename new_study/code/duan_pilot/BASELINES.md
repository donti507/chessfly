# Exploratory input scale and swap baselines

Use [kaggle_baselines.py](kaggle_baselines.py) in a single CPU cell with this
checkout and a saved run. It only reads wiring, outcomes and optional snapshots.
For a local analysis from `new_study/code`, use the same dependencies as the
pilot. The first command needs no result files.

```bash
python -O -m duan_pilot.baselines --out exploratory
python -O -m duan_pilot.baselines --out exploratory --results /path/to/main/*/results.csv
```

Pass a single settle-50 experiment. Duplicate model/target/seed/start keys
are rejected. Existing runs support the input ratio and signed wiring
distance without new simulations. The previous runner did not save model
parameters or full neuronal bump states. A scalar norm and heading cannot
recover them. Missing fitted metrics remain blank with `missing_snapshot`.
Use only snapshots belonging to the original fit and its network archive.

## Wiring only

[The checked-in input_scale.csv](../../results/duan_exploratory/input_scale.csv)
uses the pilot's six-type filter and normalization for each fly. For every
ordered pre → post type pair, sum normalized unsigned counts from the pre
type separately for each receiving neuron. Include receivers with zero input.
Report the mean and median over receivers and divide each by the corresponding
hemibrain statistic. Zero denominators give blanks. The ALL rows pool all
postsynaptic neurons after summing all incoming types. This weights cells
equally, not the six groups equally.

BANC's mean total input is about 0.52 times hemibrain's. This does not support
a simple explanation based on stronger average normalized wiring. The measure
does not include learned gains, cell activity or transmitter signs.

## Predictors before examining swap outcomes

The analysis forms one row per model, target and fitted seed in
`baselines.csv`. No predictor uses target dynamics, eligibility, or intact labels.

- `total_input_ratio` is the ALL mean ratio above.
- `signed_wiring_distance` uses the pilot's normalized counts multiplied by
  presynaptic signs, without learned factors. This additional wiring-only
  predictor and the input ratio are constant across seeds for each target.
- `weight_distance` uses fitted W, including global scale, signs, and type
  factors or transferred presynaptic gains. Both distances aggregate to
  six by six matrices of mean summed input per receiving cell by type pair.
  Compute the Frobenius norm of the target minus hemibrain matrix divided by
  the hemibrain norm. A zero denominator gives a blank.
- `delta_radius` is the signed target minus hemibrain spectral radius change
  averaged over all saved own headings before outcome filtering. This metric
  requires a state in addition to the weights. At each settled hemibrain bump
  x, use the saved target-to-source gather to express x on the target cells.
  For both networks differentiate the uncued discrete update with
  `J = diag(1-a) + diag(a * f'(W x + b)) W`, where `a = DT / exp(ltau)`.
  Use the maximum absolute eigenvalue. The capped ReLU derivative is zero
  at zero and one half at the upper cap, matching JAX. No trajectory is
  advanced. This is a local linearization at a transferred bump, which
  need not be a target fixed point.

For future settle-50 comparisons the runner's optional `--save-baselines`
writes `baseline_MODEL_SEED.npz` beside each results file. The main pass in
`kaggle_why.py` enables it. That separate cell **trains and simulates**.
The export records fit parameters, maps and the full own state at step 50
during the existing control evaluation, before swaps. It adds no rollout.
The analysis cell never invokes training or simulation.

## Descriptive performance

`prediction.csv` gives per-model results across targets and within each
target. Spearman rho uses the raw predictor and eligible per-seed X1
endpoint intact percentage. AUC uses each eligible start's intact label,
repeating its seed-target score. Higher similarity (negative distance),
higher input ratio and higher signed radius change are the fixed positive
directions. AUC uses average ranks for ties. There is no post hoc flipping.
One-class AUC and constant-variable correlations are blank. A constant
score with both classes has AUC 0.5. Check the sample and unique-value counts.

The same three target wirings recur across seeds. Starts share fits and
controls. These are exploratory associations with no independent-start
inference, causal interpretation or held-out accuracy claim.
