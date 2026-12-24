# Exploratory fixed grids

Base revision `108ddd4` (PR #8). This experiment is separate from the legacy
runner. Its two CPU cells are in [exploratory.ipynb](exploratory.ipynb).
Attach just this checkout to Kaggle with the network ZIP intact. Use CPU
JAX, NumPy, pandas, SciPy and Matplotlib. Each cell is independent.

## Fixed design

Both parts use hemibrain training, ten seeds (0 through 9), 32 evenly
spaced test cues, 20 cue steps, 50 uncued settling steps and the next
200 steps for scoring. The training hold remains 180 steps. No X1 or
eligibility rules change. Each worker uses the same seed schedule and
paired drop and shuffle streams as PR #8.

| Cell | Settings | Fits | Full evaluation |
|---|---|---:|---|
| A | A/B sigmoid, C/D ReLU cap 10, type-pair gains for A/C and presynaptic gains for B/D | 40 | All four |
| B | C-type saturation dial, caps 1, 2, 5, 10 and softplus temperatures 0.1, 0.5, 1 | 70 | All seven |
| B | C and D, cap 10, 3 learning rates × 2 biases each | 120 | One selected setting per model if available |

Base and dial use the original 1,500 Adam updates, initial learning rate
0.03, initial bias −2 and fixed silence threshold 0.05. Softplus is
`T log(1 + exp(x/T))`, evaluated with stable JAX softplus. It has no cap.
The cap-10 dial and base C are the same specification, not independent evidence.

For the equal-effort C and D fits, use 3,000 Adam updates each. Cross
initial learning rates 0.01, 0.03, 0.1 with initial biases 0 and +0.5 in
that order. The usual decay applies. For each update the silence threshold
is 5% of that model's own mean EPG activity across the current training
batch and hold steps. Stop gradients through this reference. This online
definition avoids needing the final fitted activity before training.

All candidates are evaluated on own hemibrain before the selection file
is saved. Only settings with ten completed fits and 320 starts qualify.
Within C and D separately, minimize pooled own excluded starts. Resolve
exact ties by the fixed order above. Below 5% is a goal, not a threshold
for extending the search. If none qualify, no winner is substituted.
Failures appear in the fit tables. The launcher writes `selection.csv`
before launching any Part B swaps. The evaluation reads that table and
uses the stored parameters without retraining. The selection rate is
in-sample. No transfer outcome enters selection.

## Wiring and transfer

Use the same eight targets in every full evaluation, with no refit.
FAFB variants are `fafb`, `fafb_buhmann`, `fafb_unfiltered`. Male CNS
variants are `mcns`, `mcns_v09`, `mcns_neuprint`. BANC variants are
`banc` and `banc_v626`. Related versions are not independent animals.
PR #8's type, count, alignment and circular agreement checks run before
swaps. Missing or invalid targets are reported and skipped. The target
map gathers gains in B/D. All conditions share each target's cue frame.

For the outcome-independent dose variables, C is the unsigned adjacency
after the pilot's normalization by mean nonzero count. Define M[i,j] as
the mean over postsynaptic type i cells of their summed C input from type
j. Distance is `||M_target − M_hemi||_F / ||M_hemi||_F`. Input ratio is
`(sum C_target / N_target) / (sum C_hemi / N_hemi)`. These quantities are
fixed across settings and seeds.

The interventions instead operate on **signed fitted W**, after gain
transfer. Rows are postsynaptic. Plain is `swap_<target>_no_refit`.
`swap_<target>_inputnorm` multiplies all W entries by the ratio of
hemibrain to target mean signed row sum. `swap_<target>_typenorm` uses
the ratio of signed block sums separately for every ordered cell-type pair.
Signed totals allow cancellation and can produce negative or large factors.
These conditions test net input, not absolute synaptic strength.
Zero-to-zero uses factor 1. When a nonzero reference would require scaling
a zero target sum, skip only that condition and record why. No imputation.
Bias, time constants and cues are unchanged.

## Outputs and recovery

Each output root contains `protocol.json`, `own_fits.csv`, worker alignment
reports and pooled `dose_response.csv`. The latter has a row per evaluated
setting and target with distance, input ratio and three intact percentages.
Each denominator counts available paired eligible starts. Empty rates are
blank. Inspect the denominator and status when comparisons are partial.
Setting folders add per-seed dose rows, raw `results.csv`, X1 summaries,
and fitting logs. Each seed has its own folder. A completed fit records
`snapshot.npz` with fitted parameters, model/setting, seed, cue angles,
settling offset and all 32 full settled own states in cue order. Load
with `allow_pickle=False`. Numerical failures are recorded without retries.
`skipped.csv` lists impossible normalization conditions.

Each launcher limits elapsed time to 8 hours 45 minutes and uses up to
four CPU workers. These are execution limits, not measured finish times.
Part B has 465,000 training updates. Completion depends on hardware.
A timeout stops the cell explicitly. Rerun with the same output directory
to reuse complete seeds and resume Adam every 250 steps. Preserve or copy
the output tree back into the writable directory after a Kaggle restart.
Do not mix archives, code revisions or settings in the same output tree.

For synthetic tests only, from `new_study/code` run

```bash
python -O -m unittest duan_pilot.test_scoring duan_pilot.test_models duan_pilot.test_grids
```
