# Exploratory fixed grids

Base revision `108ddd4` (PR #8). This experiment is separate from the legacy
runner. Its three CPU cells are in [exploratory.ipynb](exploratory.ipynb).
Attach just this checkout to Kaggle with the network ZIP intact. Use CPU
JAX, NumPy, pandas, SciPy and Matplotlib. Each cell is independent.

## Fixed design

All three cells use hemibrain training, ten seeds (0 through 9), 32 evenly
spaced test cues, 20 cue steps, 50 uncued settling steps and the next
200 steps for scoring. The training hold remains 180 steps. No X1 or
eligibility rules change. Each worker uses the same seed schedule and
paired drop and shuffle streams as PR #8.

| Cell | Settings | Fits | Full evaluation |
|---|---|---:|---|
| A | A/B sigmoid, C/D ReLU cap 10, type-pair gains for A/C and presynaptic gains for B/D | 40 | All four |
| B1 | C-type saturation dial, caps 1, 2, 5, 10 and softplus temperatures 0.1, 0.5, 1 | 70 | All seven |
| B2 | C and D, cap 10, 3 learning rates × 2 biases each | Up to 50 | One selected setting per model if available |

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

B2 first fits the 12 candidates on seeds 0, 1 and 2 only (36 fits).
Only settings with all three fits and 96 own-hemibrain starts qualify.
Within C and D separately, minimize pooled own excluded starts. Resolve
exact ties by the fixed order above. Below 5% is a goal, not a threshold
for extending the search. If none qualify, no winner is substituted.
The launcher saves the 96-start comparisons to `selection.csv` before
any later seeds or swap evaluation. Each candidate's `selection_fits.csv`
records the three individual fits.

Only the selected settings receive seeds 3–9 (up to 14 additional fits).
Reuse the saved parameters for seeds 0–2. Evaluate each selected setting
on all ten seeds and record its full `fits.csv`. The ten-seed summary
includes the three selection seeds. No transfer outcome or subsequent
seed changes selection. B1 independently evaluates all seven dial settings.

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

The interventions use fitted W after gain transfer. Rows are postsynaptic.
Plain is `swap_<target>_no_refit`. Both normalizations compute scale factors
from **absolute weights** and apply them to the original signed target W.
Excitatory and inhibitory magnitudes therefore add without cancellation.
No factor reverses a sign.

- `swap_<target>_inputnorm` uses one factor. For each fly, sum |W| over
  all edges and divide by the number of receiving cells. Divide the
  hemibrain value by the target value.
- `swap_<target>_typenorm` uses a factor for each ordered pair of types.
  For each fly, sum |W| over that block and divide by the number of
  postsynaptic neurons of that type in that fly, including zero-input
  receivers. Divide the hemibrain block mean by the target block mean.

Two zero values use factor 1. A zero source with positive target uses
factor 0. If a positive source would require scaling a zero target,
skip only that condition and record why. No edges are added.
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

Part A has an 8 h 45 min limit. B1 and B2 each have a 6 h 45 min
limit and their own output folders. B1 has 105,000 training updates and
B2 has at most 150,000. These are execution limits, not measured finish
times. Completion depends on hardware. Each cell uses up to four CPU workers.
Part A uses a fresh directory, `duan_exploratory_abs_A`, to avoid reusing
previous results from signed normalization.
A timeout stops the cell explicitly. Rerun with the same output directory
to reuse complete seeds and resume Adam every 250 steps. Preserve or copy
the output tree back into the writable directory after a Kaggle restart.
Do not mix archives, code revisions or settings in the same output tree.

For synthetic tests only, from `new_study/code` run

```bash
python -O -m unittest duan_pilot.test_scoring duan_pilot.test_models duan_pilot.test_grids
```
