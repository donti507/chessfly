# Reconciliation of v2 Spearman ρ = +0.83 and −0.86

## Reproduced v2 analysis

Both coefficients come from **Stage 4c per-network 40-step errors after the own-wiring convergence screen**. Select the clean own-wiring rows (`own == True`, `condition == "clean"`) and retain networks with clean own-wiring `test40 <= 80` degrees. Apply the same `(source, seed, level)` eligibility keys to the `scale0.95` rows. The design has four flies, per-neuron gains, seeds 0–2, and levels 0, 0.25, 0.5 and 1.0. The screen leaves 46 networks at each endpoint (10, 12, 12 and 12 by level). [Stage 4c design](../code/stage4c_noise_sweep.py#L45-L50) · [Gain type and network keys](../code/stage4c_noise_sweep.py#L69-L71) · [v2, §2.4 and Table S12](https://arxiv.org/abs/2610.29205v2)

| Endpoint | n | Spearman ρ | ρ to 2 decimals | Nominal two-sided p |
| --- | ---: | ---: | ---: | ---: |
| Clean own wiring, `test40` | 46 | +0.830319273462 | **+0.83** | 9.590674164846e−13 |
| Own wiring at weights ×0.95, `test40` | 46 | −0.864469912702 | **−0.86** | 9.882394429850e−15 |

The two screened networks are **mcns, seed 2, level 0** (88.108300°) and **hemibrain, seed 2, level 0** (88.075775°). The p-values match the stored v2 statistics to floating-point precision. Each historical p-value uses the 46 network rows as observations. The fly-level analysis treats seeds and levels as repeated observations within four animals. [Stage 4c data](../results/stage4c_results.csv) · [Archived v2 statistics, lines 20–21](../results/stats_table.csv#L20-L21)

## Exact source lines and reproduction

[**`code/make_final_figures.py:105`**](../code/make_final_figures.py#L105) is the decisive line. Line 104 builds `o` from clean own-wiring rows and names the 40-step error `own40`. Line 105 screens `o` and joins its eligibility keys to the weight-scale rows.

```python
o = o[o.own40 <= 80]; sc = c[c.condition.str.startswith("scale")].merge(o, on=["source", "seed", "level"])
```

[Lines 116–117](../code/make_final_figures.py#L116-L117) plot level medians for those same endpoints. [Stage 4c lines 199–203](../code/stage4c_noise_sweep.py#L199-L203) generate scale errors only at 40 steps, and [lines 219–224](../code/stage4c_noise_sweep.py#L219-L224) generate and write the clean evaluations. [Stage 4d](../code/stage4d_final.py#L245-L252) generates a separate refit dataset. The three v2 scripts establish the data and figure selection. The following Spearman call reconstructs the calculation recorded in the statistics CSV. Run it from `new_study/`.

```python
import pandas as pd
from scipy.stats import spearmanr

c = pd.read_csv("results/stage4c_results.csv")
keys = ["source", "seed", "level"]
o = c.loc[c["own"] & c["condition"].eq("clean") & c["test40"].le(80)]
sc = c.loc[c["own"] & c["condition"].eq("scale0.95")].merge(
    o[keys], on=keys, validate="one_to_one"
)
for label, d in [("clean", o), ("scale0.95", sc)]:
    result = spearmanr(d["level"], d["test40"])
    print(label, len(d), result.statistic, result.pvalue)
```

## Subset audit

The audit evaluated each of the seven `condition` values and two diagnostic pools (all scale conditions and all conditions), `own` true/false/all, `test40`/`test80`/`test200`, all seven nonempty seed subsets, and all 11 noise-level subsets with at least two levels. It computed Spearman correlations on raw rows, fitted-network medians (collapse repeat evaluations for a network), fly × level medians (collapse seeds), and pooled level medians (collapse networks). Screens were none, clean-own `test40 <= 80`, clean-own `test40 < 30`, and clean-own `val_err <= 80`. The gain filter `gains == "neuron"` selects the entire Stage 4c file, so a cell-type gain comparison has zero rows. The audit used average ranks, omitted missing endpoint values, and kept 34,048 finite correlations, including equivalent specifications.

| Diagnostic subset | Clean own-wiring ρ | ×0.95 ρ |
| --- | ---: | ---: |
| All seeds and levels, per network, `test40`, unscreened | +0.653708 | −0.876991 |
| All seeds and levels, per network, `test40`, screened | **+0.830319** | **−0.864470** |
| All seeds and levels, per network, `test80`, screened | +0.818086 | — |
| All seeds and levels, per network, `test200`, screened | +0.706459 | — |
| All seeds and levels, fly × level median `test40`, with or without screen | +0.921635 | −0.921635 |
| All seeds and levels, pooled level median `test40`, with or without screen | +1.000000 | −1.000000 |
| Seeds 0 and 1, all levels, per network, `test40`, screened | +0.856711 | −0.908174 |
| All seeds, levels 0.25/0.5/1.0, per network, `test40`, screened | +0.648431 | −0.733579 |

The scale rows have no `test80` or `test200` values. At 40 steps before screening, clean transplant-only and all clean rows give −0.177367 and −0.079175, respectively. The other five scale conditions range from −0.564933 to +0.386037 on the full own-wiring design. Fix B used the unscreened own-wiring rows in [lines 91–96](../code/fixB_dependence_aware_stats.py#L91-L96), yielding the first row above at the network level.

Requiring **both endpoints** to round to the v2 pair under the same seed set, level set, analysis unit and screen gave six specifications. They all select the **same 46 networks** and `test40` with all seeds and levels. Raw rows and fitted-network medians coincide for these endpoint slices. The `test40 < 30` and validation-error screens happen to remove exactly the same two networks. The rule actually present in the v2 figure code is `own40 <= 80`.
