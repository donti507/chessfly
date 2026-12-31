# Observability decomposition — Amendment 1

Fixed before the amended CPU P0 results. The original `OBSERVABILITY.md`, its frozen design commit `18e00b91f08d1816d8a6434a40aee2d036dff1b3`, and the original P0c failure remain part of the record.

## Reason for amendment

Original P0c (central finite differences, `h = 1e-4`, relative-error limit `1e-4` for model A) **FAILED** on model A development seed 0, draws 2 and 6 (relative errors `1.55975758e-4` and `2.11842795e-4`). The exploratory step-size diagnostic (commit `95485767c7d3e8ebda4237b02f76d2db4b003647`) showed pure O(h²) truncation in the finite-difference regime responsible for those failures (errors decrease by approximately 100-fold per tenfold reduction in h around the original step). At the smallest steps a numerical error floor is visible. The derivative calculations and states were float64, while the original trained parameters and cue arrays remained float32; no minimum type standard deviation was near zero.

## Amended P0c

Compare the exact `jax.jacfwd` Jacobian of the same activity vector against the Richardson-extrapolated central finite-difference Jacobian:

```
J_R = (4*J_FD(h/2) - J_FD(h)) / 3
h = 1e-4
relative_error = ||J_R - J_AD||_F / ||J_AD||_F
```

Thresholds are **UNCHANGED**: relative error < `1e-4` for model A and < `1e-3` for model C at points away from switches (no unit within `10h` of a cap or zero switch, with h as above). The existing eligible-state rule and the ten original log-gain points per model remain unchanged. No additional tuning or choice of step is permitted after the amended results.

`local_recovery` and `observability_index` will use the exact `jax.jacfwd` Jacobian; finite differences are kept only as the independent check. The recovery objective, initialization, TRF solver, tolerances, condition-number criterion, and all other P0 criteria remain unchanged.

## Limitation

The hold-end states are not fully settled: the diagnostic's max absolute last-step residual was approximately 0.008–0.04 across the ten source states (observed range 0.007699–0.041311). The statistics therefore describe a **finite-time map**, not an equilibrium. The Jacobian is a derivative of this finite-time map; it is not an equilibrium sensitivity.

## Execution and decision rules

Preserve `p0_summary.txt` from the original run byte-for-byte as `p0_summary_original.txt`; the new `p0_summary.txt` records the amended run separately. Rerun the full CPU P0 gate (normal and optimized Python tests, P0c on A and C, then P0a/P0b on development seeds 0, 1, 2 only) with the original 120-case design. Stop on any failed gate and report the failure; do not change a threshold, seed or solver setting to obtain a pass. No reserved seeds 40–49, GPU jobs, Kaggle runner or later experiment. No edits to the original design or exploratory diagnostic.

AI-use disclosure: ChatGPT prepared this amendment from MD Ali Ashraf Yad's specified protocol before implementation or amended results.
