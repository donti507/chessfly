# Claims table: v2 → v3 (draft, 3 Dec 2026)

| # | Claim | v3 status | Evidence |
|---|---|---|---|
| 1 | Reconstruction differences in one fly rival differences between flies (v2: detector effect 78–83% of the smallest between-fly difference) | **Weakened, survives** | Depth-matched: ≈62% (Fix A). Not removed by glomerulus averaging (0.109 → 0.114; exploratory). Fly-level p = 0.0625 is the floor with 4 flies. |
| 2 | ±1% change "breaks" trained networks | **Reframed** | Two failure modes. Uniform +1% scaling: clean networks lose the bump (16/18). Cell-type gain noise: heading drifts (200-step error 9° → 81°; bump lost in 39% of draws). Noise-trained networks keep the bump (≤14% lost). (`mech_test`) |
| 3 | Refitting cell-type gains rescues filtering differences only | **Withdrawn** | Rescue at 40 steps 92/75/55% (filtering/detector/between flies) vs v2 92/33/21%. At 200 steps 67/25/12%: gains fix short-term heading, not slow drift. Allowing cold restarts in validation selection raises 40-step rescue, but cold refits alone are worse than warm (decision #25). (Fix C) |
| 4 | Pipeline matters as much as which fly | **Withdrawn** | 90% CI −43.6° to +29.2° (Fix B) |
| 5 | Linear drift theory predicts drift caused by real reconstruction differences (H1) | **Confirmed in 3 of 4 flies** | Pooled r 0.842, slope 0.892 (prereg). Hemibrain r 0.775, reported. 20-step linear response r 0.98 (key figure). |
| 6 | Jacobian spectral radius predicts bump loss (H3) | **Not confirmed (narrow)** | AUC 0.675 vs 0.70 needed. Predictive power is about 0.7 in every analysis (0.707 with all starts; 0.64–0.77 in check 1c with the same exclusions). |
| 7 | The drift predictor ranks failure after refitting (H2) | **Not confirmed** | ρ 0.125. Cause: bump loss dominates at full scale (81%); no wiring measure predicts it. The theory holds where the bump survives (r 0.77). |
| 8 | Fly compass drift D in darkness | **Supporting measurement (not "first")** | 0.048 rad²/s [0.025, 0.087], from flies standing in darkness as described by Noorman et al. 2024; DANDI cross-check 0.0465 (no-cue blocks at 0/15, Basnak et al. 2025). Overlaps the Kopel 2026 bound (0.043). |
| 9 | Angular-velocity integration (registered in v2, not run) | **Confirmatory negative** (Addendum B, doi:10.5281/zenodo.24802162) | Own-wiring training works (gate 9/10, gain up to 0.99). Zero-shot transfer: integration-trained networks hold heading no better than hold-trained ones (HB1 median 0.76°, p 0.378), and transferred turning gain reaches 0.80 in 0/20 pairs, even within one fly. Fragility generalises across tasks. |
| 11 | (new, P3) An early-warning model (first 10 steps) predicts bump loss in held-out networks | **Confirmed (moderate)** | AUC 0.765 (fly-clustered CI 0.726–0.832) vs 0.631 for the H3 predictor; type-specific prediction (runaway/collapse) not confirmed (0.732, 0.656). |
| 10 | A second model type (coarse 32-unit ring) | **Exploratory negative** | Did not form a stable ring (3/6 vs 4/6 rule; |λ1| > 1). |

**Deviations to report:**
- The Zenodo file is labelled DRAFT.
- The H2 baseline test was clarified before data.
- Statistical decisions were delegated.
- Drift check 1 failed.
- Pilot A was dropped by its rule.
- B was revised after pilot 3 (decision #23) and run as Addendum B (HB1 failed). Addendum B design issues: non-independent pairs, a training-budget confound (budget-matched comparator not run), and the 10° threshold rationale.
