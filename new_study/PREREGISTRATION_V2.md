# Preregistration v2: Does a two-mode drift theory predict how real connectome reconstruction differences degrade a trained head-direction attractor?

**Authors:** Md Ali Ashraf Yad (Wrocław University of Science and Technology), Nazifa Tabassum Nabila (Comilla University)
**Date:** DRAFT 2 December 2026 (to be deposited on Zenodo before any confirmatory run)
**Builds on:** arXiv:2610.29205 (v2) and Preregistration v1, doi:10.5281/zenodo.23382486
**Statistical plan:** `new_study/STATISTICAL_ANALYSIS_PLAN.md` (approved by N.T.N., 2 Dec 2026)
**Repository:** github.com/donti507/chessfly. Frozen-method commit: `0c78021`. Confirmatory scripts commit: _to be filled in before deposit_.

---

## 1. What has already been done (disclosure)

All of the following were run before this preregistration and are **exploratory**. None of their data are reused as confirmatory evidence.

| Work | Commit | Result used to design this study |
|---|---|---|
| Fixes A–C (distances, statistics, refit protocols) | f11d939, 57b1006 | Cell-type gain refits rescue most reconstruction differences at 40 steps, but not at 200 steps (slow drift remains) |
| Mechanism test | 2b2a247 | Two failure modes: bump loss and drift along the ring; noise-trained networks are not continuous rings |
| Drift check 1 (pre-specified, **failed**) | 8559314 | One-mode projection does not predict drift (median r = 0.32–0.37) |
| Drift checks 1b, 1c | 2004466, 0c78021 | Two-mode (slow-subspace) theory, followed around the ring, predicts 200-step drift under random cell-type gain noise (median r = 0.84–0.87, slope 0.89–0.93); bump loss predicted best by the spectral radius of the perturbed Jacobian (AUC 0.72–0.79) |
| Noorman 2024 fly drift (gap 4) | ec072e9, 93aafed | Fly D in darkness = 0.048 rad²/s |

The method was tuned on **random cell-type gain perturbations** applied to clean networks on their **own** wiring. The confirmatory tests below use **real reconstruction differences**, which the method has not seen.

## 2. Frozen method (no changes after deposit)

Model, networks and ring states are exactly as in `code/drift_check1c.py` (commit `0c78021`):
- Micro-step h′ = 0.5 h + 0.5 (ReLU(h) W + u), two micro-steps per step, W = W0·exp(g) (presynaptic rows).
- Ring: 64 cued headings, 300 settling steps with bias input only; states sorted by decoded heading.
- Slow subspace: eigenvectors of the micro-step Jacobian J = 0.5 I + 0.5 D W with |λ| > 0.97 (oblique projection with left and right eigenvectors; real part taken).
- Local speed v_j = slow-subspace linear prediction of the heading change after 5 steps, divided by 5.
- **Drift prediction:** integrate dθ/dt = v(θ) for 200 steps (periodic linear interpolation, Euler, step 1). Compared with the simulated heading change minus the unperturbed network's change from the same start (baseline subtraction).
- **Bump-loss predictor:** spectral radius of the perturbed micro-step Jacobian, maximum over ring states. Bump lost = EPG activity norm ratio < 0.5 or > 2 relative to the unperturbed state.

Eligible networks: the Stage 4d networks trained without noise (level 0.0) that pass the own-wiring screen (own error ≤ 80°), as in check 1c. Noise-trained networks are excluded from the drift tests because they are not continuous rings (reported separately, descriptively).

## 3. Real reconstruction differences

For a source network trained on wiring A and a target wiring B: ΔW_AB = W_B,mapped − W_A, where W_B,mapped is B's signed, spectrally normalised matrix mapped into A's neuron order with the v2 transplant maps (identity within one fly), with A's trained gains applied to both. Pairs: every ordered pair among the 7 wirings (`mcns`, `mcns_neuprint`, `hemibrain`, `fafb`, `fafb_unfiltered`, `fafb_buhmann`, `banc`) for which a map exists.

## 4. Confirmatory hypotheses

**H1. Drift along real difference directions.** For W = W_A + s·ΔW_AB with s = 0.02 (primary), the frozen drift prediction matches the simulated, baseline-subtracted 200-step heading change.
- Unit: source network × target wiring; summary = median over units of the Pearson r and the regression slope (simulated on predicted), over start headings with the bump intact.
- **Success:** median r ≥ 0.80 **and** median slope in [0.70, 1.30]. Also reported per source fly; the claim is restricted to flies where it holds.
- Secondary: s = 0.01 and 0.05 (same criteria, descriptive).

**H2. Predicting long-term failure after refitting.** After the cell-type gain refit (best protocol chosen on validation, Fix C rules), the network = wiring B with refitted gains. Its difference from the source network is ΔW_post. The frozen theory's predicted mean |200-step drift| (averaged over 64 headings) is compared with the observed 200-step test error (`test200`) of the refitted network.
- Predictor vs baselines: Spearman ρ between predictor and observed error, against the same ρ for (a) the v2 wiring-map distance and (b) ‖ΔW_post‖_F.
- Validation: leave-one-source-fly-out (variants of a fly kept together); report ρ per held-out fly.
- Inference: one-sided exact permutation of predictor values across unordered connectome pairs (both directions kept together), H0: ρ ≤ 0. Holm correction across H2's two baseline comparisons.
- **Success:** pooled ρ ≥ 0.50, Holm-adjusted p < 0.05, **and** predictor ρ exceeds wiring-distance ρ in at least 3 of 4 held-out folds.
- Note: ΔW_post may be outside the linear regime. If the predictor fails, that is reported as a limit of the theory, not hidden.

**H3. Bump loss.** In the H1 runs at s = 0.05, the spectral radius predicts bump loss by step 200 with AUC ≥ 0.70 (unit: source network × target × start heading; 95% CI by cluster bootstrap over source networks).

## 5. Data still to be generated (all after deposit)

1. H1 and H3 runs (CPU, scripts committed before running).
2. H2 needs refitted gains, which Fix C did not save. Fix C's refit is re-run for level 0.0 with `best_all` selection and the gains saved, using the same seeds and settings (Kaggle GPU). Refit results that differ from Fix C by more than 5° median are reported.

## 6. Exclusions and stopping

- Excluded: networks failing the own-wiring screen; start headings where the unperturbed bump is lost; runs that diverge (counted and reported).
- No additional seeds, networks or perturbation scales are added after seeing results.
- If a run crashes, it is re-run once with the same seed; persistent failures are reported.

## 7. What will be reported whatever the outcome

All three hypotheses with their criteria, per-fly results, the failed drift check 1, the exploratory history in Section 1, and any deviation from this document.

## 8. Known limitations

Four animals; one model class (trained rate networks); exploratory tuning on random perturbations; the theory is linear in the weight change; noise-trained networks are outside its scope.
