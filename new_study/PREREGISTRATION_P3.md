# Preregistration P3: an early-warning predictor of bump loss, tested on held-out networks

**Authors:** Md Ali Ashraf Yad, Nazifa Tabassum Nabila.
**Written:** 6 Dec 2026.

**Status at writing:**
- The predictor was developed and frozen on development networks only (X1, X2, X2b; commits 6c65911, 5c64762, 82b92d9).
- **No held-out network listed in §2 has been perturbed, scored or inspected for bump loss** in any analysis.

**Related registrations:** P1 (doi:10.5281/zenodo.23382486), P2 (doi:10.5281/zenodo.24757568), Addendum B (doi:10.5281/zenodo.24802162).

## 1. Question

The preregistered H3 predictor (spectral radius of the perturbed Jacobian at the unperturbed state) did not predict bump loss (AUC 0.675 < 0.70). Exploratory work on the H3 development networks suggested a reason: bump loss has two mechanisms.
- **Runaway** relates to the spectral radius of the Jacobian of the trajectory's *current* activation region.
- **Collapse** relates to EPG activity carried by neurons that switch sign early.

The mathematical basis is `paper/v4/MATHEMATICAL_FRAMEWORK.tex` (Lemma 1, Proposition 1).

**P3 asks:** does a frozen early-warning model, using only the first K = 10 steps after cue offset, predict bump loss in networks it was not developed on?

## 2. Networks

**Development (already used; excluded from P3):** the 18 clean (noise 0) Stage 4d networks of the H3 analysis.

**Held-out set (all of them, no further selection):**
1. **Set N:** the 21 Stage 4d networks trained with noise 0.5 (7 wirings × 3 seeds).
2. **Set B:** the 10 Addendum B integration-trained networks (best checkpoints; 5 wirings × 2 seeds), run as hold-task networks (angular velocity = 0).

A held-out network whose own-wiring 40-step hold error exceeds 80° is excluded *before* any perturbation, using the Stage 4d rule. Exclusions are reported.

## 3. Perturbations and outcomes

Exactly as in X2b (`code/x2b_early_warning.py`, at the commit that created the frozen model):
- **Perturbation:** each source network is perturbed towards every other wiring version with a neuron map, W(s) = W + s(W_target − W), at s ∈ {0.02, 0.05, 0.2, 1.0}, using the same headings and starts as X2b.
- **Cue:** given with the source weights. The perturbation starts at cue offset.

**Outcome at 200 steps** (X2 rules):
- **collapse:** final EPG amplitude ratio < 0.5;
- **runaway:** ratio > 2, or a non-finite state;
- **intact:** ratio in [0.5, 2] and left/right PB shape correlations ≥ 0.7;
- **deformed / unresolved / control-lost:** excluded, as in X2b.

**Any loss** = collapse or runaway.

**Eligibility:** starts already outside [0.5, 2], or non-finite, by step 10 are excluded and counted. They are already lost, not predicted.

## 4. Predictor (frozen, no refitting)

- Computed from steps 1–10 after cue offset only:
  - `rho_current`: spectral radius of the micro-step Jacobian at the start's own perturbed state at step 10;
  - `epg_activity_mask_change`;
  - `log_scale`.
- Standardised and combined with the coefficients, intercepts and scaler in `results_v3/x2b_frozen_model.json` (commit 82b92d9). **No parameter may change.**
- **Primary score:** P(any loss) = 1 − P(intact).

## 5. Hypotheses and criteria

**P3-H1 (primary).** On all eligible held-out starts (sets N and B pooled, all scales pooled), the primary score ranks any-loss above intact with **AUC ≥ 0.75**.
- **CI:** 95% interval from a cluster bootstrap over source *flies* (4 clusters: male CNS, hemibrain, FlyWire, BANC; FlyWire detector and filter variants count as FlyWire). 2,000 resamples. Reported, not part of the criterion.
- **Minimum events:** P3-H1 is tested only if there are at least **100 any-loss events** among eligible held-out starts. Otherwise the result is reported as descriptive and P3-H1 is declared **untestable**.

**P3-H2 (secondary, type-specific).** Using the model's class probabilities:
- runaway vs intact: AUC ≥ 0.80 (P(runaway));
- collapse vs intact: AUC ≥ 0.75 (P(collapse)).
- Each is tested only with at least 30 events of that type, and each is reported per scale.
- Development data showed collapse predicted *inversely* at s ≥ 0.2, so the collapse criterion is expected to be hard to meet at large scales. It is reported as registered either way.

**P3-H3 (comparison, descriptive).** AUC of the original H3 predictor (unperturbed-state spectral radius) on the same held-out starts. No criterion.

**Reported for each set separately (descriptive):** P3-H1 and P3-H2 for set N and set B.

## 6. Analysis rules

- **Code:** the confirmatory script `code/confirm_p3_early_warning.py` must be committed, and its hash recorded, **before** it is run on held-out networks. It may only call the X2b feature functions and the frozen model.
- **No further changes:** K, features, thresholds, classes and coefficients cannot be changed after deposit.
- **Every outcome is reported**, whether a criterion passes or fails.
- **Known limitations, stated now:**
  - (a) Set N networks rarely lose the bump (≤14% in the mechanism test), so the events may come mostly from set B.
  - (b) Starts and pairs share networks and wirings, so p-values are not computed. Clustered CIs are reported instead.
  - (c) Development and held-out networks share wirings; they differ in training (noise, task, protocol), so this tests transfer across trained solutions, not across circuits.
