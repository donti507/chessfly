# Scientific audit of the v3 manuscript (`main_v3.tex`, commit 2a2ce09)

**Date:** 6 Dec 2026.
**Scope:** forensic check of v3 against code and result files before any v4 rewrite.

**What was checked directly:**
- code: `drift_check1.py`, `drift_check1b.py`, `drift_check1c.py`, `confirm_h1_h3.py`, `mech_test.py`, `fixC_refit_protocols.py`;
- results: `results_v3/*.csv` and the summary files;
- the v2 LaTeX source.

**Not done yet:** any new simulation. Everything below marked *proposed* is untested.

---

## 0. Verdict in five lines

1. **The code's mathematics is consistent.** The row-vector dynamics, Jacobian, spectral projector and linear response are implemented correctly. **The paper's description of them is ambiguous in two places and wrong in one** (§2).
2. **Several v3 sentences overstate or omit.**
   - "Refitting restored heading over 40 steps" is true for noise-trained networks only. For clean networks the rescue was 58/50/33%, not 92/75/55%.
   - The "62–63%" detector ratio has a very wide interval.
   - The drift result holds only for starts where the bump survived, and the abstract doesn't say so.
   - The title's "unpredictable" is not supported.
3. **The weakest scientific point is bump loss.** v3 has only shown that a *local spectral* predictor fails. A mechanistic decomposition (collapse vs runaway vs deformation) is cheap with the existing networks and is the highest-value next step (§5, X1–X3).
4. **The rating is honestly about 8 now.** A 9 needs (i) a mechanistic account of bump loss tested on held-out networks, (ii) statistics clustered at the fly level, and (iii) the budget-matched control. A second model class would add more, but isn't feasible by 31 Jan at proper quality.
5. **Feasible by 31 Jan:** the mathematical framework, X1–X6 and a third preregistration (P3) on held-out networks. **Not feasible:** an independent spiking-model replication. It stays a stated limitation.

---

## 1. Section-by-section assessment

| Section | Assessment | Action |
|---|---|---|
| Title | "Unpredictable bump loss" claims more than shown: only local predictors were tested. | Change after X1–X3. Candidates in §10. |
| Abstract | Numbers correct. Three issues: (a) drift result not marked as conditional on bump survival; (b) refit result shown only for noise-trained networks; (c) "nor wiring distance predicted" mixes H2 (post-refit failure) with bump loss. | Rewrite after X1–X3. |
| Introduction | Literature is adequate. The gap statement is clear. Missing: Beiran & Litwin-Kumar is cited but not engaged with; no statement of what is *theoretically* new. | Add one paragraph on what theory contributes (§3). |
| 2.1 Nine versions | Fine. | — |
| 2.2 Distances | "62–63%" is a ratio of two means. The detector excess CI is 0.006–0.049, so the ratio spans roughly 13–109% of the smallest between-fly excess. Also, one between-fly comparison is the reference, but all four flies differ in pipeline. | Report the ratio with a bootstrap CI. Soften to "a substantial fraction (point estimate 62%)". |
| 2.3 Attractors, two modes | Correct after decision #26. But the bump-loss criterion (EPG norm outside [0.5, 2]) can't separate collapse, runaway, a deformed or multi-peaked bump, and a bump that persists but has moved. | X1 adds a shape criterion. |
| 2.4 Refitting | Reports noise 0.5 only. At noise 0, best rescue at 40 steps was 58/50/33% (filtering/detector/between flies) and at 200 steps 58/17/9%. | Report both levels. |
| 2.5 Drift theory | Key result; numbers match the result files. Wording problems in §2 below. "Pooled median r" means the median over 104 units, not a pooled correlation. No interval is given. Hemibrain has n = 10 units. | Fix wording; add fly-clustered bootstrap CIs (X4). |
| 2.6 Bump loss | H3 numbers correct (0.675, CI 0.550–0.809, bootstrap over 18 networks). Networks are nested in 4 flies, so that CI is too narrow. Per-fly AUC ranges from 0.58 to 0.82. | Report per-fly AUCs; cluster the bootstrap by fly as a sensitivity. |
| 2.7 Integration | Correct. The three design issues are disclosed. | X5 (budget-matched comparator). |
| 2.8 Fly drift | Correct and appropriately demoted. Kopel's reference is unverified. | Verify the reference (Perplexity). |
| Discussion | Good structure. "Only one is predictable" must become "only one is predicted by the local linear quantities we tested". | After X1–X3. |
| Methods | Model equation correct. Drift-theory paragraph ambiguous (§2). Refit protocols now correct. | Replace with the formal framework (§2, §3). |
| Supplement | Claims table good. Supplementary figures lack per-panel statistics. | Minor. |

---

## 2. Equation audit (paper vs code)

**Implemented dynamics** (`drift_check1.advance`, row vectors, α = ½, two micro-steps per step):

    h ← (1−α) h + α ( ReLU(h) W + u ),    W = diag(e^γ) · κ · S C

Here:
- C: synapse counts, rows presynaptic;
- S = diag(s): signs, −1 for Δ7 and ER, +1 otherwise;
- κ: scales the signed matrix SC to spectral radius 0.9, *before* the gains are applied;
- γ: log-gains, scaling rows (presynaptic).

The paper writes W_ij = s_i e^{γ_i} κ C_ij, which matches ✔.

**Readout:** θ̂ = atan2 of ( ReLU(h_EPG) R + r ), where R is a fitted 2-column readout and r an offset ✔ (described in words only).

**Bump amplitude:** ‖ReLU(h_EPG) R + r‖ in the drift code, but the EPG activity norm in `mech_test` and the bump-loss flag. **Ambiguity:** the paper says "EPG activity norm"; confirm which quantity each analysis used, and state it.

**Micro-step Jacobian (row convention):** a perturbation propagates as δh' = δh J, with

    J = (1−α) I + α D W,    D = diag( 1[h*>0] )

The code builds exactly this. In row convention, D multiplies the *rows* of W ✔. The paper's "J = ½I + ½DW" is correct, **but the paper never says perturbations act from the left (row vectors)**. Readers will assume column convention, where the Jacobian is J^T. **Fix:** state the convention explicitly.

**Eigenvectors (error in the paper).**
- In row convention, the slow *mode shapes* are left eigenvectors (v J = λ v; SciPy's `left`).
- The projection uses the dual *right* eigenvectors, through the spectral projector P_s = V_s (U_sᴴ V_s)⁻¹ U_sᴴ, with V_s the right and U_s the left eigenvectors for |λ| > 0.97.
- The paper says the push is "projected … with the left eigenvectors". In row convention that's wrong. **Fix:** write the projector explicitly.

**Linear response actually computed** (`drift_check1b.predict_changes`): with the constant row forcing f = ReLU(h*) ΔW, the first-order change over one full step (two micro-steps) is α f (I + J). After n steps, the decoded-angle change is

    Δθ_n ≈ α f (I+J) Σ_{k=0}^{n−1} (J²)^k P_s g

where g = ∂θ̂/∂h is the readout gradient (column). This is mathematically correct, and P_s commutes with J. The paper's "converted … through the gradient of the decoded heading, averaged over 5 steps" describes it only loosely. **Fix:** give the equation.

**The linearisation point (not stated in the paper).**
- h* is a settled ring state, not an exact fixed point: the ring drifts intrinsically. That's why the baseline (unperturbed) drift is subtracted.
- The paper must say that the linearisation is around a *slowly moving* state, and that baseline subtraction removes the intrinsic drift only to first order.

**Spectral-radius predictor (H3).**
- Computed from the *perturbed* weights at the *unperturbed* ring states, then maximised over states. It is not the Jacobian at the perturbed attractor, which may not exist.
- This is a design choice. It is a plausible reason the predictor is weak, and the paper should state it (§4, mechanism M2).

**Regression:** the slope is simulated on predicted, with an intercept ✔ (`regression(pred, sim)`).

**Dimensions:** h has dimension N (409–434); W is N×N; f is 1×N; g is N×1; Δθ is a scalar ✔. **Time:** "step" = 2 micro-steps; there is no physical unit ✔ (already stated).

---

## 3. Theoretical extensions (ranked)

**T1. Linear response is exact inside an activation region (original, elementary, provable).**
- The model is piecewise affine: while no unit changes sign, ReLU(h) = hD, so the map is affine in h.
- For W' = W + ΔW, compare perturbed and unperturbed trajectories from the same start, writing δh_k = h'_k − h_k. Exactly:

      δh_{k+1} = δh_k J_k + α h_k⁺ ΔW + α δh_k D_k ΔW      (micro-step)

- So the linear response is exact apart from (i) the bilinear term α δh D ΔW, of second order in ‖ΔW‖, and (ii) activation-mask changes. Both are measurable.
- **This gives a validity condition with no free parameters:** the theory should hold while
  - the predicted |δh_i| stays below the margin |h*_i| of every active or near-threshold unit, and
  - n ‖ΔW‖ ‖P_s‖ ≪ 1.
- **It also explains the failure of check 1.** ‖P_s‖ grows with the condition number of the slow eigenvectors, which is large when two modes are near-neutral. That is exactly the clean-network case.
- **Novelty:** the algebra is elementary. Its use as a parameter-free validity and breakdown diagnostic for connectome-constrained ReLU attractors appears new (to verify in the literature matrix).

**T2. Phase–transverse decomposition, and two kinds of bump loss.**
- Write the state near the ring as phase φ plus transverse coordinates.
- **Runaway** (amplitude > 2) is transverse *linear* instability inside the current activation region. A perturbed region Jacobian with an eigenvalue above 1 is necessary for asymptotic linear growth in that region, so **the spectral radius should predict runaway**.
- **Collapse** (amplitude < 0.5) or loss of shape happens when units cross threshold, i.e. leave the region. Spectral quantities of the old region don't see it, so **the spectral radius should not predict collapse**.
- **Testable hypothesis:** H3's AUC of 0.675 is the average of a good runaway predictor and a poor collapse predictor.
- **Known theory, new application:** a mixed failure type explains why a single scalar fails, without calling bump loss "unpredictable".

**T3. Non-normal transient amplification.**
- J is strongly non-normal (signed, asymmetric connectome).
- Transient growth max_n ‖Jⁿ‖, or the ε-pseudospectral abscissa, can push a state out of its region before any eigenvalue crosses 1. The spectral radius ignores this.
- **Candidate predictors:** the maximum transient growth of the perturbed region Jacobian, and its structured stability radius.
- **Known theory** (Trefethen & Embree; Hennequin et al. 2012 for neural circuits); **new application.** Include only if it adds predictive value beyond T1/T2.

**Not recommended now:**
- Normal-hyperbolicity or invariant-manifold proofs. The ring isn't exactly invariant (intrinsic drift), and its normal rates are near 1 in clean networks, so the assumptions fail.
- Finite-time Lyapunov exponents. In this piecewise-affine system they reduce to products of region Jacobians, i.e. T1/T3.
- Bifurcation continuation. Too costly for the gain.

---

## 4. Three candidate frameworks for drift and bump loss

| | F1: piecewise-affine linear response | F2: phase–transverse failure taxonomy | F3: global attractor existence |
|---|---|---|---|
| Core idea | Linear response is exact within an activation region; it breaks down by the bilinear term and by region exits (T1) | Drift = phase dynamics; runaway = transverse eigen-instability; collapse/deformation = region exit (T2, T3) | Bump loss happens when the perturbed network has no stable ring near the old one; test by settling the *perturbed* network directly |
| Predicts | Where and when drift theory holds; first-exit time | Which failure type occurs; AUC by type | Survival from a cheap simulation of the perturbed system |
| Explains | Accuracy at s = 0.02 and decay to r 0.77 at s = 1; check-1 failure (conditioning) | Why the spectral radius gives about 0.7 | Why local predictors can't fully work |
| Novelty | Moderate-high (diagnostic, not theorem depth) | Moderate (known theory, new taxonomy and evidence) | Low-moderate (empirical), but reframes "unpredictable" honestly |
| Cost | ~1 CPU-hour | ~2–4 CPU-hours | ~2 CPU-hours |

All three are complementary. The paper's story could become: **drift is predicted by linear response, within a stated validity region; bump loss splits into types, some predicted by local stability and some only by nonlinear (region-exit or global) information.**

**Competing explanations for H3's AUC of 0.675** (X1–X3 test them):
- **M1, mixed failure types:** runaway is predictable, collapse isn't.
- **M2, wrong linearisation point:** the old ring state is used instead of the perturbed attractor.
- **M3, non-normal transients:** growth happens before eigenvalues cross 1.
- **M4, outcome noise:** a norm-only threshold misclassifies deformed bumps.
- **M5, fly heterogeneity:** per-fly AUC ranges from 0.58 to 0.82 on few networks.

---

## 5. Experiments needed, cost and status

| ID | What | Data | Compute | Status of result |
|---|---|---|---|---|
| X1 | Classify every H3/H2-diagnosis start as intact / collapse / runaway / deformed (bump-shape correlation with the unperturbed bump, peak count) / diverged; AUC of the spectral radius **by type** | Existing 18 networks, re-simulated | < 1 h CPU | Exploratory |
| X2 | New predictors: activation margin (T1), perturbed-attractor spectral radius (M2), transient growth max_n ‖Jⁿ‖ (T3), direct settle of the perturbed network (F3) | Same | 2–4 h CPU | Exploratory (development set) |
| X3 | Numerical validation of T1: bilinear-term size and mask flips vs s; linear-response error decomposition; finite-difference check of J against autograd | Same | ~1 h | Verification |
| X4 | Statistics: fly-clustered bootstrap CIs for H1 r/slope and H3 AUC; ratio CI for the 62%; noise-0 refit numbers; selection-effect check (drift prediction vs survival probability by s) | Existing CSVs | Minutes | Re-analysis |
| P3 | **Preregistration 3:** freeze the best X2 predictor and test it on **held-out networks never used in development**: the 21 noise-0.5 Stage 4d networks and the 10 Addendum B integration networks | Held-out | ~4–8 h CPU | Confirmatory |
| X5 | Budget-matched hold-trained comparator (60k updates, same protocol as Addendum B), then rerun the HB1 comparison as a secondary analysis | New training | ~30–35 h CPU on 2 workers | Exploratory secondary |
| X6 | Biology without timescale: EPG bump width and shape in Noorman 2024 imaging vs the model's bump (in glomeruli) | Figshare data (in repo pipeline) | ~2 h | Descriptive |
| X7 | Independent model class (LIF compass subnetwork after Shiu et al. 2024, or a constructed Biswas/Hulse-type ring) | New | Weeks | **Out of scope by 31 Jan**; a stated limitation |

Total feasible new compute: about 2 CPU-days, most of it X5 running in the background.

---

## 6. Statistical issues (summary; full detail later in `STATISTICAL_REVIEW.md`)

1. **Clustering.** H1 and H3 treat source networks (18, from 4 flies) as clusters. Fly-level dependence is ignored. Report fly-clustered sensitivity.
2. **Survivorship.** H1 conditions on intact bumps. The criterion was preregistered that way, so it isn't a violation, but every statement must say "conditional on survival", and survival rates must be reported beside r.
3. **The 62% ratio** needs a CI (bootstrap over thinning replicates for both numerator and denominator).
4. **HB1** exchangeability: already disclosed; sensitivity analyses done.
5. **No equivalence claims** from non-significant tests. v3 complies (the "pipeline ≈ fly" claim was withdrawn).
6. **Exploratory statistics** remain uncorrected and labelled. Keep it that way.

---

## 7. Roadmap (deadline: submit 31 Jan 2027)

| Week | Work |
|---|---|
| 7–13 Dec | X4 (minutes), X1, X3 (Codex). Write `MATHEMATICAL_FRAMEWORK.tex` (model, Jacobian, projector, Proposition T1 with proof). Start X5 in the background. Verify the 3 references. |
| 14–20 Dec | X2 on the development set. Pick one predictor by a rule fixed *before* looking at held-out data. Write P3 and deposit on Zenodo. |
| 21–27 Dec | P3 confirmatory run on held-out networks. X6. X5 finishes. |
| 28 Dec–10 Jan | Write v4 (`main_v4.tex`, `supplementary_v4.tex`). Final title. |
| 11–20 Jan | Four-reviewer adversarial review; ChatGPT package; fixes. |
| 21–31 Jan | PLOS formatting, contribution statement with Nazifa, submission, arXiv v3 replacement. |

---

## 8. Proposed v4 structure

1. **Introduction.** The problem, the gap, why the compass circuit, and the contributions (structural, theoretical, empirical).
2. **Model and theory** (main text, short):
   - the dynamical system and row convention;
   - ring states and slow subspace;
   - linear response with its exact error decomposition (T1) and validity condition;
   - failure taxonomy (T2).
3. **Results:**
   1. reconstruction differences in one fly are a substantial fraction of between-fly differences;
   2. trained networks are near-continuous attractors with two failure routes;
   3. linear response predicts drift, within its validity region (H1 + T1 validation);
   4. what bump loss is made of, and what predicts it (X1, X2, P3);
   5. transfer, refitting and the time horizon;
   6. a dynamic task doesn't buy transferability (HB1, plus X5);
   7. comparison with the fly (D, bump shape; X6).
4. **Discussion:** what is established, what isn't, and recommendations.
5. **Methods:** full detail, all three preregistrations (P1, P2, P3) and Addendum B, deviations.
6. **Supplement:** proofs, validation report, negative pilots, claims table.

---

## 9. Requested deliverables: realistic plan

| File | When |
|---|---|
| `SCIENTIFIC_AUDIT_V3.md` | Done (this file) |
| `MATHEMATICAL_FRAMEWORK.tex` + `THEORETICAL_DERIVATIONS.tex` | Week 1 (merged into one file if short) |
| `MATHEMATICAL_VALIDATION_REPORT.md` | After X3 |
| `NONLINEAR_STABILITY_ANALYSIS.md` | After X1/X2 |
| `EXPERIMENTAL_VALIDATION_REPORT.md` | After P3/X5/X6 |
| `STATISTICAL_REVIEW.md` | After X4 |
| `LITERATURE_NOVELTY_MATRIX.md` | Update existing v0.2 after Perplexity |
| `CLAIM_EVIDENCE_MATRIX.md` | Extends `CLAIMS_TABLE.md` |
| `JOURNAL_REVIEW_REPORT.md`, `CHATGPT_INDEPENDENT_REVIEW_PACKAGE.md` | Mid-January |
| `main_v4.tex`, `supplementary_v4.tex`, `references_verified.bib` | Late December |

v3 (`main_v3.tex`) and all results stay untouched.

---

## 10. Title candidates (decide after X1–X3)

- **A.** "Predictable drift and limits of stability prediction in connectome-constrained models of the fly compass" (the user's suggestion). Defensible now.
- **B.** "Reconstruction differences in the fly compass connectome cause predictable drift and bump loss that local stability does not predict". More specific.
- **C.** If X1–P3 succeed: "Reconstruction differences break connectome-constrained models of the fly compass by drift and by leaving the attractor's activation region".
