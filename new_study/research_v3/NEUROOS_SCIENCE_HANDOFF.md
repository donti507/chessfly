# NeuroOS science handoff: what the fly-compass research has established (6 Dec 2026)

**For:** the NeuroOS software chat.
**Source of truth:** GitHub `donti507/chessfly`, folder `new_study/`. Decision log `research_v3/RESEARCH_DECISION_LOG.md` (#1–30), claims table `research_v3/CLAIMS_TABLE.md`, full research handoff `research_v3/HANDOFF_v3.md`.

**Rule:** NeuroOS must only advertise features backed by a result marked **Confirmed** or **Verified** below. Exploratory results can be offered as "experimental" and must be labelled that way. The paper (submission 31 Jan 2027) has priority; NeuroOS work stays off its critical path.

---

## 1. Scientific results NeuroOS can build on

| # | Result | Status | Evidence | Software feature it supports |
|---|---|---|---|---|
| 1 | Same-fly reconstruction differences are a substantial fraction of between-fly differences: the synapse-detector change is 63.4% (52.6–79.3%) of the smallest between-fly excess, after depth matching | Confirmed (re-analysis, verified replay) | Fix A, X4 | **Reconstruction-uncertainty report:** depth-matched distance with a noise floor between any two versions of a circuit |
| 2 | Glomerulus averaging does not remove reconstruction differences | Exploratory | `glom_avg_distances.csv` | Warning: symmetry-level summaries are not immune |
| 3 | Trained networks fail by two routes: drift along the attractor, or bump loss | Confirmed descriptively | `mech_test` | **Failure classifier:** intact / drift / collapse / runaway |
| 4 | Linear-response theory predicts drift from a wiring perturbation | **Confirmed (P2-H1)** in 3 of 4 flies: r 0.842 (fly-clustered CI 0.81–0.90), slope 0.892 | `confirm_h1_h3*` | **Drift predictor:** given a trained network and a second reconstruction, predict 200-step heading drift without simulating |
| 5 | Exact error decomposition: linear response is exact apart from a bilinear term and a mask-change term; the mask term is bounded by the activity of flipped units | Proven (lemma) + numerically verified (9×10⁻¹⁶) + supported (X3) | `paper/v4/MATHEMATICAL_FRAMEWORK.tex` | **Validity meter:** report the bilinear/linear ratio; warn when it exceeds about 10–15% |
| 6 | A 10-step early-warning model predicts bump loss in **held-out** networks | **Confirmed (P3-H1)**: AUC 0.765 (CI 0.726–0.832), vs 0.631 for the spectral radius alone | `p3_*`, frozen model `results_v3/x2b_frozen_model.json` | **Bump-loss early warning** (frozen coefficients; no refitting in the tool) |
| 7 | The early warning does **not** reliably say *which* loss type | Not confirmed (P3-H2) | `p3_H2.csv` | Don't advertise type prediction |
| 8 | Refitting cell-type gains repairs 40-step heading but not 200-step heading | Confirmed (re-analysis) | Fix C | **Long-horizon check:** always report 200-step metrics after any refit |
| 9 | Training on angular integration does not improve transfer | **Confirmed negative (Addendum B)** | `addB_*` | Don't claim "dynamic-task training gives robustness" |
| 10 | Fly compass drift D ≈ 0.048 rad²/s [0.025, 0.087] (Noorman 2024 data) | Supporting | `gap4_*` | Reference value only; model time has no physical unit |
| 11 | A coarse 32-unit ring per connectome does not form a stable ring | Exploratory negative | pilots A | Don't offer "coarse ring" as a reduced model |

## 2. Parity targets (NeuroOS must reproduce these exactly from the same inputs)

| Quantity | Value | File |
|---|---|---|
| P2-H1 pooled median r / slope (s = 0.02) | 0.842 / 0.892 | `confirm_h1_h3_summary.txt` |
| P2-H3 AUC (s = 0.05) | 0.675 | same |
| P3-H1 AUC / events | 0.765 / 4,876 | `p3_summary.txt` |
| P3-H3 AUC | 0.631 | `p3_H3.csv` |
| Fix A detector ratio | 63.4% | `x4_summary.txt` |
| Fix C rescue, noise 0.5, at 40 / 200 steps | 92/75/55% and 67/25/12% | `fixC_summary.csv` |
| HB1 median d / p | 0.759° / 0.378 | `addB_summary.txt` |
| Jacobian check | max error 3.2×10⁻¹² | `x3_summary.txt` |
| Fly D | 0.048 rad²/s | `gap4_noorman_D.csv` |

## 3. Exact model conventions (implement exactly)

- **Row vectors.** h ← (1−α)h + α(ReLU(h)W + u), α = ½, two micro-steps per step.
- **Weights.** W = diag(e^γ)·κ·S·C: rows presynaptic, signs −1 for Δ7 and ER, κ scales SC to spectral radius 0.9 before the gains.
- **Jacobian (row convention).** J = (1−α)I + α D W, with D = diag(1[h>0]). Modes are *left* eigenvectors; the projector is P_s = V_s(U_sᴴV_s)⁻¹U_sᴴ over |λ| > 0.97.
- **Bump loss.** EPG amplitude ratio < 0.5 (collapse) or > 2 / non-finite (runaway).
- **Deformed** = shape correlation < 0.7, computed per protocerebral-bridge half. Don't count peaks: the EPG bump has two copies.

## 4. Coming later (don't build on these yet)

| Item | Expected | What it may add |
|---|---|---|
| X6: bump width and shape, fly vs model | ~1 week | A biological comparison feature without time units |
| X5: budget-matched comparator (optional) | Kaggle, when free | Closes a confound in result 9 |
| v4 paper text and figures | late December | Final wording of all claims |
| Second model class (spiking / LIF) | **Not before submission** | Would test generality; open limitation |

## 5. Lessons for the software

1. Never pool failure types into one score unless its direction holds for each type: the H3 failure came from mixing opposite relations.
2. Use a frozen-predictor, held-out-test workflow (develop → freeze → preregister → test). Build it into the tool as a reproducibility mode.
3. Cluster uncertainty by animal (4 flies), not by network or start.
4. Label every output Confirmed / Exploratory / Negative.
5. Pin the device (CPU vs GPU) per analysis; checkpoint long runs every 2k updates with bit-exact resume.
