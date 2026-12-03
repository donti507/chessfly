---
title: "Fly compass connectome project: v3 handoff record"
subtitle: "State of the research as of 3 December 2026"
---

**Paper:** Yad, M. A. A. and Nabila, N. T. "Reconstruction differences rival individual differences in the fly compass connectome and break trained circuit models." arXiv:2610.29205 (v2). Comilla University.

**Goal:** a v3 for *PLOS Computational Biology*. Research finishes about 24 Jan 2027; submission about 31 Jan 2027. The same arXiv ID will be replaced with v3.

**How to use this file:** give it to a new chat as context. Every number below links to a file in the repository or the project docs. The repository is the source of truth.

# 1. Where everything lives

| Item | Location |
|---|---|
| Code and results | GitHub `donti507/chessfly`, branch `main`, folder `new_study/` (`code/`, `results_v3/`) |
| Preregistration v2 | Zenodo, doi:10.5281/zenodo.24757568 (scripts commit `2bc747d`; H2 clarification `af1c326`, made before data) |
| Statistical plan | `new_study/STATISTICAL_ANALYSIS_PLAN.md` |
| Preregistration files | `new_study/PREREGISTRATION_V2.md`, `PREREGISTRATION_V2_CLARIFICATION.md` |
| Project docs (claude.ai project "chess going") | `research_v3/RESEARCH_AUDIT.md`, `RESEARCH_DECISION_LOG.md`, `LITERATURE_NOVELTY_MATRIX.md` |
| Fix plan | https://claude.ai/artifact/QiqZTDGYaZpRkym59pi6GF |
| Venue plan | https://claude.ai/artifact/MU2wwbmC9xcD5XFFrSxwiG |
| Local working copy (user's PC) | `E:\projects\chessfly\new_study` (RTX GPU); Kaggle used for long runs; Codex runs and commits the scripts |

**Rules that still apply**

- The arXiv paper password is shared only privately with the co-author. It is never written in files, chats or commits.
- Never commit secrets. The user's data is not to be shared for training.
- Nazifa Tabassum Nabila lost her laptop. Her statistical decisions were delegated to M.A.A.Y. and recorded as delegated. Do not ask her for more work. Agree the contribution statement with her once, near submission.
- The user wants short, simple answers. Perplexity is run by the user; Claude writes the prompts.

# 2. What the arXiv v2 paper did

**Model.** Rate network on each connectome's central-complex compass circuit: h ← 0.5h + 0.5(ReLU(h)W + u), two micro-steps per step. W = W0·exp(g), with g a per-presynaptic-cell-type gain (row scaling). Spectral radius 0.9 at initialisation. Heading cue for 5 steps into ER neurons, bias into PEN, readout from EPG. Success ("rescued") = heading error below 30° at 40 steps; failure = error above 80°.

**Data: nine reconstruction versions.** `mcns`, `mcns_neuprint`, `mcns_v09` (identical to `mcns`), `hemibrain`, `fafb`, `fafb_unfiltered`, `fafb_buhmann`, `banc`, `banc_v626`. These cover four flies (male CNS, hemibrain, FAFB/FlyWire, BANC) and several reconstructions of the same fly (filtering choices, synapse detectors, releases).

**Networks.** Stage 4d: 7 wirings × 3 seeds × 2 training noise levels (0.0 and 0.5).

**v2 claims.**

1. Differences between reconstructions of the same fly are as large as differences between flies (detector effect 78–83% of the smallest between-fly difference).
2. Trained networks break when moved to another reconstruction; a ±1% change "breaks the network".
3. Refitting cell-type gains rescues only filtering differences.
4. "Pipeline ≈ fly": reconstruction pipeline matters as much as which fly.

# 3. What v3 tried, and what happened

The audit (Phase 0) found three problems that could change the headline numbers: sampling-depth bias in distances, ignoring pair dependence in statistics, and seed variance in refits. These became Fixes A–C. Gap analysis (with Liu 2026 and Biswas et al.) added Gaps 1–4 and a drift theory.

## 3.1 Fixes (all done)

| Fix | What it did | Result | Effect on v2 claims |
|---|---|---|---|
| A: depth-matched distances (`code/fixA_depth_matched_distances.py`) | Binomial thinning of all versions to BANC depth, threshold ≥5, noise floor | Detector effect ≈ 62% of the smallest between-fly difference (v2: 78–83%). BANC distances are not a sampling artefact. Found a threshold inconsistency: male CNS and FlyWire used ≥5, others ≥3. | Claim 1 weakened but survives |
| B: dependence-aware statistics (`code/fixB_dependence_aware_stats.py`) | Exact unordered-pair permutation, fly-level sign-flip, cluster bootstrap, Holm | Distance–refit ρ survives (p = 0.02). Fly-level p = 0.0625 (the minimum possible with 4 flies). "Pipeline ≈ fly" has 90% CI −43.6° to +29.2°. | Claim 4 **withdrawn** |
| C: refit protocols (`code/fixC_refit_protocols.py`, `fixC_analysis.py`, commit 57b1006) | zeroshot, orig, long, restart, cold; validation-selected best | Rescue at 40 steps (noise 0.5; filtering/detector/between-fly) = 92/75/55% vs v2 92/33/19%. At 200 steps it falls to 67/25/12%. Cold start beats warm start (supports Liu's warm-start bias). | Claim 3 **withdrawn**: gains fix short-term heading, not slow drift |

**Fix C bug (fixed):** the selector picked diverged restarts. Fixed by `best = np.where(np.isfinite(v_all), v_all, np.inf).argmin(1)`.

**Audit correction:** seed spread above 40° is 11/42 (clean) and 13/42 (noise), not 30/42 (two noise levels had been pooled).

## 3.2 Gaps (done)

- **Gap 3, cell-type counts** (`code/gap3_celltype_counts.py`): compared after scaling by the shared-region visibility factors in Scheffer 2025, Table 4 (male CNS : dataset = hemibrain 1.34, fafb 1.45, fafb_buhmann 1.26, banc 1.95). An earlier prompt used whole-dataset factors, which inflated hemibrain about 5×; corrected in commit 14dd327.
- **Gap 4, fly drift in darkness** (`code/gap4_noorman_drift.py`, `gap4_units_check.py`; commits ec072e9, 93aafed): Noorman 2024 data, 10 flies. D = 0.048 rad²/s [0.025, 0.087]; 0.035 without outlier fly 394; robust to thresholds (0.048–0.052). Matches the DANDI 000289 estimate (0.0465). Kopel 2026 reports ≈ 0.012 (bound 0.043) and must be discussed. Our claim: first estimate from raw imaging data.
- **Mechanism test** (`code/mech_test.py`, commit 2b2a247): failure has two modes.
  - Clean networks under a +1% uniform scale lose the bump: amplitude runs away (median ×34; 76% of networks).
  - Under realistic 1% cell-type gain noise, most keep the bump, but heading drifts (0.6° to 81° at 200 steps).
  - Noise-trained networks keep the bump (≤14% lost): they fail by drift.
  - So v2's "±1% breaks the network" must be reframed.

## 3.3 Drift theory

- **Check 1 (pre-specified): FAILED.** Median r 0.37/0.32, slope 0.14 (commit 8559314). Three reasons:
  - Clean networks have two near-neutral modes (λ1 ≈ λ2 ≈ 1), so a one-mode projection is ill-conditioned.
  - Noise-trained networks are not continuous rings (λ1 0.5–0.93).
  - Intrinsic drift was not subtracted.
- **Checks 1b/1c (exploratory): worked.** Linear response predicts 20-step drift (r 0.98, slope 1.01). Following the slow-subspace speed field around the ring predicts 200-step drift (r 0.84–0.87, slope 0.89–0.93; 18 clean networks). For bump loss, the perturbed-Jacobian spectral radius (AUC 0.72–0.79) beats an amplitude score (0.57–0.64). Commits 2004466, 0c78021.
- **Frozen method:**
  - Slow subspace: eigenvectors of the micro-step Jacobian J = 0.5I + 0.5DW with |λ| > 0.97, oblique projection.
  - 5-step local speed, followed around the ring for 200 steps.
  - Bump loss: EPG norm ratio below 0.5 or above 2. Predictor: perturbed spectral radius.

## 3.4 Confirmatory tests (preregistered, doi:10.5281/zenodo.24757568)

| Hypothesis | Criterion | Result | Status |
|---|---|---|---|
| H1: theory predicts drift on real reconstruction differences (small scale s = 0.02) | median r ≥ 0.80, slope 0.7–1.3 | pooled r 0.842, slope 0.892. BANC, FAFB and male CNS pass; hemibrain r 0.775 | **PASSED** (claim limited to 3 of 4 flies; hemibrain reported) |
| H3: spectral radius predicts bump loss | AUC ≥ 0.70 | AUC 0.675 (0.550–0.809) | **FAILED** |
| H2: drift predictor ranks post-refit failure | ρ ≥ 0.50; beats baselines (Holm); wins in ≥3/4 held-out flies | ρ 0.125; Holm p 0.783; wins in 2/4. Baselines also weak (distance 0.075, ‖ΔW‖ 0.086) | **FAILED** |

Files: `results_v3/confirm_h1_h3_summary.txt` (commit 22692aa), H2 outputs (commit 8089378), scripts `confirm_h1_h3.py`, `refit_save_gains.py`, `confirm_h2.py`.

**Why H2 failed (exploratory diagnosis, `code/h2_diagnosis.py`, commit 8af327a).** On starts where the bump survives, drift prediction stays good up to the full real difference (s = 1: r 0.77, slope 0.73). But bump loss rises from 12% (s = 0.02) to 81% (s = 1), and refitted networks lose the bump in 49% of starts. No predictor captures post-refit failure (best: wiring distance vs fraction lost, ρ 0.30). **Decision: no H2b.**

**Paper message:** the drift theory holds wherever the bump survives. Real reconstruction differences mostly fail by bump loss, which wiring alone does not predict (an open problem). The linearity plot is the key figure.

## 3.5 Attempts to reach 8/10 (December 2026)

**A: second model type (coarse ring) — FAILED, dropped.** The aim was a 32-unit EPG–Δ7 ring per version (angle bins from `positions.py`; 4 block scales + bias + cue fitted by Nelder–Mead) to replicate H1 in a second model (`code/coarse_ring_pilot.py`).

- **Pilot 1** (commit 781fcd4). Errors 17–43°. Only `banc` and `banc_v626` had λ1 > 0.97, so there was no slow mode and the bump decayed. Drift r 0.13–0.22, only 6–14 of 30 pairs valid, bump loss 40–60%. Cause: the fit only scored 40-step error, so nothing forced a persistent bump.
- **Pilot 2, fit fix only** (local commit 93eb5a0; push to `main` still needed). The loss added 200-step error and an eigenvalue penalty. Stop rule, set before the run: at least 4 of 6 versions with 200-step error under 30° and |λ1| above 0.97. Result: **3 of 6** (`mcns`, `fafb_buhmann`, `banc`). All three passing fits had |λ1| above 1 (unstable at the bump), and the errors stayed flat at 20–30°, which looks like a few fixed points, not a ring.
- **Decision:** drop A, and report it in the Supplement as a negative exploratory pilot. The rule was not changed after seeing the result.

**B: angular-velocity integration (turning) — IN PROGRESS.** `code/integration_pilot.py`: lateralised velocity input to PEN, OU turns.

- **Pilot 1** (2 wirings × 2 seeds, 8k updates): trains but under-integrates (error 13–31° at 80 steps, gain 0.46–0.86, still improving).
- **Pilot 2:** Codex adds `--updates/--out`; run `python code\integration_pilot.py --updates 20000 --out pilot2`. If it integrates well, write a preregistration addendum with pass criteria, deposit it on Zenodo, then run the confirmatory test.

# 4. Literature and novelty

| Paper | What it does | What it means for us |
|---|---|---|
| Liu, arXiv:2611.14508 (cites us) | Warm-start/P1 transfer bias | Supports Fix C (cold beats warm); cite |
| arXiv:2611.31644 (cites us, ref. 22) | — | Verified citation |
| Biswas et al., bioRxiv 2024.11.01.621596 | Gain compensation in an 8-unit model (γEE, γEI, γIE, γII) | Basis for "gain-compensable vs residual" split |
| Scheffer 2025 (male CNS) | Table 4 visibility factors | Used in Gap 3 |
| Noorman 2024; DANDI 000289 | Fly darkness drift data | Gap 4; check DANDI no-cue blocks are true darkness before saying "drifted in darkness" |
| Kopel 2026 | D ≈ 0.012 rad²/s (bound 0.043) | Must discuss vs our 0.048 |
| Hulse, Aneesh, Romani, Jayaraman, Hermundstad 2026, bioRxiv 10.64898/2026.05.18.725766 (v1, 20 May 2026) | Trained 156-unit rate RNNs (ring-, connectome- and unconstrained) on male CNS; analytic rings cloned from Noorman; Δ7/EPG symmetry consistent in hemibrain; qualitative drift test only | Does not compare reconstructions, use FAFB/BANC, transfer parameters, or use eigen theory. Their Discussion says reconstruction variance "could obscure" symmetries but does not test it; we do. Drop any "first connectome-constrained HD RNN" wording; say "first test across reconstructions". Their symmetry analysis averages over glomeruli with a ≥5 threshold. Optional exploratory check: does glomerulus averaging rescue transfer? Supplement section 4.4.3 not yet read. |

Perplexity found no new connectomes of the compass circuit.

**Novelty claims that stand:**

- First comparison of reconstructions of the same fly, with parameter transfer.
- A preregistered drift theory that predicts drift on real reconstruction differences (H1).
- Bump loss identified as the main failure mode that wiring doesn't predict.
- First D estimate from raw imaging data.

# 5. Things that went wrong, and how they were fixed

- **Zenodo DRAFT label.** The deposited preregistration file is labelled DRAFT and lacks the scripts hash. Add a description note (scripts commit 2bc747d) and report it as a deviation.
- **Deleted v3 branch.** It was deleted after the merge, so a Kaggle clone failed; use `main`.
- **Kaggle `%cd` lost between cells.** Put all commands in one cell.
- **No `unzip` on Windows.** Use PowerShell `Expand-Archive`.
- **Fix B pandas bug.** `.level` was fixed to `["level"]`. Fix B is also slow on Windows; it was run to completion.
- **Wrong Gap 3 visibility factors.** Corrected (see 3.2).

**Deviations to report in v3:**

- The DRAFT label.
- The H2 baseline test, clarified before data.
- The delegation of statistical decisions.
- The check 1 failure.
- Pilot A dropped by its stop rule.

# 6. Rating and plan

- **Current estimate:** about 7.5/10. H1 passed and the fixes and Gap 4 are solid; H2 and H3 failed but are reported honestly. With A dropped, **B is now the only route to about 8.**
- **To do:**
  1. B pilot 2.
  2. If B works: preregistration addendum on Zenodo, then the confirmatory integration test.
  3. Optional glomerulus-averaging check (Hulse).
  4. Zenodo description note.
  5. Final figures, including the linearity plot.
  6. Write v3 and review it (ChatGPT review).
  7. Agree the contribution statement with Nazifa.
  8. Submit to PLOS CB (ask PLOS about the Research4Life fee route).
  9. Replace the arXiv version with v3.
  10. Optional: email Dr. Muñoz Arias (embodied extension, not on the critical path).
- **Venues:** PLOS Computational Biology is first choice; others are in the venue plan.
