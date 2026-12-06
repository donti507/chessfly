# Fly compass connectome project: handoff record (v3.1)

**State as of 6 December 2026.** Experiments are finished; figures are done; writing comes next.

**Paper:** Yad, M. A. A. and Nabila, N. T. "Reconstruction differences rival individual differences in the fly compass connectome and break trained circuit models." arXiv:2610.29205 (v2). Affiliations: M.A.A.Y., Wrocław University of Science and Technology (283109@student.pwr.edu.pl); N.T.N., Comilla University. v2 LaTeX source: `new_study/paper/v2_source/`.

**Three preregistrations exist; don't mix up their hypothesis labels:** (1) the original, doi:10.5281/zenodo.23382486 (15 Oct 2026; H1–H5 of v2: transplant ratio, neuron vs cell-type, distance, ring criteria, fly drift); (2) "Preregistration v2", doi:10.5281/zenodo.24757568 (drift theory H1–H3 of v3); (3) Addendum B, doi:10.5281/zenodo.24802162 (HB1/HB2). In the v3 paper, label them P1-H1…H5, P2-H1…H3 and P2-HB1/HB2.

**Goal:** v3 for *PLOS Computational Biology*. Research ends about 24 Jan 2027; submission about 31 Jan 2027. arXiv v3 will replace the same ID.

**How to use this file:** give it to a new chat as context. The repository is the source of truth; every number below points to a file or commit there.
- Sections 1–7 are the research.
- Section 8 is for building software on top of it.

---

# 1. Where everything lives

| Item | Location |
|---|---|
| Code and results | GitHub `donti507/chessfly`, branch `main`, folder `new_study/` (`code/`, `results_v3/`, `research_v3/`) |
| Preregistration v2 | doi:10.5281/zenodo.24757568 (scripts commit `2bc747d`; H2 clarification `af1c326`, made before data) |
| Addendum B (integration transfer) | doi:10.5281/zenodo.24802162 (published 3 Dec 2026; file = `new_study/PREREGISTRATION_V2_ADDENDUM_B.md`, commit `18ef684`) |
| Statistical plan | `new_study/STATISTICAL_ANALYSIS_PLAN.md` |
| Claims table (v2 → v3) | `new_study/research_v3/CLAIMS_TABLE.md` (also in the claude.ai project) |
| Decision log (#1–25) | `new_study/research_v3/RESEARCH_DECISION_LOG.md` (the claude.ai project copy may lag; the repo copy is current) |
| Project docs (claude.ai project "chess going", `research_v3/`) | Audit, novelty matrix, claims table, decision log, this handoff, and NeuroOS reviews (Phase 3 code review, mathematical review, research review and roadmap) |
| Fix plan / venue plan | https://claude.ai/artifact/QiqZTDGYaZpRkym59pi6GF and https://claude.ai/artifact/MU2wwbmC9xcD5XFFrSxwiG |
| Compute | Codex Cloud CPU (current runs); user's RTX PC at `E:\projects\chessfly\new_study`; Kaggle |
| Related repos | `donti507/connectometwin` (web companion to the paper); `donti507/neuroos` (public repo holds only a LICENSE; local work in `E:\NeuroOS`, commit `68e574a`, not pushed) |

**Rules that still apply**
- The arXiv paper password is shared only privately with the co-author. It is never written in files, chats or commits.
- Never commit secrets. The user's data is not to be shared for training.
- Nazifa Tabassum Nabila lost her laptop. Statistical decisions were delegated to M.A.A.Y. and recorded as delegated. Don't ask her for work. Agree the contribution statement with her once, near submission.
- Short, simple answers. Perplexity and Biomni are run by the user; Claude writes the prompts and checks their answers. Codex runs and commits the code.
- Any pass/fail rule is fixed **before** a run and never relaxed afterwards. Every failure is reported.

# 2. What arXiv v2 did

**Model.**
- Update rule: h ← 0.5h + 0.5(ReLU(h)W + u), with two micro-steps per step.
- Weights: W = W0·exp(g), where g is a per-presynaptic-cell-type log-gain (row scaling).
- Spectral radius 0.9 at initialisation.
- Input and readout: cue for 5 steps into ER, bias into PEN, readout from EPG.
- Outcomes: "rescued" = error under 30° at 40 steps; failure = error over 80°.

**Nine versions:** `mcns`, `mcns_neuprint`, `mcns_v09` (identical to `mcns`), `hemibrain`, `fafb`, `fafb_unfiltered`, `fafb_buhmann`, `banc`, `banc_v626`. These are four flies, plus several reconstructions of the same fly.

**Networks (Stage 4d):** 7 wirings × 3 seeds × noise 0.0 and 0.5, trained for 8,000 updates.

**v2 claims and their v3 status** (detail in `CLAIMS_TABLE.md`):

| # | v2 claim | v3 status |
|---|---|---|
| 1 | Within-fly reconstruction differences rival between-fly differences (78–83%) | Weakened, survives: 62% depth-matched |
| 2 | ±1% breaks networks | Reframed as two failure modes |
| 3 | Refitting rescues filtering only | **Withdrawn** |
| 4 | Pipeline ≈ fly | **Withdrawn** |

# 3. Fixes and gaps (done)

| Item | Result | Source |
|---|---|---|
| Fix A, depth-matched distances | Detector effect ≈62% of the smallest between-fly difference. BANC is not a sampling artefact. Thresholds were inconsistent in v2 (≥5 vs ≥3). | `code/fixA_depth_matched_distances.py`, `results_v3/fixA_*` |
| Fix B, dependence-aware statistics | Distance–refit ρ survives (p = 0.02). Fly-level p = 0.0625 is the floor with 4 flies. "Pipeline ≈ fly" CI −43.6° to +29.2°. | `code/fixB_dependence_aware_stats.py`, `fixB_stats.csv` |
| Fix C, refit protocols | 40-step rescue 92/75/55% (filtering/detector/between fly, noise 0.5) vs v2 92/33/19%; 200-step 67/25/12%. Cold restarts help only via validation selection; cold alone is worse than warm (decision #25 corrects #11). | `code/fixC_*.py` (57b1006) |
| Audit correction | Seed spread above 40° in 11/42 (clean) and 13/42 (noise) pairs, not 30/42 | — |
| Gap 3, cell-type counts | Scaled by Scheffer 2025 Table 4 shared-region factors (hemibrain 1.34, fafb 1.45, fafb_buhmann 1.26, banc 1.95) | `code/gap3_celltype_counts.py` (14dd327) |
| Gap 4, fly drift D | 0.048 rad²/s [0.025, 0.087] (Noorman 2024, 10 flies, standing bouts); 0.035 without fly 394; DANDI 000289 cross-check 0.0465 | `code/gap4_*.py` (ec072e9, 93aafed) |
| Mechanism test | Uniform +1% scaling: clean networks lose the bump (76%). 1% cell-type noise: heading drifts (0.6° → 81° at 200 steps). Noise-trained networks keep the bump (≤14% lost). | `code/mech_test.py` (2b2a247) |
| Glomerulus averaging (Hulse-style; exploratory) | FlyWire detector distance **rose** 0.109 → 0.114 (filtering 0.091 after averaging). Differences are at glomerulus level, so averaging is no remedy. Caveat: 58/135 FlyWire bridge neurons used inferred angle bins. | `results_v3/glom_avg_distances.csv` (4acc80a) |

**Darkness wording, settled.**
- Noorman 2024 data: "flies standing in darkness (as described by Noorman et al. 2024)". Their Methods don't define the lighting. Trials last 20 min.
- DANDI 000289 / Basnak et al. 2025: "no-cue blocks (display at background 0/15, called 'darkness' by Basnak et al.)". Blocks last 200 s.
- Never write "true darkness" or "lights off". "First D estimate" is demoted to a supporting measurement; it overlaps Kopel 2026's bound (0.043).

# 4. Drift theory and confirmatory tests

**Drift checks.**
- Check 1 (pre-specified) FAILED: r 0.37/0.32.
- Causes:
  - two near-neutral modes in clean networks;
  - noise-trained networks are not rings;
  - no baseline subtraction.
- Checks 1b and 1c (exploratory) worked:
  - 20-step linear response: r 0.98, slope 1.01.
  - 200-step follow-the-bump: r 0.84–0.87, slope 0.89–0.93.

**Frozen method.**
- Slow subspace: eigenvectors of J = 0.5I + 0.5DW with |λ| > 0.97, oblique projection.
- Speed: 5-step local speed, followed around the ring for 200 steps.
- Bump loss: EPG norm ratio below 0.5 or above 2. Predictor: perturbed-Jacobian spectral radius.

**Preregistered results** (doi:10.5281/zenodo.24757568):

| Test | Criterion | Result |
|---|---|---|
| H1: drift theory on real reconstruction differences (s = 0.02) | r ≥ 0.80, slope 0.7–1.3 | **PASSED** in 3 of 4 flies: pooled r 0.842, slope 0.892; hemibrain r 0.775 |
| H3: spectral radius predicts bump loss | AUC ≥ 0.70 | **FAILED, narrowly**: 0.675 (0.707 if all starts are kept, but the preregistered exclusions apply) |
| H2: drift predictor ranks failure after refitting | ρ ≥ 0.50 | **FAILED**: ρ 0.125 |

- **H3 reconciliation (exploratory, 4acc80a).** Same 18 source networks. With H3's exclusions applied, check 1c gives 0.64–0.77. The gap comes from exclusions and noise, not a different population: the predictor sits at about 0.7 everywhere.
- **H2 diagnosis (exploratory, 8af327a).** On bump-intact starts, the theory holds up to the full difference (r 0.77). But bump loss rises from 12% to 81%, and nothing predicts it. No H2b.

**Paper message:** the drift theory holds wherever the bump survives. Real reconstruction differences mostly fail by bump loss, which wiring alone does not predict. The linearity plot is the key figure.

# 5. Attempts to reach 8/10

## A: second model type (coarse 32-unit EPG–Δ7 ring), DROPPED (decision #22)
- **Pilot 1** (781fcd4): no slow mode in 4 of 6 versions; drift r 0.13–0.22.
- **Pilot 2** (93eb5a0): passed 3 of 6 against a pre-set rule of 4 of 6. The passing fits had |λ1| > 1 and flat 20–30° error, i.e. discrete points, not a ring.
- Reported in the Supplement as an exploratory negative.
- This also answers the "analytic ring" suggestion from Biomni: a fit with a few gains doesn't make a stable ring.

## B: angular-velocity integration, now the confirmatory transfer test
| Step | Result |
|---|---|
| Pilot 1 (8k updates) | Under-integrates: gain 0.46–0.86 |
| Pilot 2 (20k, 3813178) | Rule failed 0/4. Two fits good (gain 0.93/0.96, error 6–8°) but still improving; `mcns` s0 blew up (92°). |
| Pilot 3 (40k, cosine decay, clipping, best checkpoint; declared "final") | `mcns` s0 passed (0.966, flatness 4.7%); `mcns` s1 gain 0.963 but flatness 5.4% vs 5%, so it failed. The cloud worker stopped during `fafb`. B was dropped (f41a5ee). |
| Revision (decision #23, before any confirmatory data) | The failure came from the training budget, not the task. The cutoff was **not** relaxed. The final pilot was merged with the confirmatory run under **Addendum B** (doi:10.5281/zenodo.24802162). Reported as a deviation. |

**Addendum B design:**
- **Networks:** 5 wirings (`mcns`, `hemibrain`, `fafb`, `fafb_buhmann`, `banc`) × seeds 0, 1. Training: 60k updates, cosine decay to 10%, clipping 1.0, best checkpoint, checkpoints every 2k with resume.
- **Gate:** at least 8 of 10 fits with gain ≥0.9 and flat (running-best improvement under 5% over the last 10k updates), and at least one qualifying fit per wiring. If the gate fails, B is final-negative.
- **HB1 (primary):** zero-shot transfer, hold error at 200 steps.
  - Effect: integration-trained vs Stage 4d hold-trained, same wirings, seeds and noise.
  - Test: exact sign-flip over 10 unordered pairs.
  - Pass: p < 0.05 and median d ≥ 10°.
- **HB2 (descriptive):** transferred integration gain ≥0.8, within-fly vs between-fly.

**Result (6 Dec): CONFIRMATORY NEGATIVE** (decision #24):
- **Gate PASSED:** 9/10 fits (`fafb_buhmann` s0 gain 0.842 missed; commit 973b406).
- **HB1 FAILED:** median d 0.759°, exact one-sided p 0.378. Script eb2dd5a was committed before the run; results 9793646.
- **HB2:** transferred turning gain ≥0.80 in 0/2 within-fly and 0/18 between-fly pairs. Transferred gain is about 0, so the networks don't turn at all after transfer.
- 24,284 of 160,000 hold starts diverged (kept at 180°).
- **Exploratory sensitivity:** p 0.406 (5 source wirings), 0.688 (4 animals).
- **Meaning:** integration training gives no transfer robustness, and fragility generalises across tasks. The budget-matched comparator was not run (HB1 failed) and is disclosed.

**Design issues to disclose** (from the NeuroOS research review §5.2). The addendum runs as written regardless:
1. **Non-independent pairs.** The 10 unordered pairs share wirings, and `fafb`/`fafb_buhmann` are the same fly, so the minimum p (1/1024) overstates the evidence. Report an animal-level sensitivity analysis: average within source wiring, or a wiring-level permutation.
2. **Training-budget confound.** The comparator was trained with the old 8k-update protocol, the new networks with 60k plus checkpoint selection. Report a budget-matched hold-trained comparison as exploratory.
3. **The ≥10° threshold.** State why 10° was chosen, given that seed spread exceeds 40° in some pairs.

# 6. Literature and novelty

| Paper | Relevance |
|---|---|
| Liu, arXiv:2611.14508 (cites us) | Protocol/warm-start bias concern; our data do not directly confirm it (#25) |
| Muñoz Arias, arXiv:2611.31644 "The cyborg fly" (cites us, ref. 22) | Embodied extension (optional email) |
| Biswas et al., bioRxiv 2024.11.01.621596 | Gain compensation; basis for the gain-compensable vs residual split |
| Scheffer 2025 | Visibility factors (Gap 3) |
| Noorman 2024; Basnak 2025 (DANDI 000289) | Darkness drift data; wording in §3 |
| Kopel 2026 | D ≈ 0.012 (bound 0.043); discuss lag range and run selection |
| Hulse et al. 2026, bioRxiv 10.64898/2026.05.18.725766 (v1, 20 May) | Trained connectome-constrained HD RNNs on male CNS; qualitative drift; no FAFB/BANC; no reconstruction comparison; no eigen theory; doesn't cite us. Drop "first connectome-constrained HD RNN" and say "first test across reconstructions". Their untested caveat about reconstruction variance is the one we test. Supplement 4.4.3 unread. |

No new compass-circuit connectomes exist (Perplexity check).

**Novelty that stands:**
- same-fly reconstruction comparison with parameter transfer;
- a preregistered drift theory confirmed on real reconstruction differences;
- bump loss as the main failure mode that wiring doesn't predict.

# 7. Outside reviews received

- **Biomni (3 Dec).** Proposed five levers. Status:
  - B as a transfer test: adopted.
  - Glomerulus averaging: done, negative.
  - Narrative fixes and claims table: done.
  - Two-mode classifier: only as a post-hoc description; it can't rescue H3.
  - Analytic ring: = A, failed.
- **NeuroOS reviews** (project docs; Phase 3 code review, mathematical review 3 Dec at `4acc80a`, research review and roadmap 4 Dec at `31a478b`). Key points are in §8.

**Rating:** about 8/10 with clean writing. Every main question now has a confirmatory answer, but there is no constructive remedy.

**To do:**
1. DONE: Addendum B (HB1 failed; see §5).
2. DONE: figures Fig 2–7 and S1–S8 in `new_study/figures_v3/` (f967be6), all checks matched. Fig 1A schematic still to draw by hand.
3. Zenodo note about the DRAFT label on the parent deposit (scripts 2bc747d). Add Nazifa as an author on the Addendum B record.
4. Write v3, then review it.
5. Contribution statement with Nazifa.
6. Submit to PLOS CB (ask about Research4Life).
7. arXiv v3.

**Deviations to report:**
- DRAFT label on the parent deposit.
- H2 clarification, made before data.
- Delegation of statistical decisions.
- Check 1 failure.
- A dropped by its rule.
- B revised after pilot 3 (decision #23).
- Decision #11 "cold beats warm" corrected by #25.
- The three Addendum B design issues.

---

# 8. For building software on this project (NeuroOS / ConnectomeTwin)

**What the reviews concluded** (see `NEUROOS_INDEPENDENT_RESEARCH_REVIEW_AND_ROADMAP.md`):
- The scientific value is in `chessfly/new_study`, not in the platform.
- The public `neuroos` repo holds only a LICENSE. Phases 4–5K (BioLab, ComparativeLab, ComputeLab, LabHub and others) are reported, not verified.
- The Phase 3 code review found 2 critical and 7 high issues, and the 46-case parity gate was never actually executed.
- **Recommended direction:** narrow and deep. Build a *reconstruction-uncertainty layer* that any connectome-constrained model can call, giving prediction intervals and a "reconstruction floor".
  - Core: NeuroTwin rate model, NeuroTrust, NeuroProof, NeuroExperiment, NeuroReproduce.
  - Freeze the rest.
- **Roadmap:** R0 (finish Paper 1; no NeuroOS work on the critical path) → R1 (public core with fixes, lockfiles, reference data with hashes, CI, container, Zenodo) → R2 (independent audit) → S1–S4 science → P2 methods paper.
- **Do not describe NeuroOS features in Paper 1.**

**Ground truth the software must reproduce (parity targets):**

| Quantity | Value | Source file |
|---|---|---|
| H1 pooled median r / slope (s = 0.02) | 0.842 / 0.892 | `results_v3/confirm_h1_h3_summary.txt` |
| H1 hemibrain r | 0.775 | same |
| H3 AUC (preregistered exclusions / all starts) | 0.675 / 0.707 | same; `h3_auc_reconciliation.csv` |
| H2 pooled ρ | 0.125 | H2 outputs (8089378) |
| Fix C rescue at 40 / 200 steps, noise 0.5 | 92/75/55% and 67/25/12% | `fixC_summary.csv` |
| Fix A detector / between-fly ratio | ≈62% | `fixA_*` |
| Glomerulus-averaged FlyWire detector distance | 0.109 → 0.114 | `glom_avg_distances.csv` |
| Fly D | 0.048 rad²/s [0.025, 0.087] | `gap4_*` |
| 20-step linear response | r 0.98, slope 1.01 | `drift_check1b.csv` |

**Reusable functions:**
- `drift_check1.load_wirings`, `drift_check1.settle_ring`
- `confirm_h1_h3.load_maps`, `confirm_h1_h3.target_in_source_order`
- `integration_pilot.py` and `integration_addendum_b.py` (training with checkpoint/resume)
- Model parameters: `results_v3/stage4d_params.npz`; networks: `hd_networks_all.zip`

**Engineering lessons already learned:**
- **Selector bug.** It picked diverged restarts. Always use `np.where(np.isfinite(v), v, np.inf).argmin`.
- **Pooling noise levels** inflated the seed spread (30/42 vs 11/42). Group by `["level"]`, not `.level`.
- **Visibility factors.** Use shared-region (Table 4) factors, not whole-dataset ones (which gave a 5× error).
- **Statistics.** Pair-level tests on overlapping wirings are pseudo-replication. Use unordered-pair or animal-level permutation.
- **Long runs.** Cloud CPU workers stop without warning. Checkpoint every 2k updates and verify that resume is bit-exact.
- **Moving from CPU to GPU** mid-study can change numbers. Pin the device per analysis.
- **Kaggle:** run everything in one cell. **Windows:** use `Expand-Archive`, not `unzip`.
- **Frozen confirmatory code is never edited.** New analyses go in new scripts labelled EXPLORATORY.

**Open scientific questions a tool could address** (research review S1–S4, all *proposed*):
- an error model separating reconstruction error from biological variability (left–right homolog pairs within one brain);
- decomposing BANC v626 → v888 changes into completeness growth vs true error;
- a multi-model benchmark (at least 2 model classes, at least 2 circuits, e.g. the Shiu et al. LIF model);
- ranking proofreading effort by value of information.
