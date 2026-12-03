# new_study: code, results and figures for the paper

Preregistration: [doi:10.5281/zenodo.23382486](https://doi.org/10.5281/zenodo.23382486). Exploratory analyses and deviations are listed in the paper (Methods, Supplement S6).

## Pipeline

| Step | Scripts (`code/`) | Runs on | Output |
| --- | --- | --- | --- |
| 1. Fly imaging data | `dandi_inventory.py`, `dandi_extract.py`, `dandi_trials.py`, `drift_lib.py`, `drift_final.py` | Colab CPU, then local | `results/drift_*.csv`, `results/fly_data/` |
| 2. Connectomes | `build_subnetworks.py` (Codex downloads), `pull_hemibrain.py` (neuPrint), `build_variants.py` (same-fly variants) | local / Colab | `networks/hd_networks_all.zip` |
| 3. Positions, maps, distances | `positions.py`, `transplant_maps.py`, `wiring_maps.py`, `distance_decomposition.py`, `alt_metrics.py` | local CPU | `results/difference_decomposition.csv`, `results/alt_metrics_robustness.csv`, `results/validation_*.csv` |
| 4. Pilot | `pilot_stage3.py` (GPU), `mechanism.py` (CPU) | Colab T4 | `results/pilot_*.csv` |
| 5. Transplants | `stage4_transplant.py`, `stage4b_robust.py`, `stage4c_noise_sweep.py`, `stage4d_final.py` | Colab / Kaggle T4 | `results/stage4*_results.csv`, `results/stage4d_transplants.csv` |
| 6. Analyses | `sim_np.py`, `gain_rescue.py`, `h4_all.py` | local CPU | `results/h4_stage4.csv`, `results/gain_rescue.csv`, `results/stats_table.csv` |
| 7. Figures | `make_final_figures.py` | local CPU | `figures/fig1-6` |

## Networks

`networks/hd_networks_all.zip` holds all nine wiring versions (`networks/<version>/subnetwork_adjacency.npz`, `subnetwork_neurons.csv`, `subnetwork_nt.csv`) plus the cross-fly neuron maps (`transplant_maps.npz`):

| Version | Source |
| --- | --- |
| `mcns` | male CNS v1.0, FlyWire Codex (filtered) |
| `mcns_neuprint` | male CNS v1.0, neuPrint |
| `mcns_v09` | male CNS v0.9, Codex |
| `hemibrain` | hemibrain v1.2.1, neuPrint |
| `fafb` | FlyWire FAFB v783, Princeton synapses, Codex filtered |
| `fafb_unfiltered` | FAFB v783, Codex unfiltered file |
| `fafb_buhmann` | FAFB v783, Buhmann synapses |
| `banc` | BANC v888, Codex |
| `banc_v626` | BANC v626, Codex |

All versions: cell types EPG, PEG, PEN, Delta7, ER1-6; at least 3 synapses per neuron pair after summing over neuropils; signs by cell type.

## Running GPU scripts

```bash
unzip -oq networks/hd_networks_all.zip      # creates networks/<version>/
python code/stage4d_final.py --smoke        # 1-2 minute check (prints "device cuda")
python code/stage4d_final.py                # full run
```

Trained-parameter files (`*.npz`) are not committed; rerun the scripts to regenerate them.

## v3 fixes (work in progress)

Checks of the v2 results. New code is in `code/fix*.py`; all outputs go to `results_v3/`. Nothing in `results/` is changed. Numbers are not final.

| Script | Checks | Runs on | Output |
| --- | --- | --- | --- |
| `fixA_depth_matched_distances.py` | Distances after thinning every version to the same synapse count (binomial thinning, one threshold ≥5, noise floor subtracted) | CPU, ~10 s | `results_v3/fixA_depth_matched.csv`, `results_v3/fixA_floors.csv` |
| `fixB_dependence_aware_stats.py` | v2 exploratory statistics re-tested with unordered-pair and fly-level permutation, jackknife, cluster bootstrap | CPU, ~40 s | `results_v3/fixB_stats.csv` |
| `fixC_refit_protocols.py` | Cell-type refit under five protocols (zero-shot, v2 original, longer, random restarts, cold start) on the 42 Stage 4d networks | GPU, hours | `results_v3/fixC_*.csv` |
| `gap3_celltype_counts.py` | Directed pathway counts as stored and at ≥5 synapses, plus raw and detection-corrected ratios to male CNS v1.0 | CPU | `results_v3/gap3_celltype_counts.csv`, `results_v3/gap3_pathway_ratios.csv`, `results_v3/gap3_ratios_heatmap.png`, `results_v3/gap3_corrected_ratios_heatmap.png` |
| `drift_check1.py` | Tangent-mode predictions and direct simulations of drift under small cell-type gain perturbations | CPU | `results_v3/drift_check1.csv`, `results_v3/drift_check1_example.png` |
| `drift_check1b.py` | **EXPLORATORY** baseline-subtracted drift on clean networks using one-mode, full-linear, and slow-subspace predictions | CPU | `results_v3/drift_check1b.csv`, `results_v3/drift_check1b_example.png` |
| `drift_check1c.py` | **EXPLORATORY** periodic drift integration and bump-loss AUCs using the check 1b trajectories | CPU | `results_v3/drift_check1c.csv` |
| `h2_diagnosis.py` | **EXPLORATORY** post-hoc diagnosis of failed H2 using transplant scaling, bump loss versus intact drift, and intrinsic drift on refitted rings | CPU | `results_v3/h2diag_*.csv`, `results_v3/h2diag_linearity.png` |
| `coarse_ring_pilot.py` | **EXPLORATORY PILOT** connectome-derived 32-unit EPG–Delta7 rings with four fitted block gains, cue and bias, and a cross-version drift check | CPU | `results_v3/coarse_ring_pilot_fits.csv`, `results_v3/coarse_ring_pilot_drift.csv` |

Shared-region ratios from Scheffer (2025, Table 4) replaced the whole-dataset visibility factors because the hemibrain is a partial brain. [Scheffer (2025)](https://doi.org/10.1101/2025.10.16.682869)

`results_v3/stage4d_params.npz` holds the trained Stage 4d networks that Fix C needs (committed as an exception to the `*.npz` rule).

```bash
unzip -oq networks/hd_networks_all.zip -d .
python code/fixA_depth_matched_distances.py --reps 20 --thresh 5
python code/fixB_dependence_aware_stats.py
python code/fixC_refit_protocols.py --smoke                      # ~1 min check
python code/fixC_refit_protocols.py --level 0.0 --out results_v3/fixC_L0.csv
python code/fixC_refit_protocols.py --level 0.5 --out results_v3/fixC_L05.csv
python code/gap3_celltype_counts.py
OPENBLAS_NUM_THREADS=1 python code/drift_check1.py
OPENBLAS_NUM_THREADS=1 python code/drift_check1b.py  # EXPLORATORY
OPENBLAS_NUM_THREADS=1 python code/drift_check1c.py  # EXPLORATORY
```

Found so far: the Codex-filtered male CNS and FlyWire networks have no connection below 5 synapses, while the other versions go down to 3 (the v2 text says ≥3 for all).

**Preregistration v2** deposited 2 Dec 2026: doi:10.5281/zenodo.24757568 (file labelled DRAFT; content as registered). Confirmatory scripts commit: 2bc747d (pushed before the deposit, not run before it).
