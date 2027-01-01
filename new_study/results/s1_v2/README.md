# S1 v2 exploratory smoke — provenance

Stage 2 of S1_V2.md, frozen by design commit 99e70f8a3e46dacaf668c945a8e84f1694a4157d. Base c87d02a9b0edded1091816dd213339070b2c9e97. No full screen or confirmatory run.

- Reused the applicable primitives from PR #28 screens.py (head db040a87499800fc9e53080ab06d3d7899d8355e, file blob 5747e46ef9f3892966a0be3dde2c6824557f39aa) in screens_common.py; excluded the unrelated v1 runner, S2/S3 selection and training. PR #28 and its results are unchanged. Existing base scientific modules matched their GitHub blobs before the run.
- s1_v2.py implements the frozen changes and a resumable full grid. Single and composite schedules are frozen in S1_V2.md. Synthetic candidates retain the v1 source-normalized wiring construction. Both added features call the existing grid.distance on the pre-gain wiring. Centring uses all 25 scored candidates (5 in the smoke), including scored guard rejections, before selecting eligible training examples. Missing/nonfinite labels are not imputed. The leaky control is stored separately and never used for selection.
- After the successful smoke, the default estimator fit was wrapped in a temporary NumPy global RNG context using the existing RANDOM_STATE 11019, restored afterwards. This preserves all estimator parameters (including random_state=None) while allowing an infrastructure restart to reproduce the fit, including default early stopping for larger training tables. No hyperparameter changed. On the stored synthetic labels, a refit replay verified both real prediction arrays and separate leaky prediction arrays exactly, and matched the held-out summary. No candidate simulation, evaluation or selection was rerun. The final unit suites include the new RNG test.
- s1_v2_smoke.py uses CPU, model A seed 60 only, two real targets (fafb and mcns), five candidates, six shifts (including two composites and both held-out single families). The wiring calibration uses all seven targets' anatomy only. No seeds 40–49, no GPU/Kaggle/Eagle. The source was trained from scratch with the frozen model A settings (1500 steps, lr 0.03, bias -2), no target training.
- Archive SHA256: 85ea72cfc296eb12549be7c5258570708bb7f440dab888b3f8e52711251f7c65.
- Smoke source checkpoint SHA256: 8b807b6c9c5155b448f70cc2f0244f9213eab6e1f2a593a371b3b135e01d24c1. Checkpoint and raw scratch tables not committed; reproduce from the archive and fixed seed. Python 3.12.16, JAX 0.12.2, scikit-learn 1.10.0.
- The smoke is a reduced pipeline verification only. Its predictor is constant with the default leaf size; it does not test the frozen winner rule. Report undefined correlations, not zero. CPU/GPU estimates are linear planning proxies, not actual GPU measurements or guarantees.

From new_study/code, using the existing environment with scikit-learn installed:

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v duan_pilot.test_s1_v2
python -O -m unittest -v duan_pilot.test_s1_v2
python -O -m duan_pilot.s1_v2_smoke --out /path/to/fresh/smoke --summary ../results/s1_v2/smoke_summary.txt
```

The smoke summary, commands and complete outputs are attached to draft PR #30. Launcher kaggle_grids.launch_s1_v2("S1V2_A", code, base) is written, not executed; it uses the existing 5 h 25 min CPU session budget and s1_v2 output root, with the frozen design, source/synthetic, predictor fit, real and collect phases.

AI-use disclosure: MD Ali Ashraf Yad specified and approved the design and constraints. ChatGPT implemented and tested the new modules, reused the listed PR #28 primitives, prepared the launcher without executing it, ran the CPU smoke and recorded the results and limitations. No earlier experiment files were edited.
