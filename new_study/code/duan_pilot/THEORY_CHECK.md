# B5 — critical-mode theory check

**Exploratory, post-confirmation.** Seeds 20–29 (models A and C) have already been seen in the HTTA-search confirmation. B5 uses only the saved hemibrain source parameters and the 32 saved evaluation-cue states. No retraining, selection, target evaluation, or modification of confirmation outputs. B4 and X6 are separate exploratory analyses; see POST_CONFIRMATION.md.

## Reproduce

From `new_study/code`, with the original network ZIP and an existing amended `search_confirm` output root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
python -O -m duan_pilot.theory_check --part TH_A --phase freeze --confirmation /path/search_confirm --out /path/post_confirmation
python -O -m duan_pilot.theory_check --part TH_A --phase run --confirmation /path/search_confirm --out /path/post_confirmation
python -O -m duan_pilot.theory_check --part TH_A --phase collect --confirmation /path/search_confirm --out /path/post_confirmation
```

Repeat with TH_C. Kaggle preparation only: `launch_post_confirmation("TH_A", code, base, confirmation=Path("/path/search_confirm"))` from `duan_pilot.kaggle_grids`; TH_C likewise. The existing launcher divides seeds among CPU workers and stops after 5 h 25 min. Use the same output root to resume. Each completed state is skipped; collection includes both parts and reports pending states. Missing checkpoints remain pending. A mismatched checkpoint fails loudly; no source is trained or rewritten.

The part-specific design JSON freezes settings, cues, tolerances, distortion seed rule, code hash and confirmation marker. Commands are recorded per worker, and per-seed source checkpoint hashes prevent silent changes on resume. Outputs are labelled with the exploratory label.

## Mathematics and limitations

- W is signed post-by-pre; no-adaptation G=I. J is the continuous-time Jacobian, not the Euler transition matrix. The saved 50-step state may not be a fixed point: report its critical eigenvalue, heading overlap and residual. For equilibrium differentiation refine using Newton on F(r)=-r+phi(Mr+b), with Jacobian -I+DM, float64, absolute residual 1e-10, at most 50 iterations. Each step uses the bordered phase system with the saved heading tangent (not the left eigenvector u); when the tangent is zero, use ordinary Newton. Only the full F residual establishes convergence. Fall back to the original no-cue Euler dynamics (dt=0.1, 5,000 updates) from the starting state if Newton fails, including for every perturbed equilibrium. Record Newton/Euler/failed. Report displacement and mode overlap; nonconvergent states have no valid FD comparison. These new numerical diagnostic settings do not change the original scoring.
- Heading tangent uses periodic central differences across the 32 saved cues. Use normalized right eigenvectors and conjugate-transposed left eigenvectors for complex modes. Perturbed eigenvalues are tracked by right-vector overlap, not by proximity to zero. Modes with eigenvalue separation <=1e-7 or overlap below 0.5 are flagged. The saved critical eigenvalue is the largest real part, with imaginary part breaking an exact tie.
- For each row log-gain derivative, solve J dr = -D H r/tau. For a relative smallest singular value <=1e-8, use a bordered least-squares system with the heading tangent imposing a phase constraint; report original equation residual. An inconsistent derivative is not used for FD comparisons. Include the moving-point dD term and report the fixed-point-only derivative without it. Relative errors use complex magnitude with a denominator floor 1e-12.
- Capped ReLU boundary states (within 1e-7 of 0 or the cap) are flagged and excluded; perturbations crossing an active-set boundary are also excluded. Failed comparisons retain their rows/status. Nonconvergent baseline derivatives are diagnostic only.
- Row distortions use PCG64 seeded by [11019, seed, model index] (A=0, C=1); one sign vector is fixed across all cues and epsilons. As an algebraic sanity check, not experimental evidence, exact log compensation restores W and therefore its eigenvalue at the same state (check absolute error <=1e-10*max(1, |lambda|)). For first-order prediction stack the real and imaginary sensitivities and distortion derivatives from all valid cues, solve S l = -c by minimum-norm least squares (rcond=1e-8), and report rank, condition, residual and distance from exact gains and their row-space projection. One eigenvalue cannot generally identify six gains; even 32 cues can be rank deficient. This is a local spectral check, not proof of recovery of every gain or bump performance.

## Outputs

`theory_check.csv`: one row per model/seed/state/type/h with real and imaginary analytic/FD derivatives, errors, boundary flags and status; `fd_h` is the derivative and `h` is the step. `distortion.csv`: per-state exact restoration errors and sensitivities; `compensation.csv`: seed-level rank and least-squares predictions. `cost.csv`: wall seconds, recurrent activation evaluations in settling and saved residual checks, eigendecompositions, and zero backward evaluations (no autodiff); failed states with unknown counts use NaN. `pending.csv`: uncompleted states. `summary.txt`: aggregate summary with per-model Newton/Euler/failed fractions and valid FD counts. These are generated only when explicitly run.

## Tests and provenance

The symmetric 192-neuron cosine sigmoid ring has slope D=d0/(1+a) set via uniform bias, cosine weight scale (1+b), and exactly degenerate heading Fourier modes. The test uses a fixed cosine mode because both perturbations preserve symmetry: lambda=(1+b)/(1+a)-1, derivatives -1 and +1, with the a derivative zero without dD. A separate nonuniform 192-neuron cosine sigmoid bump checks bordered Newton convergence in fewer than 20 iterations. Additional synthetic tests cover nondegenerate central FD convergence, row scaling and rank deficiency, ReLU boundaries, checkpoint resume and launcher wiring.

MD Ali Ashraf Yad specified the experiment and coding standards. ChatGPT implemented and tested `theory_check.py`, `test_theory_check.py`, this README and the B5 launcher addition in `kaggle_grids.py`. Existing repository authorship and AI-use disclosures are unchanged. No research checkpoints or Kaggle runs were executed.
