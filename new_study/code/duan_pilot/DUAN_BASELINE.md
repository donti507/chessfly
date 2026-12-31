# Duan-derived HOLD adaptation — EXPLORATORY, post-confirmation

Seeds 20–29 have already been observed. This is a new descriptive baseline,
not an independent confirmation or a replication of the authors' full task.

## Source objective

Duan, Dong & Fiete, *From Synapses to Dynamics*, NeurIPS 2025,
[conference paper](https://papers.nips.cc/paper_files/paper/2025/file/ba5c33f0d4fd94bb522d83d255377717-Paper-Conference.pdf#page=5),
§4.2, pp. 5–6; [bioRxiv v1](https://doi.org/10.1101/2025.05.26.655406),
§4.2, p. 5. Individual terms are displayed without numbers; only the total
is numbered (3). Below is the conference version (v1's linearity expression
does not subtract the mean). Let x be all neural rates, θ the EPG
rate-weighted vector direction, δθ=(θ(t)−θ(t−1))/Δt, u the imposed
angular velocity, U its maximum, and C the synapse counts (post × pre).
Z_AB is the fractional gain adjustment for a type pair in Eq. (2).

| Term (§4.2) | Formula | Inputs | Weight in Eq. (3) |
|---|---|---|---|
| Linear consistency | (1/T)(1/2U) Σ_t Σ_{u≠0} (δθ(t)/abs(u)−μ)^2, μ=(1/T)(1/2U) Σ_t Σ_{u≠0} δθ(t)/abs(u) | EPG rates and nonzero u | β1 |
| Minimum speed | −(1/T)(1/2U) Σ_t Σ_{u≠0} δθ(t)^2 | EPG rates and nonzero u | β2 |
| Entropy | −(1/T) Σ_t Σ_j p_j(t) log p_j(t), p=softmax(x) over all neurons | all rates | β3 |
| L1 | Σ_ij abs(Z_AB) C_ij | gains and connectome | β4 |
| L2 | Σ_ij (Z_AB C_ij)^2 | gains and connectome | β5 |
| Stability | (1/T) Σ_t δθ(t)^2 1(u=0) | EPG rates, zero u | **not listed** |

Eq. (3): β1 L_linearity + β2 L_speed + β3 L_entropy + β4 L_L1 +
β5 L_L2. The paper defines stability separately but omits it from the
printed total; no numeric β values are stated in §4.2 or Appendix A.4.
Do not infer a hidden weight. Entropy is positive Shannon entropy;
minimizing it favors concentration, despite the broader prose.
The paper does not specify a population-vector length or explicit
single-peak loss, nor a separate rate-scale penalty (its activity scale
parameter is part of the dynamics, not an objective term).

## Fixed adaptation objective (decisions made before these baseline runs)

- Omit linearity and minimum speed: no GLNO or velocity input in our HOLD model.
- Retain zero-input stability: mean squared circular successive EPG phase
  change divided by DT² over the entire cue-free interval, starting from
  the last cue-on state; average over the 16 adaptation trials.
- Add the requested self-consistency anchor: mean squared wrapped distance
  to each trial's own decoded heading at cue offset (not the stimulus angle).
  This is an explicit HOLD-specific extension of the paper's local stability term.
- Retain entropy on all neurons' raw rates, averaged over the cue-free
  interval and trials, divided by log(N) for scale across targets.
- Adapt paper L1/L2 to six postsynaptic log-gains l: Z=exp(l[tid_i])−1,
  relative to the frozen transferred model, not to its original untrained
  block gains. Use target-only C; normalize L1 by ΣC and L2 by ΣC²
  to avoid target-size dependence.
- No explicit new bump-shape or activity-scale term; identical HTTA guards
  (including the unadapted *target* EPG norm) are retained.
- Total = stability + anchor + normalized entropy + 0.01 normalized L1 +
  0.01 normalized L2. These are fixed exploratory design weights, **not**
  reported Duan hyperparameters. No tuning on evaluation results.
- Use the existing Euler simulator and cue initialization, not the paper's
  single active neuron, velocity trials or ODE solver. Include the settling
  interval in stability/entropy to measure retention from cue offset;
  v3 scoring and the HTTA guards retain their original windows.
  At exactly zero resultant, the numerical decoder returns zero with zero
  gradient; the unchanged amplitude guards do not guarantee a meaningful
  heading for a flat or multi-peak profile. V3 scoring tests these failures.

No labels, source activity moments, source evaluation controls, or evaluation
cues enter adaptation. Frozen trained parameters and target wiring are
inputs, and the 16 alignment-adjusted adaptation cues initialize the state.
The held-out v3 evaluation remains unchanged and is separate from fitting.

Both optimizers use the HTTA-search candidate RNG or HTTA-Adam-matched
zero-start 200-update clipped Adam, 1.5*tanh(u), same selection/fallback.
The final Adam iterate also receives a forward-only check (201 forwards,
200 backwards if uninterrupted). One target guard-preparation forward
per method is counted separately and included in fit_seconds.
Report full rejection indices, optimizer faults and fallback, and paired
whole-seed bootstrap contrasts against saved no_refit, HTTA-search and
HTTA-Adam-matched (equal model weight; 2000 draws, seed 11019).
No hypotheses or success flags.

## Run (after review only)

Use DUAN_A / DUAN_C in duan_baseline.ipynb; attach the existing
search_confirm root including checkpoints and saved controls. Each part
has a 5h25m limit; rerun with the same output directory to resume completed
fits/evaluations. No training. Outputs live in a separate duan_baseline root.
AI provenance: this document, baseline module, runner, tests and notebook
were authored with ChatGPT under MD Ali Ashraf Yad's instructions.
