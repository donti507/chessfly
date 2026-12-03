# Preregistration v2, Addendum B: transfer of turn-integrating networks

**Status:** written 3 Dec 2026, before any B network was trained on more than `mcns`/`fafb` (pilots 1–3) and before any transfer of an integration-trained network was evaluated. Parent preregistration: doi:10.5281/zenodo.24757568.

**Why this addendum exists (protocol revision, logged as decision #23).** Pilot 3 was declared the final B pilot and missed its pass rule by a narrow margin: `mcns` seed 1 reached gain 0.963 and error 7.4°, but its running-best validation error was still improving by 5.4% over the last 8,000 updates (cutoff 5%). The other complete fit passed (gain 0.966, 4.7%). The cause is a short training budget, not a failure of the task. We therefore revise the pilot protocol **before any confirmatory data exist**, and combine the last pilot with the confirmatory run. The 5% flatness cutoff is **not** relaxed. This revision is reported as a deviation.

## 1. Networks

- **Model:** the same as `code/integration_pilot.py`, with lateralised angular-velocity input to PEN, OU turn sequences, and the same training noise as pilots 1–3.
- **Wirings (5):** `mcns`, `hemibrain`, `fafb`, `fafb_buhmann`, `banc`. These are all four flies plus one detector variant of the same fly.
- **Seeds:** 0 and 1, giving 10 fits.
- **Training:** 60,000 updates, cosine learning-rate decay to 10% of start, gradient-norm clipping at 1.0, and a saved best checkpoint by validation OU error. Checkpoints are saved every 2,000 updates so a crash can be resumed.
- **Comparator:** existing Stage 4d hold-trained networks on the same 5 wirings, seeds 0 and 1, at the same training noise level. None are retrained.

## 2. Gate (own wiring; checked before any transfer is run)

A fit **qualifies** if both hold:
- held-out integration gain ≥ 0.90;
- running-best validation error improves by less than 5% over the last 10,000 updates.

**The gate passes** if at least 8 of 10 fits qualify, with at least one qualifying fit per wiring.

If the gate fails, no transfer test is run. B is reported as an exploratory negative, and this is final.

## 3. Confirmatory test (run only if the gate passes)

**Transfer protocol.** Each network is transplanted zero-shot (no refitting) to the other 4 wirings, exactly as in the Fix C `zeroshot` protocol: same cell-type gain mapping, 5-step cue into ER, then no input. That gives 20 ordered source→target pairs per network type. Within each pair, errors are first averaged over seeds.

**Primary outcome.** Hold error (heading error) at 200 steps after cue offset, with no velocity input. Both network types can perform this task.

**HB1 (primary): integration-trained networks transfer better than hold-trained networks.**
- For each ordered pair: d = median error(hold-trained) − median error(integration-trained).
- Ordered pairs A→B and B→A are averaged into one value per unordered pair, giving 10 values.
- Test: one-sided exact sign-flip permutation over the 10 unordered pairs (as in Fix B), α = 0.05.
- **Pass** if p < 0.05 **and** the median d ≥ 10°.

**HB2 (secondary): turning still works after transfer.**
- For each ordered pair: integration gain and 80-step OU error of the transferred integration-trained networks.
- Report the fraction of pairs with transferred gain ≥ 0.80, split by within-fly vs between-fly pairs. Descriptive only; no test.

**Exploratory, labelled as such:**
- Comparison with Stage 4d networks trained at noise 0.5.
- Drift-theory (H1 method) predictions for the integration-trained networks.

## 4. Analysis rules

- Fit qualification and transfer outcomes are computed only by the committed script. No fit is excluded after training. A crashed fit is resumed from its last checkpoint and not restarted with a new seed.
- If a transferred network produces NaN or diverges, its error is set to 180° (worst case) and it is kept in the test.
- Every outcome is reported: gate, HB1 and HB2, whether they pass or fail.

## 5. Deviations already known

- Pilot 3 had been called "final". This addendum revises the protocol before any confirmatory data exist, for the reason given above.
- Integration was registered in v2 but not run; this addendum is that test.
