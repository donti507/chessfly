# PRINCIPLE v1, fixed before results

Base: PR #13, b1bd69f. CPU, seeds 10–19, fixed before examining outcomes.
Use [the confirmation settings](CONFIRMATION.md) for A, B, C and Ceq
(C with 3,000 steps, initial rate .01, bias +.5 and relative floor).
Keep v3 scoring, settle 50, 200 scored steps and 32 evaluation headings.
Report eligibility separately for each fitted model. Never assign failed
fits an intact rate of zero.

## P1 — coarse-graining

Use each confirmation source.npz when supplied. Otherwise train with the
same hemibrain initialization, batches, optimizer and schedule and log the
fallback. Compare original, coarse_8 and coarse_16 to that fit's original
hemibrain control. Keep the EPG anchors, infer other angles with
positions.anchored_angles as in the transplant map, and give ER one bin.
Use equal circular bins from zero modulo 2π. Independently for each
post × pre type/angle block, average the fitted signed weights over all
entries including zeros and the diagonal. Broadcast the mean to the full
block. Keep every neuron's identity, angle, cue and readout unchanged.

Measure wiring once per confirmation target, before fitting. Use the
existing grid.distance on normalized anatomy C for type-level distance.
For neuron distance let p map target neurons to hemibrain via the existing
transplant alignment. Use ||C_target − C_hemi[p,p]||_F / ||C_hemi[p,p]||_F
with the Cartesian index product, retaining repeats on both axes. Report
map size, distinct sources and failed alignments. These are anatomical
distances independent of model and seed.

## P2 — multi-connectome training

For each A, C and Ceq seed, hold out each of fafb, mcns and banc in turn.
Initialize a fresh shared parameter set for each fold. Feed the same seeded
heading batch in each training fly's own angle frame. Differentiate the
unweighted mean of the three native training losses (hemibrain and the two
other flies) before gradient clipping and the usual Adam step. Use no
held-out data in the objective or initialization. Evaluate MCT directly on
the held-out wiring, using its alignment for scoring only. Determine MCT
eligibility from this fold's own hemibrain control.

Compare with hemibrain-only no_refit and HTTA-6-meanstd from confirmation
on the same seed and target, using their original hemibrain eligibility.
Retain recorded failures. Recompute missing comparisons with PR #13's
methods. No refit or adaptation of MCT. Report eligible denominators
alongside pooled percentages because they can differ across fits.

## Kaggle execution

Attach this branch including new_study/networks/hd_networks_all.zip.
Optionally attach the unzipped confirmation output directories named
htta_v11_H3 and htta_v11_H4. The [two notebook cells](principle.ipynb)
look in /kaggle/working first and then under /kaggle/input. For renamed
folders pass confirmation=[Path(...), Path(...)] to launch_principle.
Keep the original model/seed/source.npz structure. A per_seed.csv alone
can supply comparison summaries. Attach results.csv or individual fit
directories for per-start comparisons too. Invalid cached fits are reported
as failures. Missing fits trigger the specified fallback.

Use a CPU session with four available cores. Each cell starts up to four
pinned workers. A 5 h 50 min budget includes freeze, run and collection.
This is a cutoff, not a measured runtime. If interrupted, retain the
principle_v1_P1 or principle_v1_P2 folder and rerun with the same inputs.
Source and MCT training checkpoint every 250 steps, HTTA every 50.
Complete condition summaries and recorded training failures are reused.

Each folder has protocol.json, per_seed.csv, failures.csv, summary.csv
and summary_<condition>.csv. P1 expects 120 seed-condition rows, P2 270.
The origin column records reuse or retraining. start_rows records available
start-level detail in results.csv. Missing rates are blank. P1 also saves
wiring_distances.csv for the seven targets, including alignment errors.
Workers retain alignment.json. MCT fold folders hold the shared parameters
and settled own states. Run static tests from new_study/code with
`python -B -O -m unittest duan_pilot.test_principle`.
