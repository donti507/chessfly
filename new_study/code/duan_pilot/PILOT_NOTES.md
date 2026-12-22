# Duan-style pilot (rebuild, NOT the authors' code) — 2026-12-22
Model: sigmoid rate net, W = w0(1+Z[type,type]) sgn C, 6 types (EPG, Delta7, PEG, PEN_a, PEN_b, ER), 49 params.
Task: hold a cued bump (no velocity; GLNO/ExR not in extracted data). Trained on hemibrain, 1500 Adam steps, 3 seeds.
Eval: 32 cue angles, hold 380 steps (2x training). Signal lost = bump strength R < 0.5x own median, or mean EPG act <0.01 or >0.95.
Drift = |end heading - cue|, survivors only.
Results (seeds 0/1/2): own hemibrain loss 0/0/0, drift median 7.1/8.0/11.0 deg
  FAFB swap no refit: loss 0/0/0, drift median 7.8/10.1/11.2 deg
  hemibrain 10% synapse drop: loss 0/0/3%, drift 14.5/11.4/22.1 deg
  within-type shuffle (positive control): loss 100/84/100%
Files: pilot.py, stage1.py, swap.py, shuffle_ctrl.py, swap_results.json, p_hemibrain_s*.pkl
