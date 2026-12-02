"""fixA_depth_matched_distances.py -- Fix A: is the wiring-map distance confounded with synapse depth?

Each version has a different total synapse count in the compass circuit (BANC ~142k vs male CNS ~538k).
Fewer synapses = noisier angular profiles = larger distances, even with identical biology.

Method (binomial thinning):
  1. For a target depth N (default: the smallest version total), thin every version's synapse counts
     independently with p = N / total (each synapse kept with prob p).
  2. Apply ONE common threshold to all versions (THRESH, default 5; the Codex-filtered male CNS and
     FlyWire networks already have no connection below 5).
  3. Recompute positions, maps and all 12 paper distances. Repeat R times.
  4. Noise floor at that depth: distance between two independent thinnings of the SAME version.
  5. Excess distance = pair distance - mean(floor of the two versions).

Run from new_study/ :  python code/fixA_depth_matched_distances.py --reps 20 --thresh 5
Outputs: results_v3/fixA_depth_matched.csv, results_v3/fixA_floors.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from positions import load
from wiring_maps import positions, maps, type_shares, map_distance

VERSIONS = ["mcns", "mcns_neuprint", "mcns_v09", "hemibrain", "fafb", "fafb_unfiltered",
            "fafb_buhmann", "banc", "banc_v626"]
PAIRS = [("filtering", "mcns", "mcns_neuprint"), ("filtering", "fafb", "fafb_unfiltered"),
         ("proofreading", "mcns_v09", "mcns"), ("proofreading", "banc_v626", "banc"),
         ("synapse detector", "fafb", "fafb_buhmann"), ("synapse detector", "fafb_unfiltered", "fafb_buhmann"),
         ("between flies", "mcns", "hemibrain"), ("between flies", "hemibrain", "fafb"),
         ("between flies", "fafb", "banc"), ("between flies", "mcns", "fafb"),
         ("between flies", "hemibrain", "banc"), ("between flies", "mcns", "banc")]

def features(n, A):
    g, ang = positions(n, A)
    return dict(A=A, g=g, ang=ang, shares=type_shares(A, g))

def thin(A, p, thresh, rng):
    B = rng.binomial(A.astype(np.int64), p).astype(float)
    B[B < thresh] = 0.0
    return B

def orient(f, ref):
    c = [maps(f["A"], f["g"], f["ang"], r) for r in (False, True)]
    return min(c, key=lambda m: map_distance(ref["maps"], m, ref["shares"], f["shares"]))

def one_rep(raw, depth, thresh, rng):
    F = {}
    for v, (n, A) in raw.items():
        F[v] = features(n, thin(A, min(1.0, depth / A.sum()), thresh, rng))
    F["mcns"]["maps"] = maps(F["mcns"]["A"], F["mcns"]["g"], F["mcns"]["ang"])
    for v in VERSIONS:
        if v != "mcns": F[v]["maps"] = orient(F[v], F["mcns"])
    return F

def D(F, G, a, b):
    return map_distance(F[a]["maps"], G[b]["maps"], F[a]["shares"], G[b]["shares"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--thresh", type=float, default=5)
    ap.add_argument("--depth", type=float, default=None, help="target synapses; default = min total")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    raw = {v: load(v) for v in VERSIONS}
    depth = a.depth or min(A.sum() for _, A in raw.values())
    print(f"target depth = {depth:,.0f} synapses, threshold >= {a.thresh}, reps = {a.reps}")
    rows, floors = [], []
    for r in range(a.reps):
        F1, F2 = one_rep(raw, depth, a.thresh, rng), one_rep(raw, depth, a.thresh, rng)
        for v in VERSIONS:
            floors.append((r, v, D(F1, F2, v, v)))
        for src, x, y in PAIRS:
            rows.append((r, src, x, y, D(F1, F1, x, y)))
    os.makedirs("results_v3", exist_ok=True)
    fl = pd.DataFrame(floors, columns=["rep", "version", "floor"])
    fl.to_csv("results_v3/fixA_floors.csv", index=False)
    fm = fl.groupby("version").floor.mean()
    d = pd.DataFrame(rows, columns=["rep", "source", "a", "b", "dist"])
    d["excess"] = d.dist - 0.5 * (d.a.map(fm) + d.b.map(fm))
    s = d.groupby(["source", "a", "b"], sort=False).agg(
        dist_mean=("dist", "mean"), dist_lo=("dist", lambda x: x.quantile(.025)), dist_hi=("dist", lambda x: x.quantile(.975)),
        excess_mean=("excess", "mean"), excess_lo=("excess", lambda x: x.quantile(.025)), excess_hi=("excess", lambda x: x.quantile(.975))).reset_index()
    s.to_csv("results_v3/fixA_depth_matched.csv", index=False)
    print("\nnoise floor per version at matched depth:\n", fm.round(3).to_string())
    print("\n", s.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
