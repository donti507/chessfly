import sys, glob, pickle, json, numpy as np, jax.numpy as jnp
from pilot import *

def drop(net, frac, seed):
    rng = np.random.default_rng(seed); C = np.array(net["C"])
    C = C * (rng.random(C.shape) > frac); n = dict(net); n["C"] = jnp.array(C); return n

def summarise(e, R_ref):
    lost = (e["R_end"] < 0.5 * R_ref) | (e["act_end"] < 0.01) | (e["act_end"] > 0.95)
    d = np.abs(e["drift_deg"][~lost])
    return dict(loss_frac=float(lost.mean()),
                drift_med_deg=float(np.median(d)) if len(d) else None,
                drift_p90_deg=float(np.percentile(d, 90)) if len(d) else None,
                signed_drift_mean_deg=float(np.degrees(np.angle(np.mean(np.exp(1j*np.radians(e["drift_deg"][~lost])))))) if len(d) else None,
                R_end_med=float(np.median(e["R_end"])), act_med=float(np.median(e["act_end"])))

hb, fa = load("hemibrain"), load("fafb")
if __name__ != "__main__": pass
if __name__ == "__main__":
    out = []
    for f in sorted(glob.glob("p_hemibrain_s*.pkl")):
        p = jax.tree.map(jnp.array, pickle.load(open(f, "rb")))
        own = evaluate(p, hb); R_ref = float(np.median(own["R_end"]))
        rows = {"own_hemibrain": summarise(own, R_ref),
                "control_hemibrain_drop10pct": summarise(evaluate(p, drop(hb, 0.10, 1)), R_ref),
                "swap_fafb_no_refit": summarise(evaluate(p, fa), R_ref)}
        for k, v in rows.items(): print(f, k, v); out.append(dict(params=f, condition=k, **v))
    json.dump(out, open("swap_results.json", "w"), indent=1)
