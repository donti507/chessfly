"""fixC_analysis.py -- summarise Fix C (refit protocols).

Rescued = test error over 40 steps < 30 deg (the v2 definition).
Diverged runs (NaN) count as NOT rescued (conservative).
'best_warm' / 'best_all': for each network x target, the protocol with the lowest VALIDATION error
is chosen (no test leakage), and its test error reported. This also sidesteps a selection bug in
fixC_refit_protocols.py (argmin over restarts returned a NaN restart when any restart diverged).

Run from new_study/:  python code/fixC_analysis.py
Outputs: results_v3/fixC_summary.csv, results_v3/fixC_paired.csv
"""
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

c = pd.concat([pd.read_csv("results_v3/fixC_L0.csv"), pd.read_csv("results_v3/fixC_L05.csv")])
p = pd.read_csv("results/stage4d_transplants.csv")
cat = p[(p.own == False) & (p.condition == "clean")][["source", "target", "category"]].drop_duplicates()
c = c.merge(cat, on=["source", "target"], how="left")
key = ["source", "target", "seed", "level"]

def best(sub, protos, name):
    s = sub[sub.protocol.isin(protos)].dropna(subset=["val"])
    b = s.loc[s.groupby(key).val.idxmin()].copy()
    b["protocol"] = name
    return b

c = pd.concat([c, best(c, ["orig", "long", "restart"], "best_warm"), best(c, ["orig", "long", "restart", "cold"], "best_all")])
order = ["zeroshot", "orig", "long", "restart", "cold", "best_warm", "best_all"]

rows = []
for (lv, ct, pr), g in c.groupby(["level", "category", "protocol"]):
    n = g.groupby(key).ngroups
    rows.append(dict(level=lv, category=ct, protocol=pr, n=n, median_deg=g.test40.median(),
                     rescued_pct=100 * (g.test40 < 30).sum() / n, diverged=int(g.test40.isna().sum())))
s = pd.DataFrame(rows)
s["protocol"] = pd.Categorical(s.protocol, order)
s = s.sort_values(["level", "category", "protocol"])
s.to_csv("results_v3/fixC_summary.csv", index=False)
pd.set_option("display.width", 200)
print(s.round(1).to_string(index=False))

# paired: best_warm vs orig, per category (network x target units; same networks)
w = c.pivot_table(index=key + ["category"], columns="protocol", values="test40").reset_index()
out = []
for (lv, ct), g in w.groupby(["level", "category"]):
    for a in ["best_warm", "best_all", "cold"]:
        d = (g["orig"] - g[a]).dropna()
        pv = wilcoxon(d).pvalue if len(d) > 5 and (d != 0).any() else np.nan
        out.append(dict(level=lv, category=ct, compare=f"orig - {a}", n=len(d), median_gain_deg=d.median(), p=pv))
po = pd.DataFrame(out); po.to_csv("results_v3/fixC_paired.csv", index=False)
print("\nimprovement over the v2 protocol (positive = lower error):")
print(po.round(3).to_string(index=False))

# seed spread under the best protocol
for pr in ["orig", "best_all"]:
    g = c[c.protocol == pr].groupby(["level", "source", "target"]).test40.agg(lambda x: x.max() - x.min())
    print(f"\n{pr}: pairs with seed spread > 40 deg: level 0 {(g.loc[0.0] > 40).sum()}/{len(g.loc[0.0])}, level 0.5 {(g.loc[0.5] > 40).sum()}/{len(g.loc[0.5])}")
