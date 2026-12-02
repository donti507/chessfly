"""fixB_dependence_aware_stats.py -- Fix B: re-test the paper's exploratory statistics without treating
dependent units as independent.

The problem: ordered connectome pairs share flies (A->B and B->A, and A->B, A->C share A), and seeds/noise
levels of one wiring are not biological replicates. Naive p-values are therefore too small.

Tests (all from existing result files; no training):
  1. rho(wiring distance, refit error), v2 Fig. 5A (20 ordered pairs, noise level 0.5)
       a. naive Spearman (reproduces rho = +0.67)
       b. same rho on 10 UNORDERED pairs (both directions averaged) with exact-enumeration permutation p
       c. block permutation: distances shuffled across unordered pairs, both directions kept together
       d. leave-one-version-out jackknife: does a single wiring drive the correlation?
  2. "pipeline ~ fly" (detector vs different flies after refit; v2 used Mann-Whitney p = 0.20)
       cluster bootstrap over SOURCE networks of the median difference + equivalence check at +-15 deg
  3. H2 (neuron-gain R > cell-type R): ordered-pair sign count and fly-level exact sign-flip test
  4. Noise trade-off (v2: rho = +0.83 / -0.86, p ~ 1e-13 on networks): rho on per-fly medians and a
     permutation of noise-level labels WITHIN each fly

Run from new_study/ :  python code/fixB_dependence_aware_stats.py
Output: results_v3/fixB_stats.csv
"""
import itertools, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr

rng = np.random.default_rng(0)
os.makedirs("results_v3", exist_ok=True)
out = []
def add(test, quantity, value, p=np.nan, note=""):
    out.append(dict(test=test, quantity=quantity, value=value, p=p, note=note))

# ------------------------------------------------------------ 1. distance vs refit error
DIST = {frozenset(k): v for k, v in {("mcns", "mcns_neuprint"): .022, ("fafb", "fafb_unfiltered"): .038, ("fafb", "fafb_buhmann"): .090,
        ("fafb_unfiltered", "fafb_buhmann"): .084, ("mcns", "hemibrain"): .117, ("hemibrain", "fafb"): .108, ("mcns", "fafb"): .137,
        ("fafb", "banc"): .125, ("hemibrain", "banc"): .185, ("mcns", "banc"): .212}.items()}
t = pd.read_csv("results/stage4d_transplants.csv"); t = t[(t.level == 0.5) & (t.condition == "clean")].dropna(subset=["refit40"])
g = t.groupby(["source", "target", "category"]).refit40.median().reset_index()
g["pair"] = [frozenset((a, b)) for a, b in zip(g.source, g.target)]
g["d"] = g.pair.map(DIST); g = g.dropna(subset=["d"])
r_naive, p_naive = spearmanr(g.d, g.refit40)
add("1a distance~refit", "rho, 20 ordered pairs (naive)", round(r_naive, 3), p_naive, f"n={len(g)}; reproduces v2")

u = g.groupby("pair").agg(d=("d", "first"), err=("refit40", "mean")).reset_index()
r_u = spearmanr(u.d, u.err).correlation
from scipy.stats import rankdata
rd, re_ = rankdata(u.d.values), rankdata(u.err.values); re_c = re_ - re_.mean()
den = np.sqrt(((rd - rd.mean()) ** 2).sum() * (re_c ** 2).sum())
perm = []
for chunk in itertools.batched(itertools.permutations(rd - rd.mean()), 200_000):  # Spearman = Pearson on ranks
    perm.append(np.array(chunk) @ re_c / den)
perm = np.concatenate(perm)
p_u = (perm >= r_u - 1e-12).sum() / len(perm)
add("1b distance~refit", "rho, 10 unordered pairs, exact permutation (one-sided)", round(r_u, 3), p_u, f"{len(perm)} permutations")

pairs = list(u.pair); dvals = u.d.values; ge = 0; NP = 20000
for _ in range(NP):
    mp = dict(zip(pairs, rng.permutation(dvals)))
    ge += spearmanr(g.pair.map(mp), g.refit40).correlation >= r_naive - 1e-12
add("1c distance~refit", "rho, 20 ordered pairs, block permutation (directions kept together)", round(r_naive, 3), (ge + 1) / (NP + 1), f"{NP} permutations")

for v in sorted(set(g.source) | set(g.target)):
    s = g[(g.source != v) & (g.target != v)]
    if len(s) >= 5:
        add("1d jackknife", f"rho without {v}", round(spearmanr(s.d, s.refit40).correlation, 3), spearmanr(s.d, s.refit40).pvalue, f"n={len(s)} ordered pairs")

# ------------------------------------------------------------ 2. pipeline ~ fly: equivalence, cluster bootstrap
det = t[t.category == "3 same fly: synapse detector"]; fly = t[t.category == "4 different flies"]
obs = det.refit40.median() - fly.refit40.median()
def boot(df):
    groups = [x.refit40.values for _, x in df.groupby(["source", "seed"])]
    def one():
        return np.median(np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
    return one
bd, bf = boot(det), boot(fly)
bs = np.array([bd() - bf() for _ in range(5000)])
lo, hi = np.percentile(bs, [5, 95])
add("2 pipeline~fly", "median refit error detector minus different flies (deg)", round(obs, 1), np.nan,
    f"90% cluster-bootstrap CI [{lo:.1f}, {hi:.1f}]; equivalent at +-15 deg: {lo > -15 and hi < 15}")

# ------------------------------------------------------------ 3. H2 neuron vs cell-type R
tp = pd.read_csv("results/transplant_pairs.csv").pivot_table(index=["source", "target"], columns="gains", values="R").dropna()
diff = np.log(tp.neuron) - np.log(tp.celltype)
add("3 H2", "ordered pairs with neuron R > cell-type R", f"{(diff > 0).sum()}/{len(diff)}", np.nan, "v2 Wilcoxon p = 2.4e-4 treats pairs as independent")
fly_mean = diff.groupby(level="source").mean()
signs = np.array(list(itertools.product([1, -1], repeat=len(fly_mean))))
stat = fly_mean.mean(); null = (signs * fly_mean.values).mean(1)
add("3 H2", "mean log(R_neuron/R_celltype) over source flies", round(stat, 3), (null >= stat - 1e-12).mean(),
    f"exact fly-level sign flip, n={len(fly_mean)} flies (min possible p = {1 / len(signs):.4f})")

# ------------------------------------------------------------ 4. noise trade-off
c = pd.read_csv("results/stage4c_results.csv")
own = c[c.own & (c.condition == "clean")]; sc = c[c.own & (c.condition == "scale0.95")]
for name, df, sign in (("own error", own, 1), ("error at weights x0.95", sc, -1)):
    m = df.groupby(["source", "level"]).test40.median().reset_index()
    r_net = spearmanr(df.level, df.test40).correlation
    r_fly = spearmanr(m.level, m.test40).correlation
    # fast within-fly permutation of noise-level labels (Spearman = Pearson on ranks)
    from scipy.stats import rankdata
    lev = m.level.to_numpy(); y = rankdata(m.test40.to_numpy()); y = y - y.mean()
    groups = [np.flatnonzero(m.source.to_numpy() == s_) for s_ in m.source.unique()]
    perm_lev = np.tile(lev, (10000, 1))
    for g_ in groups:
        perm_lev[:, g_] = rng.permuted(np.tile(lev[g_], (10000, 1)), axis=1)
    rx = np.apply_along_axis(rankdata, 1, perm_lev); rx = rx - rx.mean(1, keepdims=True)
    null = (rx @ y) / np.sqrt((rx ** 2).sum(1) * (y ** 2).sum())
    p = ((sign * null) >= sign * r_fly - 1e-12).mean()
    add("4 noise trade-off", f"rho(noise level, {name}) per-fly medians", round(r_fly, 3), p,
        f"network-level rho was {r_net:.2f}; n={len(m)} fly x level cells; level labels permuted within fly")

res = pd.DataFrame(out); res.to_csv("results_v3/fixB_stats.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 120)
print(res.to_string(index=False))
