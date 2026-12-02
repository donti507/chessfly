"""fixC_refit_protocols.py -- Fix C: is "refit fails" real, or an artefact of the refit protocol?

Uses the 42 networks ALREADY trained in Stage 4d (stage4d_params.npz): 7 wirings x 3 seeds x 2 noise levels.
No network is retrained. For every trained network and every other wiring, the network is transplanted
(same maps as the paper) and only one gain offset per TARGET cell type (~30 numbers) is refit, under four
protocols:

  orig     delta starts at 0, 600 Adam steps, lr 0.02        (exactly the v2 paper protocol; sanity check)
  long     delta starts at 0, LONG steps                     (is 600 steps enough? -> Liu 2026, Prop. 3)
  restart  R random starts delta ~ N(0, 0.5), LONG steps,
           best restart chosen on a SEPARATE validation set  (optimiser luck vs real irreparability)
  cold     source per-neuron gains DISCARDED (gain = delta only), R restarts, LONG steps
           (does inheriting the source's physiology help or hurt? -> Liu's warm-start bias)

Outputs results_v3/fixC_refit_protocols.csv : one row per (network, target, protocol) with val and test error.

Run from new_study/ after `unzip -oq networks/hd_networks_all.zip` (uses results_v3/stage4d_params.npz):
    python code/fixC_refit_protocols.py --smoke          # CPU, ~2-5 min, checks everything runs
    python code/fixC_refit_protocols.py                  # GPU (Kaggle T4/P100 or your RTX 5070)
Kaggle: upload a dataset containing networks/ + stage4d_params.npz + this file; Settings -> Accelerator GPU.
"""
import argparse, os, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--dir", default="networks")
ap.add_argument("--params", default="results_v3/stage4d_params.npz")
ap.add_argument("--long", type=int, default=2000)
ap.add_argument("--restarts", type=int, default=4)
ap.add_argument("--targets", default="all", help="comma list or 'all'")
ap.add_argument("--level", type=float, default=None, help="only networks trained at this noise level (0.0 or 0.5)")
ap.add_argument("--out", default="results_v3/fixC_refit_protocols.csv")
args = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

FLIES = ["mcns", "mcns_neuprint", "hemibrain", "fafb", "fafb_unfiltered", "fafb_buhmann", "banc"]
BASE = {"mcns_neuprint": "mcns", "fafb_unfiltered": "fafb", "fafb_buhmann": "fafb"}
T_TRAIN, CUE, MICRO, ALPHA, BATCH, N_TRAIN = 40, 5, 2, 0.5, 128, 1000
N_VAL, N_TEST = (100, 200) if args.smoke else (500, 2000)
LONG = 40 if args.smoke else args.long
ORIG = 20 if args.smoke else 600
RS = 2 if args.smoke else args.restarts

# ---------------------------------------------------------------- wirings (identical to stage4d_final.py)
F = {}
for f in FLIES:
    C = sp.load_npz(f"{args.dir}/{f}/subnetwork_adjacency.npz").toarray().astype(np.float64)
    meta = pd.read_csv(f"{args.dir}/{f}/subnetwork_neurons.csv")
    sign = pd.read_csv(f"{args.dir}/{f}/subnetwork_nt.csv").sort_values("index")["sign"].to_numpy().astype(np.float64)
    S = C * sign[:, None]; S = S * (0.9 / np.abs(np.linalg.eigvals(S)).max())
    grp = meta["type"].astype(str).str.extract(r"^(EPG|PEN|PEG|Delta7|ER)")[0].to_numpy()
    F[f] = dict(W=S, n=len(meta), tid=pd.factorize(meta["type"].astype(str))[0],
                ER=np.flatnonzero(grp == "ER"), PEN=np.flatnonzero(grp == "PEN"), EPG=np.flatnonzero(grp == "EPG"))
NMAX = max(F[f]["n"] for f in FLIES); NTMAX = max(F[f]["tid"].max() + 1 for f in FLIES)
MAPS = np.load(f"{args.dir}/transplant_maps.npz", allow_pickle=True)

def get_map(src, tgt):
    s, t = BASE.get(src, src), BASE.get(tgt, tgt)
    return np.arange(F[tgt]["n"]) if s == t else MAPS[f"{s}__{t}"]
def pad_W(f):
    W = np.zeros((NMAX, NMAX)); n = F[f]["n"]; W[:n, :n] = F[f]["W"]; return W
def masks(f):
    m = np.zeros((3, NMAX))
    for i, key in enumerate(("ER", "PEN", "EPG")): m[i, F[f][key]] = 1
    return m
def pad_tid(f):
    t = np.zeros(NMAX, int); t[:F[f]["n"]] = F[f]["tid"]; return t

# ---------------------------------------------------------------- trained networks
z = np.load(args.params, allow_pickle=True)
conds = [c.split("|") for c in z["conds"]]                       # fly|gains|seed|level
P = {k: torch.tensor(z[k], dtype=torch.float32, device=dev) for k in ("g_neuron", "Wc", "bc", "bv", "R", "r")}
K_ALL = len(conds)
keep = list(range(K_ALL))
if args.level is not None: keep = [i for i in keep if float(conds[i][3]) == args.level]
if args.smoke: keep = [i for i in keep if conds[i][0] in ("mcns", "hemibrain") and conds[i][2] == "0"][:2]
conds = [conds[i] for i in keep]; P = {k: v[keep] for k, v in P.items()}
K = len(conds)

# ---------------------------------------------------------------- task and model (identical equations)
def hold_set(n, T, seed):
    th = np.random.default_rng(seed).uniform(-np.pi, np.pi, n)
    return torch.tensor(th, dtype=torch.float32), torch.tensor(np.repeat(th[:, None], T, 1), dtype=torch.float32)
train = hold_set(N_TRAIN, T_TRAIN, 12345)
val = hold_set(N_VAL, T_TRAIN, 4242)                            # NEW selection set (not the paper's val/test)
tests = {T: hold_set(N_TEST, T, 1001 + i) for i, T in enumerate((40, 80, 200)) if T in (40, 200)}

def run(theta, T, W0, M, gain, Wc, bc, bv, R, r):
    W = W0 * torch.exp(gain)[:, :, None]
    mER, mPEN, mEPG = M[:, 0][:, None, :], M[:, 1][:, None, :], M[:, 2][:, None, :]
    cue = torch.stack([torch.cos(theta), torch.sin(theta), torch.ones_like(theta)], -1)
    u_cue = (torch.bmm(cue, Wc) + bc[:, None, :]) * mER + bv[:, None, :] * mPEN
    u_base = bc[:, None, :] * mER + bv[:, None, :] * mPEN
    h = torch.zeros(W0.shape[0], theta.shape[1], W0.shape[-1], device=dev); out = []
    for t in range(T):
        u = u_cue if t < CUE else u_base
        for _ in range(MICRO): h = (1 - ALPHA) * h + ALPHA * (torch.bmm(torch.relu(h), W) + u)
        out.append(torch.bmm(torch.relu(h) * mEPG, R) + r[:, None, :])
    return torch.stack(out, 2)

def heading_error(pred, tgt):
    d = torch.remainder(torch.atan2(pred[..., 1], pred[..., 0]) - tgt[None] + np.pi, 2 * np.pi) - np.pi
    return torch.rad2deg(d[:, :, CUE:].abs()).mean((1, 2))

@torch.no_grad()
def evaluate(data, T, args_, chunk=500):
    th, tgt = data; tot = 0; Kb = args_[0].shape[0]
    for i in range(0, len(th), chunk):
        thb = th[i:i + chunk].to(dev)[None].expand(Kb, -1)
        tot = tot + heading_error(run(thb, T, *args_), tgt[i:i + chunk].to(dev)) * thb.shape[1]
    return (tot / len(th)).cpu().numpy()

def refit(W_t, M_t, g0, tid_t, valid_t, fixed, delta0, steps, lr=0.02, seed=0):
    delta = delta0.clone().requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=lr); gen = torch.Generator().manual_seed(seed)
    TH, TG = train
    for _ in range(steps):
        idx = torch.randint(N_TRAIN, (BATCH,), generator=gen)
        th = TH[idx].to(dev)[None].expand(W_t.shape[0], -1); tg = TG[idx].to(dev)
        g = g0 + torch.gather(delta, 1, tid_t) * valid_t
        pred = run(th, T_TRAIN, W_t, M_t, g, *fixed)
        loss = ((pred - torch.stack([torch.cos(tg), torch.sin(tg)], -1)[None]) ** 2).mean((1, 2, 3)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return (g0 + torch.gather(delta, 1, tid_t) * valid_t).detach()

# ---------------------------------------------------------------- main loop
targets = FLIES if args.targets == "all" else args.targets.split(",")
rows, t0 = [], time.time()
os.makedirs("results_v3", exist_ok=True)
for tgt in targets:
    ks = [k for k in range(K) if conds[k][0] != tgt]
    if not ks: continue
    Kb = len(ks)
    W_t = torch.tensor(pad_W(tgt), dtype=torch.float32, device=dev)[None].expand(Kb, -1, -1).contiguous()
    M_t = torch.tensor(masks(tgt), dtype=torch.float32, device=dev)[None].expand(Kb, -1, -1).contiguous()
    idx = np.zeros((Kb, NMAX), int); valid = np.zeros((Kb, NMAX))
    for j, k in enumerate(ks):
        m = get_map(conds[k][0], tgt); idx[j, :len(m)] = m; valid[j, :len(m)] = 1
    idx_t = torch.tensor(idx, device=dev); valid_t = torch.tensor(valid, dtype=torch.float32, device=dev)
    sel = lambda X: X[ks]
    take = lambda X: torch.gather(sel(X), 1, idx_t) * valid_t
    gain_src = take(P["g_neuron"])
    Wc = torch.gather(sel(P["Wc"]), 2, idx_t[:, None, :].expand(-1, 3, -1)) * valid_t[:, None, :]
    R = torch.gather(sel(P["R"]), 1, idx_t[:, :, None].expand(-1, -1, 2)) * valid_t[:, :, None]
    fixed = (Wc, take(P["bc"]), take(P["bv"]), R, sel(P["r"]))
    tid_t = torch.tensor(pad_tid(tgt), device=dev)[None].expand(Kb, -1)
    zero = torch.zeros(Kb, NTMAX, device=dev)
    rep = lambda X, n: X.repeat_interleave(n, 0)

    def record(proto, g, restart_choice=None):
        ev = lambda data, T: evaluate(data, T, (W_t, M_t, g, *fixed))
        v, e40, e200 = ev(val, T_TRAIN), ev(tests[40], 40), ev(tests[200], 200)
        for j, k in enumerate(ks):
            f, gt, s, lv = conds[k]
            rows.append(dict(source=f, target=tgt, seed=int(s), level=float(lv), protocol=proto, val=v[j], test40=e40[j], test200=e200[j],
                             restart=None if restart_choice is None else int(restart_choice[j])))

    record("zeroshot", gain_src)
    record("orig", refit(W_t, M_t, gain_src, tid_t, valid_t, fixed, zero, ORIG))
    record("long", refit(W_t, M_t, gain_src, tid_t, valid_t, fixed, zero, LONG))
    for proto, g0 in (("restart", gain_src), ("cold", torch.zeros_like(gain_src))):
        # all restarts in one batch: (Kb*RS) networks
        d0 = 0.5 * torch.randn(Kb * RS, NTMAX, generator=torch.Generator().manual_seed(7)).to(dev)
        if proto == "restart": d0[::RS] = 0.0                     # restart 0 = the warm start, so restart >= long
        big = lambda X: rep(X, RS)
        g_all = refit(big(W_t), big(M_t), big(g0), big(tid_t), big(valid_t), tuple(big(x) for x in fixed), d0, LONG, seed=11)
        v_all = evaluate(val, T_TRAIN, (big(W_t), big(M_t), g_all, *tuple(big(x) for x in fixed))).reshape(Kb, RS)
        best = np.where(np.isfinite(v_all), v_all, np.inf).argmin(1)   # ignore diverged (NaN) restarts
        g_best = g_all.reshape(Kb, RS, -1)[torch.arange(Kb), torch.tensor(best, device=dev)]
        record(proto, g_best, best)
    print(f"{tgt:16s} done | {time.time() - t0:6.0f}s", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True); pd.DataFrame(rows).to_csv(args.out, index=False)

df = pd.DataFrame(rows)
summ = df.groupby(["level", "protocol"]).test40.agg(median="median", rescued_lt30=lambda x: (x < 30).mean()).round(2)
print("\n", summ.to_string())
print("saved", args.out)
