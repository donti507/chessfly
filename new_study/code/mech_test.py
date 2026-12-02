"""mech_test.py -- why do trained ring attractors fail under small weight changes?

For each of the 42 Stage-4d networks on its OWN wiring, hold 64 cued headings for 200 steps with the
recurrent weights changed by: uniform x0.99 / x1.01, or random cell-type gains (1% sd, 5 draws).
Per time step we record (a) heading error vs the cue and (b) bump amplitude = norm of EPG activity,
relative to the unperturbed network.

Reading: if amplitude stays ~1 while the heading moves -> failure is DRIFT along the ring (zero-mode
theory applies). If amplitude collapses (->0) or blows up -> failure is LOSS OF THE BUMP (theory needs
the amplitude mode instead).

Run from new_study/ (CPU, ~1-2 min):  python code/mech_test.py
Output: results_v3/mech_test.csv
"""
import numpy as np, pandas as pd, scipy.sparse as sp, torch
torch.set_grad_enabled(False)
FLIES = ["mcns", "mcns_neuprint", "hemibrain", "fafb", "fafb_unfiltered", "fafb_buhmann", "banc"]
CUE, MICRO, ALPHA, T, NH = 5, 2, 0.5, 200, 64
F = {}
for f in FLIES:
    C = sp.load_npz(f"networks/{f}/subnetwork_adjacency.npz").toarray().astype(np.float64)
    meta = pd.read_csv(f"networks/{f}/subnetwork_neurons.csv")
    sign = pd.read_csv(f"networks/{f}/subnetwork_nt.csv").sort_values("index")["sign"].to_numpy().astype(float)
    S = C * sign[:, None]; S = S * (0.9 / np.abs(np.linalg.eigvals(S)).max())
    grp = meta["type"].astype(str).str.extract(r"^(EPG|PEN|PEG|Delta7|ER)")[0].to_numpy()
    F[f] = dict(W=S, n=len(meta), tid=pd.factorize(meta["type"].astype(str))[0],
                ER=np.flatnonzero(grp == "ER"), PEN=np.flatnonzero(grp == "PEN"), EPG=np.flatnonzero(grp == "EPG"))
NMAX = max(F[f]["n"] for f in FLIES)
z = np.load("results_v3/stage4d_params.npz", allow_pickle=True)
conds = [c.split("|") for c in z["conds"]]
P = {k: torch.tensor(z[k], dtype=torch.float32) for k in ("g_neuron", "Wc", "bc", "bv", "R", "r")}

def run(k, Wmult):
    f = conds[k][0]; n = F[f]["n"]
    W = torch.zeros(NMAX, NMAX); W[:n, :n] = torch.tensor(F[f]["W"], dtype=torch.float32)
    W = (W * torch.exp(P["g_neuron"][k])[:, None])[None] * Wmult          # Wmult: (B,NMAX,1) row factors
    m = torch.zeros(3, NMAX)
    for i, key in enumerate(("ER", "PEN", "EPG")): m[i, F[f][key]] = 1
    th = torch.linspace(-np.pi, np.pi, NH + 1)[:-1]
    cue = torch.stack([torch.cos(th), torch.sin(th), torch.ones_like(th)], -1)
    u_cue = (cue @ P["Wc"][k] + P["bc"][k]) * m[0] + P["bv"][k] * m[1]
    u_base = P["bc"][k] * m[0] + P["bv"][k] * m[1]
    B = Wmult.shape[0]
    h = torch.zeros(B, NH, NMAX); err, amp = [], []
    for t in range(T):
        u = u_cue if t < CUE else u_base
        for _ in range(MICRO): h = (1 - ALPHA) * h + ALPHA * (torch.bmm(torch.relu(h), W) + u)
        epg = torch.relu(h) * m[2]
        o = epg @ P["R"][k] + P["r"][k]
        d = torch.remainder(torch.atan2(o[..., 1], o[..., 0]) - th + np.pi, 2 * np.pi) - np.pi
        err.append(d.abs().mean(1)); amp.append(epg.norm(dim=-1).mean(1))
    return torch.stack(err, 1).numpy() * 180 / np.pi, torch.stack(amp, 1).numpy()

rows = []; rng = np.random.default_rng(0)
for k, (f, gains, seed, lv) in enumerate(conds):
    tid = F[f]["tid"]; nt = tid.max() + 1
    mults = [np.ones(NMAX), np.full(NMAX, 0.99), np.full(NMAX, 1.01)]
    labels = ["none", "uniform x0.99", "uniform x1.01"]
    for d in range(5):
        g = np.ones(NMAX); g[:F[f]["n"]] = np.exp(rng.normal(0, 0.01, nt))[tid]
        mults.append(g); labels.append("cell-type gains 1% sd")
    Wm = torch.tensor(np.stack(mults), dtype=torch.float32)[:, :, None]
    err, amp = run(k, Wm)
    for j, lab in enumerate(labels):
        a0 = amp[0, -1]
        rows.append(dict(fly=f, seed=int(seed), level=float(lv), perturb=lab,
                         err40=err[j, CUE:40].mean(), err200=err[j, -1], amp_ratio200=amp[j, -1] / a0 if a0 > 0 else np.nan,
                         drift_deg_per_step=(err[j, -1] - err[j, 40]) / (T - 40)))
d = pd.DataFrame(rows); d.to_csv("results_v3/mech_test.csv", index=False)
s = d.groupby(["level", "perturb"]).agg(err40=("err40", "median"), err200=("err200", "median"),
        amp_ratio_median=("amp_ratio200", "median"), amp_lost_pct=("amp_ratio200", lambda x: 100 * ((x < 0.5) | (x > 2)).mean()))
print(s.round(2).to_string())
