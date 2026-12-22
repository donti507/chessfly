"""Duan-style (rebuilt, NOT the authors' code) connectome-constrained compass pilot.

W_ij = w0 * (1 + Z[type_i, type_j]) * sgn_j * C_ij   (C = synapse counts / global mean nonzero count)
x <- x + dt/tau_type * (-x + sigmoid(W x + b_type + I_t))
Six cell-type groups (EPG, Delta7, PEG, PEN_a, PEN_b, ER). Trainable: Z (36), b (6), log tau (6), log w0.
Task: bump maintenance (hold) after a cue on EPG. No velocity input (GLNO not in extracted data).
"""
import sys, time, json, re
import numpy as np, pandas as pd, scipy.sparse as sp
import jax, jax.numpy as jnp

TYPES = ["EPG", "Delta7", "PEG", "PEN_a", "PEN_b", "ER"]
DT, T_CUE, T_HOLD = 0.1, 20, 180


def tkey(t):
    t = re.sub(r"\(.*\)", "", str(t))
    for k in ("EPG", "ER", "PEN_a", "PEN_b", "PEG", "Delta7"):
        if t.startswith(k):
            return k
    return None


def infer_angles(A, rows):  # from ChessFly positions.py (MDS on EPG connectivity profiles)
    X = np.c_[A[rows], A[:, rows].T].astype(float)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = X @ X.T
    Sc = S - S.mean(0) - S.mean(1)[:, None] + S.mean()
    w, V = np.linalg.eigh(Sc)
    V = V[:, ::-1][:, :2]
    return np.arctan2(V[:, 1], V[:, 0])


def load(name):
    n = pd.read_csv(f"networks/{name}/subnetwork_neurons.csv")
    A = sp.load_npz(f"networks/{name}/subnetwork_adjacency.npz").toarray().astype(float)
    sgn = pd.read_csv(f"networks/{name}/subnetwork_nt.csv")["sign"].to_numpy().astype(float)
    k = n["type"].map(tkey)
    keep = k.notna().to_numpy()
    n, A, sgn, k = n[keep].reset_index(drop=True), A[np.ix_(keep, keep)], sgn[keep], k[keep].to_numpy()
    tid = np.array([TYPES.index(x) for x in k])
    C = A / A[A > 0].mean()          # global normalisation (fixed rule)
    epg = np.where(tid == 0)[0]
    ang = infer_angles(A, epg)
    # A is pre x post (row = presynaptic)? check orientation: we need W[post, pre]
    return dict(name=name, C=jnp.array(C.T), sgn=jnp.array(sgn), tid=jnp.array(tid), epg=jnp.array(epg),
                ang=jnp.array(ang), N=len(tid))


def init_params(key):
    return dict(Z=jnp.zeros((6, 6)), b=jnp.full(6, -2.0), ltau=jnp.zeros(6), lw0=jnp.log(1.0))


def run(p, net, phis, t_hold=T_HOLD):
    tid, C, sgn = net["tid"], net["C"], net["sgn"]
    W = jnp.exp(p["lw0"]) * (1 + p["Z"][tid][:, tid]) * C * sgn[None, :]
    b = p["b"][tid]
    a = DT / jnp.exp(p["ltau"])[tid]
    epg, ang = net["epg"], net["ang"]
    cue = jnp.zeros((len(phis), net["N"])).at[:, epg].set(3.0 * jnp.maximum(0, jnp.cos(ang[None] - phis[:, None])))
    x0 = jnp.zeros((len(phis), net["N"]))

    def step(x, I):
        x = x + a * (-x + jax.nn.sigmoid(x @ W.T + b + I))
        z = (x[:, epg] * jnp.exp(1j * ang)).sum(1)
        R = jnp.abs(z) / (x[:, epg].sum(1) + 1e-9)
        return x, (jnp.angle(z), R, x[:, epg].mean(1))

    Is = jnp.concatenate([jnp.broadcast_to(cue, (T_CUE,) + cue.shape),
                          jnp.zeros((t_hold,) + cue.shape)])
    _, (th, R, m) = jax.lax.scan(step, x0, Is)
    return th, R, m  # (T, B)


def loss(p, net, phis):
    th, R, m = run(p, net, phis)
    hold = slice(T_CUE, None)
    err = (1 - jnp.cos(th[hold] - phis[None])).mean()
    endr = (1 - jnp.cos(th[-1] - phis)).mean()
    peak = (1 - R[hold]).mean()
    act = jnp.maximum(0, 0.05 - m[hold]).mean()  # discourage silence
    return err + endr + 0.5 * peak + 5 * act + 1e-3 * (p["Z"] ** 2).sum()


def adam(params, grads, st, lr, t, b1=0.9, b2=0.999):
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, st[0], grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, st[1], grads)
    params = jax.tree.map(lambda p, m, v: p - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + 1e-8), params, m, v)
    return params, (m, v)


def evaluate(p, net, n_phi=32, t_hold=380):
    phis = jnp.linspace(-np.pi, np.pi, n_phi, endpoint=False)
    th, R, m = run(p, net, phis, t_hold)
    th, R, m = np.array(th), np.array(R), np.array(m)
    d = np.angle(np.exp(1j * (th[-1] - np.array(phis))))
    return dict(R_end=R[-1], act_end=m[-1], drift_deg=np.degrees(d))


def train(net, seed, iters, lr=3e-2):
    key = jax.random.PRNGKey(seed)
    p = init_params(key)
    p["Z"] = 0.05 * jax.random.normal(key, (6, 6))
    st = (jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p))
    vg = jax.jit(jax.value_and_grad(lambda p, phis: loss(p, net, phis)))
    rng = np.random.default_rng(seed)
    hist = []
    for t in range(1, iters + 1):
        phis = jnp.array(rng.uniform(-np.pi, np.pi, 16))
        L, g = vg(p, phis)
        g = jax.tree.map(lambda x: jnp.clip(jnp.nan_to_num(x), -1, 1), g)
        p, st = adam(p, g, st, lr * 0.1 ** (t / iters), t)
        if t % 100 == 0 or t == 1:
            hist.append((t, float(L)))
            print(f"  seed {seed} it {t} loss {float(L):.4f}", flush=True)
    return p, hist
