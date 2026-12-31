"""Duan-style (rebuilt, NOT the authors' code) connectome-constrained compass pilot.

A/C use type-pair factors. B/D use positive presynaptic gains.
A/B use sigmoid. C/D use capped ReLU. Bias, tau and global weight are shared in form.
Task: bump maintenance (hold) after a cue on EPG. No velocity input (GLNO not in extracted data).
"""
import re
import numpy as np, pandas as pd, scipy.sparse as sp
import jax, jax.numpy as jnp
from positions import infer_angles

TYPES = ["EPG", "Delta7", "PEG", "PEN_a", "PEN_b", "ER"]
DT, T_CUE, T_HOLD = 0.1, 20, 180


def tkey(t):
    t = re.sub(r"\(.*\)", "", str(t))
    for k in ("EPG", "ER", "PEN_a", "PEN_b", "PEG", "Delta7"):
        if t.startswith(k):
            return k
    return None




def load(name, root="networks"):
    n = pd.read_csv(f"{root}/{name}/subnetwork_neurons.csv")
    A = sp.load_npz(f"{root}/{name}/subnetwork_adjacency.npz").toarray().astype(float)
    sgn = pd.read_csv(f"{root}/{name}/subnetwork_nt.csv")["sign"].to_numpy().astype(float)
    k = n["type"].map(tkey)
    keep = k.notna().to_numpy()
    n, A, sgn, k = n[keep].reset_index(drop=True), A[np.ix_(keep, keep)], sgn[keep], k[keep].to_numpy()
    tid = np.array([TYPES.index(x) for x in k])
    C = A / A[A > 0].mean()          # global normalisation (fixed rule)
    epg = np.where(tid == 0)[0]
    ang = infer_angles(A, epg)
    # Counts are pre x post. The model multiplies by W[post, pre].
    return dict(name=name, counts=A, types=k, angles=ang, C=jnp.array(C.T), sgn=jnp.array(sgn), tid=jnp.array(tid), epg=jnp.array(epg),
                ang=jnp.array(ang), N=len(tid))


MODELS = {
    "A": ("sigmoid", "Z"),
    "B": ("sigmoid", "g"),
    "C": ("relu", "Z"),
    "D": ("relu", "g"),
}
RELU_CAP = 10.0


class TrainingFailure(RuntimeError):
    """Numerical failure of a fixed training attempt."""


def init_params(key, net):
    gain = MODELS[net["model"]][1]
    shape = (6, 6) if gain == "Z" else (net["N"],)
    p = dict(b=jnp.full(6, net.get("bias_init", -2.0)), ltau=jnp.zeros(6), lw0=jnp.log(1.0))
    p[gain] = 0.05 * jax.random.normal(key, shape)
    return p


def weights(p, net):
    tid = net["tid"]
    if MODELS[net["model"]][1] == "Z":
        factor = 1 + p["Z"][tid][:, tid]
    else:
        # C is post x pre, so the presynaptic gain scales columns.
        factor = jnp.exp(p["g"])[None, :]
    return jnp.exp(p["lw0"]) * factor * net["C"] * net["sgn"][None, :]


def activate(x, model, cap=RELU_CAP, temperature=None):
    if temperature is not None:
        return temperature * jax.nn.softplus(x / temperature)
    if MODELS[model][0] == "relu":
        return jnp.minimum(jax.nn.relu(x), cap)
    return jax.nn.sigmoid(x)


def run(p, net, phis, t_hold=T_HOLD, trace=False):
    tid = net["tid"]
    W = net["fixed_W"] if "fixed_W" in net else weights(p, net)
    b = p["b"][tid]
    a = DT / jnp.exp(p["ltau"])[tid]
    epg, ang = net["epg"], net["ang"]
    cue = jnp.zeros((len(phis), net["N"])).at[:, epg].set(3.0 * jnp.maximum(0, jnp.cos(ang[None] - phis[:, None])))
    x0 = jnp.zeros((len(phis), net["N"]))

    def step(x, I):
        y = activate(x @ W.T + b + I, net["model"], net.get("cap", RELU_CAP),
                     net.get("temperature"))
        x = x + a * (-x + y)
        if trace == "states":
            return x, x
        if trace:
            observed = x if trace == "full" else x[:, epg]
            return x, (observed, jnp.isfinite(x).all(axis=1))
        z = (x[:, epg] * jnp.exp(1j * ang)).sum(1)
        R = jnp.abs(z) / (x[:, epg].sum(1) + 1e-9)
        return x, (jnp.angle(z), R, x[:, epg].mean(1))

    Is = jnp.concatenate([jnp.broadcast_to(cue, (T_CUE,) + cue.shape),
                          jnp.zeros((t_hold,) + cue.shape)])
    _, outputs = jax.lax.scan(step, x0, Is)
    if trace:
        return outputs
    th, R, m = outputs
    return th, R, m  # (T, B)


def silence_floor(activity, relative):
    return .05 * jax.lax.stop_gradient(activity.mean()) if relative else .05


def loss(p, net, phis):
    th, R, m = run(p, net, phis)
    hold = slice(T_CUE, None)
    err = (1 - jnp.cos(th[hold] - phis[None])).mean()
    endr = (1 - jnp.cos(th[-1] - phis)).mean()
    peak = (1 - R[hold]).mean()
    floor = silence_floor(m[hold], net.get("relative_floor", False))
    act = jnp.maximum(0, floor - m[hold]).mean()
    gain = MODELS[net["model"]][1]
    return err + endr + 0.5 * peak + 5 * act + 1e-3 * (p[gain] ** 2).sum()


def adam(params, grads, st, lr, t, b1=0.9, b2=0.999):
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, st[0], grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, st[1], grads)
    params = jax.tree.map(lambda p, m, v: p - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + 1e-8), params, m, v)
    return params, (m, v)


@jax.jit
def finite_tree(tree):
    return jnp.all(jnp.stack([jnp.isfinite(x).all() for x in jax.tree.leaves(tree)]))


def train(net, seed, iters, lr=3e-2):
    key = jax.random.PRNGKey(seed)
    p = init_params(key, net)
    st = (jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p))
    vg = jax.jit(jax.value_and_grad(lambda p, phis: loss(p, net, phis)))
    rng = np.random.default_rng(seed)
    hist = []
    for t in range(1, iters + 1):
        phis = jnp.array(rng.uniform(-np.pi, np.pi, 16))
        L, g = vg(p, phis)
        if not bool(finite_tree((L, g))):
            raise TrainingFailure(f"Non-finite loss or gradient at update {t}")
        g = jax.tree.map(lambda x: jnp.clip(x, -1, 1), g)
        p, st = adam(p, g, st, lr * 0.1 ** (t / iters), t)
        if t % 100 == 0 or t == 1:
            hist.append((t, float(L)))
            print(f"  seed {seed} it {t} loss {float(L):.4f}", flush=True)
    if not bool(finite_tree((p, weights(p, net), DT / jnp.exp(p["ltau"])))):
        raise TrainingFailure("Non-finite final parameters or coefficients")
    return p, hist
