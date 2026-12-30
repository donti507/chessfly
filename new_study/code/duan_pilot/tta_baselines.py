"""Exploratory TTA objectives. Inputs to fitting contain adaptation cues only."""
from functools import partial

from . import grid_fit as fit, htta as h, htta_runner as original, pilot, grid, scoring
from . import confirm_design as d

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit

LABEL = "TTA baselines v1 review, exploratory"
PARTS = {"BL1": ("A", "B"), "BL2": ("C", "Ceq"),
         **{"BL_" + m: (m,) for m in d.MODELS}}
STABLE = d.HTTA + "-stable"
TYPE, NEURON = "ActMAD-bin-type", "ActMAD-bin-neuron"
CORAL, DRIFT, ENTROPY = "CORAL-type", "TTT-drift", "Entropy"
RANDOM, ORACLE = "RandomSearch", "Oracle-5"
SAFE = (STABLE, TYPE, NEURON, CORAL, DRIFT, ENTROPY)
METHODS = (h.PLAIN, h.STATIC, d.HTTA, *SAFE, RANDOM, ORACLE)
ANALOG = {h.STATIC: "BN-adapt analog", ENTROPY: "Tent analog"}
BINS = scoring.x1.PROFILE_BINS
START = pilot.T_CUE + grid.SETTLE - 1
RANDOM_STATE = 11019


def candidates(method, model, seed, target):
    rng = np.random.default_rng([RANDOM_STATE, seed, d.MODELS.index(model),
                                 d.TARGETS.index(target), METHODS.index(method)+1])
    if method == RANDOM:
        return rng.uniform(-1.5, 1.5, (h.STEPS, 6))
    if method != ORACLE:
        raise ValueError(method)
    return np.vstack([np.zeros(6), rng.uniform(-1.5, 1.5, (4, 6))])


def sectors(angles):
    return np.floor((angles % (2*np.pi)) * BINS / (2*np.pi)).astype(int) % BINS


def features(net, check=None):
    angles = scoring.map_input(net)["ang"]
    if check is not None:
        angles = check["rotation_rad"] + (-1 if check["mirrored"] else 1) * angles
    groups = sectors(angles)
    groups[net["types"] == "ER"] = 0
    groups += BINS * np.asarray(net["tid"])
    # Linear map for v3's periodic interpolation, applied after rectification.
    bins = sectors(net["angles"])
    epg = np.arange(len(bins))
    projection = np.stack([scoring.x1.bump_profile(row, epg, bins) for row in np.eye(len(bins))])
    return dict(groups=jnp.asarray(groups), projection=jnp.asarray(projection))


def bin_stats(hold, groups):
    k = 6 * BINS
    count = jnp.bincount(groups, length=k)
    def average(x):
        return jnp.bincount(groups, weights=x.mean((0, 1)), length=k) / jnp.maximum(count, 1)
    mean = average(hold)
    var = average((hold-mean[groups])**2)
    std = jnp.where(var > 0, jnp.sqrt(jnp.where(var > 0, var, 1.)), 0.)
    return jnp.stack([mean, std]), count > 0


def type_stats(hold, tid):
    membership = jax.nn.one_hot(tid, 6)
    x = (hold.reshape(-1, hold.shape[-1]) @ membership) / membership.sum(0)
    mean = x.mean(0)
    centered = x-mean
    return mean, centered.T @ centered / len(x)


def references(params, hb, W):
    net = h.network(h.inputs(hb, W), hb["model"])
    states = pilot.run(params, net, jnp.asarray(h.ADAPT),
                       t_hold=grid.SETTLE+h.LONG_STEPS, trace="states")
    hold = states[START+1:]
    stats, present = bin_stats(hold, features(hb)["groups"])
    # Preserve the exact compiled source moments of method 3.
    ref, finite = h.setpoints(params, h.inputs(hb, W), jnp.asarray(h.ADAPT), hb["model"])
    if not bool(finite) or not bool(jnp.isfinite(states).all()):
        raise FloatingPointError("Non-finite source activity")
    return dict(moments=ref, bins=stats, present=present, coral=type_stats(hold, hb["tid"]))


def scaled(W, tid, gain, method):
    if method == NEURON:
        return W * jnp.exp(gain)[:, None]
    return h.apply_gains(W, tid, gain)


def coral_terms(source):
    denominators = jnp.stack([jnp.sum(x*x) for x in source])
    return denominators, denominators < 1e-12


def coral_loss(observed, source):
    denominators, masked = coral_terms(source)
    errors = jnp.stack([jnp.sum((x-y)**2) for x, y in zip(observed, source)])
    return jnp.sum(jnp.where(masked, 0., errors) / jnp.where(masked, 1., denominators))


def epg_norm(states, epg):
    return jnp.linalg.norm(jnp.maximum(states[START:, :, epg], 0.), axis=-1)


@partial(jax.jit, static_argnames=("model",))
def unadapted_norm(params, arrays, cues, model):
    states = pilot.run(params, h.network(arrays, model), cues, t_hold=grid.SETTLE, trace="states")
    return epg_norm(states, arrays["epg"])[0].mean()


class Collapse(ValueError):
    """No eligible candidate was available. Preserve counts for failed fits."""

    def __init__(self, message, collapse_rejections=1, invalid_candidates=0):
        super().__init__(message)
        self.collapse_rejections = collapse_rejections
        self.invalid_candidates = invalid_candidates


def collapse_message(index):
    return f"EPG collapse below 0.5x unadapted at {index}"


def guard(states, epg, m0):
    norm = epg_norm(states, epg)
    return (jnp.isfinite(states).all() & jnp.isfinite(norm).all(),
            jnp.any(norm[1:] > 10 * norm[0]), norm[0].mean() < .5*m0)


def drift_loss(states, params, net):
    r = states[START]
    epg = jnp.maximum(states[START:, :, net["epg"]], 0.)
    x, y = epg @ jnp.cos(net["ang"]), epg @ jnp.sin(net["ang"])
    phase = jnp.arctan2(y, jnp.where((x == 0) & (y == 0), 1., x))
    delta = jnp.diff(phase, axis=0)
    speed = jnp.abs(jnp.arctan2(jnp.sin(delta), jnp.cos(delta))).mean()
    z = r @ net["fixed_W"].T + params["b"][net["tid"]]
    sq = jnp.sum((pilot.activate(z, net["model"])-r)**2, axis=-1)
    return speed + jnp.where(sq > 0, jnp.sqrt(jnp.where(sq > 0, sq, 1.)), 0.).mean()


def stable_objective(u, params, arrays, cues, ref, feat, model, method, m0):
    W = scaled(arrays["fixed_W"], arrays["tid"], 3*jnp.tanh(u), method)
    net = h.network(dict(arrays, fixed_W=W), model)
    states = pilot.run(params, net, cues, t_hold=grid.SETTLE+h.LONG_STEPS, trace="states")
    hold = states[START+1:]
    tid = net["tid"]
    if method == STABLE:
        stats = h.activity_stats(states, tid, True, ref["moments"][1] < h.MIN_SETPOINT)
        loss = h.relative_loss(stats, ref["moments"], True)
    elif method in (TYPE, NEURON):
        stats, present = bin_stats(hold, feat["groups"])
        shared = jnp.where(present & ref["present"], ref["bins"], 0.)
        loss = h.relative_loss(stats, shared, True)
    elif method == CORAL:
        loss = coral_loss(type_stats(hold, tid), ref["coral"])
    elif method == DRIFT:
        loss = drift_loss(states, params, net)
    elif method == ENTROPY:
        logits = jnp.maximum(hold[:, :, net["epg"]], 0.) @ feat["projection"]
        logp = jax.nn.log_softmax(logits, axis=-1)
        loss = -(jnp.exp(logp)*logp).sum(-1).mean()
    else:
        raise ValueError(method)
    return loss, guard(states, net["epg"], m0)


def clip(grad):
    return grad / jnp.maximum(1., jnp.linalg.norm(grad))


@partial(jax.jit, static_argnames=("model", "method"))
def stable_step(u, state, step, params, arrays, cues, ref, feat, model, method, m0):
    (loss, flags), grad = jax.value_and_grad(stable_objective, has_aux=True)(
        u, params, arrays, cues, ref, feat, model, method, m0)
    updated, state = pilot.adam(u, clip(grad), state, h.LR, step)
    ok = pilot.finite_tree((grad, updated, state, jnp.linalg.norm(grad)))
    return updated, state, loss, jnp.stack((*flags, ok))


final_loss = jax.jit(stable_objective, static_argnames=("model", "method"))


def stable_fit(params, arrays, cues, ref, feat, model, method, m0):
    size = len(arrays["tid"]) if method == NEURON else 6
    u = jnp.zeros(size)
    state = (u, u)
    args = params, arrays, cues, ref, feat, model, method, m0
    best, gain, reason, selected = np.inf, None, "", -1
    for i in range(h.STEPS+1):
        if i < h.STEPS:
            new, state, value, flags = stable_step(u, state, i+1, *args)
            finite, burst, collapsed, ok = np.asarray(flags)
        else:
            value, (finite, burst, collapsed) = final_loss(u, *args)
            ok = True
        value = float(value)
        if finite and collapsed:
            reason = collapse_message(i)
            if gain is None:
                raise Collapse(reason)
            break
        if not finite or not np.isfinite(value):
            reason = f"nonfinite activity or loss at {i}"
            break
        if burst:
            reason = f"EPG norm above 10x at {i}"
            break
        if value < best:
            best, gain, selected = value, 3*jnp.tanh(u), i
        if not ok:
            reason = f"nonfinite gradient or optimizer at {i}"
            break
        if i < h.STEPS:
            u = new
    if gain is None:
        raise FloatingPointError(reason) if "nonfinite" in reason else ValueError(reason)
    return gain, dict(loss=best, selected=selected, steps=i, warning=reason,
                      nonfinite=int("nonfinite" in reason), collapse_rejections=int(finite and collapsed))


@partial(jax.jit, static_argnames=("model",))
def search_loss(gain, params, arrays, cues, reference, model):
    W = h.apply_gains(arrays["fixed_W"], arrays["tid"], gain)
    net = h.network(dict(arrays, fixed_W=W), model)
    states = pilot.run(params, net, cues, t_hold=grid.SETTLE+h.LONG_STEPS, trace="states")
    stats = h.activity_stats(states, net["tid"], True, reference[1] < h.MIN_SETPOINT)
    loss = h.relative_loss(stats, reference, True)
    return jnp.where(jnp.isfinite(states).all(), loss, jnp.nan), epg_norm(states, net["epg"])[0].mean()


@partial(jax.jit, static_argnames=("model",))
def oracle_loss(gain, params, arrays, cues, model):
    W = h.apply_gains(arrays["fixed_W"], arrays["tid"], gain)
    return pilot.loss(params, dict(h.network(arrays, model), fixed_W=W), cues)


def search(method, starts, params, arrays, cues, reference, model, m0=None, counts=None):
    collapsed = []
    best, winner, selected, failures = np.inf, None, -1, []
    for index, initial in enumerate(starts):
        g = jnp.asarray(initial)
        if method == RANDOM:
            if counts is not None:
                counts["forward_evals"] += 1
            loss, norm = search_loss(g, params, arrays, cues, reference, model)
            loss, norm = float(loss), float(norm)
            if norm < .5*m0:
                collapsed.append(index)
                if not np.isfinite(loss):
                    failures.append(str(index))
                continue
            if not np.isfinite(norm):
                failures.append(str(index))
                continue
        else:
            state = (jnp.zeros_like(g), jnp.zeros_like(g))
            for step in range(1, h.STEPS+1):
                if counts is not None:
                    counts["forward_evals"] += 1
                    counts["backward_evals"] += 1
                g, state, _, ok = h.oracle_step(g, state, step, params, arrays, cues, model)
                if not bool(ok):
                    break
            if not bool(ok):
                failures.append(f"{index}@{step}")
                continue
            if counts is not None:
                counts["forward_evals"] += 1
            loss = float(oracle_loss(g, params, arrays, cues, model))
        if not np.isfinite(loss):
            failures.append(str(index))
        elif loss < best:
            best, winner, selected = loss, g, index
    warning = "nonfinite candidates " + ",".join(failures) if failures else ""
    if collapsed:
        indices = ",".join(map(str, collapsed))
        warning = " | ".join(filter(None, (warning, collapse_message(indices))))
    if winner is None:
        if method == RANDOM:
            raise Collapse(warning, len(collapsed), len(failures))
        raise FloatingPointError(warning)
    return winner, dict(loss=best, selected=selected, warning=warning,
                        nonfinite=int(bool(failures)), invalid_candidates=len(failures),
                        collapse_rejections=len(collapsed))


def adapt(folder, method, setting, seed, hb, net, params, own_W, raw, check, ref, m0):
    """Fit one method from source parameters. No evaluation data or scores."""
    arrays = h.inputs(net, raw)
    cues = jnp.asarray(h.cues(check))
    gain, meta = jnp.empty(0), {}
    if method == h.PLAIN:
        W = raw
    elif method == h.STATIC:
        W = grid.normalize(own_W, raw, hb["tid"], net["tid"], "typenorm")
    else:
        if method in (STABLE, d.HTTA, RANDOM, TYPE, NEURON, CORAL) and "error" in ref:
            raise FloatingPointError(ref["error"])
        if method in (STABLE, d.HTTA, RANDOM):
            require_points(ref["moments"])
        if method == d.HTTA:
            gain, value = original.optimize(folder, method, setting.model, params,
                                             arrays, cues, ref["moments"])
            meta = dict(loss=value, steps=h.STEPS)
        elif method in SAFE:
            feat = features(net, check) if method in (TYPE, NEURON, ENTROPY) else {}
            if method in (TYPE, NEURON):
                occupied = np.bincount(np.asarray(feat["groups"]), minlength=6*BINS) > 0
                require_points(np.asarray(ref["bins"])[:, occupied & np.asarray(ref["present"])])
            gain, meta = stable_fit(params, arrays, cues, ref if method not in (DRIFT, ENTROPY)
                                    else {}, feat, setting.model, method, m0)
        elif method in (RANDOM, ORACLE):
            starts = candidates(method, setting.name, seed, net["name"])
            gain, meta = search(method, starts, params, arrays, cues, ref.get("moments"), setting.model, m0)
        else:
            raise ValueError(method)
        W = scaled(raw, net["tid"], gain, method)
    if not np.isfinite(np.asarray(W)).all():
        raise FloatingPointError("nonfinite final wiring")
    return W, gain, meta


def require_points(values):
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite source moments")
    if not np.any(np.asarray(values) >= h.MIN_SETPOINT):
        raise ValueError("No eligible set points")


def eigenvalues(W, bias, state, model, tau):
    """Return six selected eigenvalues of diag(1/tau)(-I + D W) and rho(I + DT J).

    W includes fitted gains. Inactive rows contribute -1/tau_i. Compute
    the Euler radius over the full spectrum before selecting eigenvalues.
    """
    tau = np.asarray(tau, dtype=float)
    if tau.shape != (len(W),) or not np.isfinite(tau).all() or np.any(tau <= 0):
        raise ValueError("Invalid per-neuron time constants")
    W = np.asarray(W, dtype=float)
    z = W @ state + bias
    if not np.isfinite(z).all():
        raise FloatingPointError("nonfinite settled input")
    if pilot.MODELS[model][0] == "relu":
        derivative = ((z > 0) & (z < pilot.RELU_CAP)).astype(float)
    else:
        y = expit(z)
        derivative = y*(1-y)
    active = derivative != 0
    block = derivative[active, None] * W[np.ix_(active, active)]
    block -= np.eye(len(block))
    spectrum = np.r_[np.linalg.eigvals(block / tau[active, None]), -1/tau[~active]]
    radius = np.max(np.abs(1 + pilot.DT*spectrum))
    top = spectrum[np.argsort(-spectrum.real, kind="stable")[:5]]
    return np.append(top, spectrum[np.argmin(np.abs(spectrum))]), radius
