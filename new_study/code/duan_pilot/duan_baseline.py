"""Duan-derived HOLD objective. See DUAN_BASELINE.md for deviations."""
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import grid, pilot, search_confirm_design as c, tta_baselines as b

LABEL = "exploratory, post-confirmation"
SEARCH, ADAM = "Duan-search", "Duan-Adam-matched"
METHODS = (SEARCH, ADAM)
REG_WEIGHT = .01


def candidates(model, seed, target):
    return b.candidates(b.RANDOM, model, seed, target)


def phase(states, epg, angles):
    rates = states[..., epg]
    x, y = rates @ jnp.cos(angles), rates @ jnp.sin(angles)
    # No defined heading at a zero resultant; avoid undefined atan2 gradients.
    zero = (x == 0) & (y == 0)
    return jnp.arctan2(jnp.where(zero, 0., y), jnp.where(zero, 1., x))


def wrap(delta):
    return jnp.arctan2(jnp.sin(delta), jnp.cos(delta))


def stability_terms(states, epg, angles):
    theta = phase(states, epg, angles)
    speed = wrap(jnp.diff(theta, axis=0)) / pilot.DT
    anchor = wrap(theta[1:] - theta[0])
    return jnp.mean(speed**2), jnp.mean(anchor**2)


def loss_terms(states, gain, tid, epg, angles, C):
    # states[0] is the last cue-on state; remaining states are cue-free.
    stability, anchor = stability_terms(states, epg, angles)
    logp = jax.nn.log_softmax(states[1:], axis=-1)
    entropy = -(jnp.exp(logp)*logp).sum(-1).mean() / jnp.log(states.shape[-1])
    Z = jnp.expm1(gain)[tid, None]
    abs_Z = jnp.where(Z == 0, 0., jnp.abs(Z))
    l1 = (abs_Z*C).sum()/C.sum()
    l2 = ((Z*C)**2).sum()/(C**2).sum()
    return stability, anchor, entropy, l1, l2


@partial(jax.jit, static_argnames=("model",))
def objective(gain, params, arrays, cues, C, model, m0):
    W = b.h.apply_gains(arrays["fixed_W"], arrays["tid"], gain)
    net = b.h.network(dict(arrays, fixed_W=W), model)
    states = pilot.run(params, net, cues, t_hold=grid.SETTLE+b.h.LONG_STEPS, trace="states")
    stability, anchor, entropy, l1, l2 = loss_terms(
        states[pilot.T_CUE-1:], gain, net["tid"], net["epg"], net["ang"], C)
    return stability+anchor+entropy+REG_WEIGHT*(l1+l2), b.guard(states, net["epg"], m0)


def matched_objective(u, *args):
    return objective(1.5*jnp.tanh(u), *args)


@partial(jax.jit, static_argnames=("model",))
def matched_step(u, state, step, params, arrays, cues, C, model, m0):
    (loss, flags), grad = jax.value_and_grad(matched_objective, has_aux=True)(
        u, params, arrays, cues, C, model, m0)
    new, state = pilot.adam(u, b.clip(grad), state, b.h.LR, step)
    ok = pilot.finite_tree((grad, new, state, jnp.linalg.norm(grad)))
    return new, state, loss, jnp.stack((*flags, ok))


def adapt(method, model, seed, target, params, arrays, cues, C):
    """Fit on target activity only; all selection is completed before evaluation."""
    start = perf_counter()
    counts = dict(forward_evals=0, backward_evals=0, preparation_forward_evals=0)
    selection = c.Selection()
    warning = ""
    if method not in METHODS:
        raise ValueError(method)
    try:
        if np.shape(cues) != (16,):
            raise ValueError("Expected 16 adaptation cues")
        if not np.isfinite(C).all() or np.any(C < 0) or not np.any(C > 0):
            raise ValueError("Invalid target counts")
        counts["preparation_forward_evals"] += 1
        m0 = float(b.unadapted_norm(params, arrays, cues, model))
        if not np.isfinite(m0):
            raise FloatingPointError("Nonfinite unadapted EPG norm")
        args = params, arrays, cues, C, model, m0
        if method == SEARCH:
            for i, gain in enumerate(candidates(model, seed, target)):
                counts["forward_evals"] += 1
                loss, flags = objective(jnp.asarray(gain), *args)
                selection.consider(i, gain, float(loss), *map(bool, flags))
        else:
            u = jnp.zeros(6)
            state = (u, u)
            for i in range(b.h.STEPS+1):
                counts["forward_evals"] += 1
                if i < b.h.STEPS:
                    counts["backward_evals"] += 1
                    new, state, loss, flags = matched_step(u, state, i+1, *args)
                    finite, burst, collapsed, ok = map(bool, flags)
                else:
                    loss, flags = matched_objective(u, *args)
                    finite, burst, collapsed = map(bool, flags)
                    ok = True
                selection.consider(i, 1.5*jnp.tanh(u), float(loss), finite, burst, collapsed)
                if not finite or not np.isfinite(loss) or not ok:
                    if not ok:
                        warning = f"nonfinite gradient or optimizer at {i}"
                    break
                if i < b.h.STEPS:
                    u = new
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        # Match the confirmation runner's exception fallback; do not keep partial rankings.
        gain, meta = selection.result()
        gain = np.zeros(6)
        meta.update(status="fallback", selected=-1, loss=None)
        warning = f"{type(exc).__name__}: {exc}"
    else:
        gain, meta = selection.result()
    if not np.isfinite(b.h.apply_gains(arrays["fixed_W"], arrays["tid"], jnp.asarray(gain))).all():
        gain = np.zeros(6)
        meta.update(status="fallback", selected=-1, loss=None, nonfinite=1)
        warning += " | nonfinite final wiring"
    if warning:
        meta["warning"] = " | ".join(filter(None, (meta["warning"], warning)))
        if "nonfinite" in warning.lower():
            meta["nonfinite"] = 1
    return gain, dict(meta, **counts, fit_seconds=perf_counter()-start)
