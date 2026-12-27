"""Guarded adaptation; no scoring or evaluation inputs."""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np

from . import search_confirm_design as c, tta_baselines as b, pilot, grid


def gradient(params, arrays, cues, ref, model, method, m0):
    u = jnp.zeros(6)
    state = (u, u)
    args = params, arrays, cues, ref, {}, model, method, m0
    chosen = c.Selection()
    optimizer_error = ""
    for i in range(b.h.STEPS+1):
        if i < b.h.STEPS:
            new, state, value, flags = b.stable_step(u, state, i+1, *args)
            finite, burst, collapsed, ok = map(bool, np.asarray(flags))
        else:
            value, flags = b.final_loss(u, *args)
            finite, burst, collapsed = map(bool, flags)
            ok = True
        chosen.consider(i, 3*jnp.tanh(u), float(value), finite, burst, collapsed)
        if not finite or not np.isfinite(value) or not ok:
            if not ok:
                optimizer_error = f"nonfinite gradient or optimizer at {i}"
            break
        if i < b.h.STEPS:
            u = new
    gain, meta = chosen.result()
    if optimizer_error:
        meta["warning"] = " | ".join(filter(None, (meta["warning"], optimizer_error)))
        meta["nonfinite"] = 1
    return gain, dict(meta, steps=i)


@partial(jax.jit, static_argnames=("model",))
def search_loss(gain, params, arrays, cues, reference, model, m0):
    W = b.h.apply_gains(arrays["fixed_W"], arrays["tid"], gain)
    net = b.h.network(dict(arrays, fixed_W=W), model)
    states = pilot.run(params, net, cues, t_hold=grid.SETTLE+b.h.LONG_STEPS, trace="states")
    stats = b.h.activity_stats(states, net["tid"], True, reference[1] < b.h.MIN_SETPOINT)
    return b.h.relative_loss(stats, reference, True), b.guard(states, net["epg"], m0)


def adapt(method, setting, seed, net, params, raw, check, ref, m0):
    """Return a map of budget -> (gain, metadata); budget 200 for non-search."""
    arrays = b.h.inputs(net, raw)
    cues = jnp.asarray(b.h.cues(check))
    if method == c.PLAIN:
        return {200: (np.zeros(6), dict(status="ok", selected=-1, warning=""))}
    if method == c.ORACLE:
        starts = b.candidates(b.ORACLE, setting.name, seed, net["name"])
        gain, meta = b.search(b.ORACLE, starts, params, arrays, cues, None, setting.model)
        return {200: (np.asarray(gain), dict(meta, status="ok"))}
    if not np.isfinite(m0) or "error" in ref:
        raise FloatingPointError(ref.get("error", "nonfinite unadapted EPG norm"))
    if method in (c.STABLE, c.SEARCH):
        b.require_points(ref["moments"])
    if method == c.SEARCH:
        starts = b.candidates(b.RANDOM, setting.name, seed, net["name"])
        return c.prefixes(starts, lambda gain: search_loss(jnp.asarray(gain), params, arrays,
                          cues, ref["moments"], setting.model, m0))
    gain, meta = gradient(params, arrays, cues, ref, setting.model, method, m0)
    if method == c.CORAL:
        meta["coral_masked_terms"] = int(b.coral_terms(ref["coral"])[1].sum())
    return {200: (gain, meta)}
