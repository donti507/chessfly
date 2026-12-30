"""Guarded adaptation; no scoring or evaluation inputs."""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np

from . import search_confirm_design as c, tta_baselines as b, pilot, grid, confirm_design as d


def gradient(params, arrays, cues, ref, model, method, m0, counts):
    u = jnp.zeros(6)
    state = (u, u)
    args = params, arrays, cues, ref, {}, model, method, m0
    chosen = c.Selection()
    optimizer_error = ""
    for i in range(b.h.STEPS+1):
        counts["forward_evals"] += 1
        if i < b.h.STEPS:
            counts["backward_evals"] += 1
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


def matched_objective(u, params, arrays, cues, reference, model, m0):
    return search_loss(1.5*jnp.tanh(u), params, arrays, cues, reference, model, m0)


@partial(jax.jit, static_argnames=("model",))
def matched_step(u, state, step, params, arrays, cues, reference, model, m0):
    (loss, flags), grad = jax.value_and_grad(matched_objective, has_aux=True)(
        u, params, arrays, cues, reference, model, m0)
    new, state = pilot.adam(u, b.clip(grad), state, b.h.LR, step)
    ok = pilot.finite_tree((grad, new, state, jnp.linalg.norm(grad)))
    return new, state, loss, jnp.stack((*flags, ok))


matched_final = jax.jit(matched_objective, static_argnames=("model",))


def matched_fit(starts, params, arrays, cues, reference, model, m0, counts, winner=None):
    selection = c.Selection()
    warnings = []
    offset = 0
    if winner is not None:
        gain, meta = winner
        if meta["status"] != "ok":
            return np.zeros(6), dict(status="fallback", selected=-1,
                                      warning="search had no eligible winner")
        selection.consider(0, gain, meta["loss"], True, False, False)
        offset = 1
    args = params, arrays, cues, reference, model, m0
    for start_id, initial in enumerate(starts):
        u = jnp.asarray(c.initial_u(initial, hybrid=winner is not None))
        state = (jnp.zeros_like(u), jnp.zeros_like(u))
        for i in range(b.h.STEPS+1):
            index = offset + start_id*(b.h.STEPS+1)+i
            counts["forward_evals"] += 1
            if i < b.h.STEPS:
                counts["backward_evals"] += 1
                new, state, value, flags = matched_step(u, state, i+1, *args)
                finite, burst, collapsed, ok = map(bool, np.asarray(flags))
            else:
                value, flags = matched_final(u, *args)
                finite, burst, collapsed = map(bool, flags)
                ok = True
            selection.consider(index, 1.5*jnp.tanh(u), float(value), finite, burst, collapsed)
            if not finite or not np.isfinite(value) or not ok:
                if not ok:
                    warnings.append(f"nonfinite gradient or optimizer at {index}")
                break
            if i < b.h.STEPS:
                u = new
    gain, meta = selection.result()
    if warnings:
        meta["warning"] = " | ".join(filter(None, [meta["warning"], *warnings]))
        meta["nonfinite"] = 1
    return gain, meta


def adapt(method, setting, seed, net, params, raw, check, ref, m0, counts,
          source=None, winner=None):
    """Return a map of budget -> (gain, metadata); budget 200 for non-search."""
    if method == c.STRUCTURAL:
        gain, a, masked, nonpositive = c.structural_map(source[0], source[1], raw, net["tid"])
        rows = [dict(cell_type=t, a_k=None if masked[i] else float(a[i]),
                     predicted_log_gain=float(gain[i]), masked=bool(masked[i]),
                     nonpositive=bool(nonpositive[i])) for i,t in enumerate(c.TYPES)]
        return {200: (gain, dict(status="ok", warning="", structural_rows=rows))}
    arrays = b.h.inputs(net, raw)
    cues = jnp.asarray(b.h.cues(check))
    if method == c.PLAIN:
        return {200: (np.zeros(6), dict(status="ok", selected=-1, warning=""))}
    if method == c.ORACLE:
        starts = b.candidates(b.ORACLE, setting.name, seed, net["name"])
        gain, meta = b.search(b.ORACLE, starts, params, arrays, cues, None, setting.model,
                              counts=counts)
        return {200: (np.asarray(gain), dict(meta, status="ok"))}
    if method == c.HYBRID and winner[1]["status"] != "ok":
        return {200: (np.zeros(6), dict(status="fallback", selected=-1,
                                       warning="search had no eligible winner"))}
    if not np.isfinite(m0) or "error" in ref:
        raise FloatingPointError(ref.get("error", "nonfinite unadapted EPG norm"))
    if method != c.CORAL:
        b.require_points(ref["moments"])
    if method == c.SEARCH:
        starts = b.candidates(b.RANDOM, setting.name, seed, net["name"])
        def score(gain):
            counts["forward_evals"] += 1
            return search_loss(jnp.asarray(gain), params, arrays, cues, ref["moments"],
                               setting.model, m0)
        return c.prefixes(starts, score)
    if method in (c.MATCHED, c.MULTI, c.HYBRID):
        starts = (c.multistart(seed, d.MODELS.index(setting.name), d.TARGETS.index(net["name"]))
                  if method == c.MULTI else [winner[0]] if method == c.HYBRID else [np.zeros(6)])
        gain, meta = matched_fit(starts, params, arrays, cues, ref["moments"],
                                 setting.model, m0, counts, winner if method == c.HYBRID else None)
        return {200: (gain, meta)}
    gain, meta = gradient(params, arrays, cues, ref, setting.model, method, m0, counts)
    if method == c.CORAL:
        meta["coral_masked_terms"] = int(b.coral_terms(ref["coral"])[1].sum())
    return {200: (gain, meta)}
