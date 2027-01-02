"""Exploratory L2 tangent defect. Only source preparation sees adaptation activity."""
from functools import partial

import numpy as np
from scipy.linalg import eig
from scipy.optimize import minimize

from . import screens_common as s
import jax
import jax.numpy as jnp
from positions import infer_angles, anchored_angles

K = 16
GRID = np.arange(K)*2*np.pi/K


def phases(counts, epg):
    """Use the pilot's MDS axes and both directions of EPG synapses."""
    epg = np.asarray(epg)
    angle = infer_angles(counts, epg)
    phase, strength = anchored_angles(counts, np.arange(len(counts)), epg, angle)
    phase[strength == 0] = np.nan
    phase[epg] = angle
    return phase


def profile(settled, tid, phase):
    """Align static source snapshots on their peak EPG cell, without cue labels."""
    epg = np.flatnonzero(tid == 0)
    centers = phase[epg[settled[:, epg].argmax(axis=1)]]
    offsets = (phase[None, :] - centers[:, None]) % (2*np.pi)
    result = []
    for group in range(6):
        mask = (tid == group) & np.isfinite(phase)
        if not mask.any():
            result.append(np.full(K, settled[:, tid == group].mean()))
            continue
        x, index = np.unique(offsets[:, mask].ravel(), return_inverse=True)
        y = np.bincount(index, weights=settled[:, mask].ravel())/np.bincount(index)
        result.append(np.interp(GRID, x, y, period=2*np.pi))
    return np.array(result)


def bumps(template, tid, phase):
    states = np.empty((K, len(tid)))
    for group, values in enumerate(template):
        mask = (tid == group) & np.isfinite(phase)
        states[:, mask] = np.interp(phase[mask]-GRID[:, None], GRID, values, period=2*np.pi)
        # Without a resultant EPG direction only the type mean is defined.
        states[:, (tid == group) & ~mask] = values.mean()
    return states


def step(x, W, bias, rate, model):
    return x + rate*(s.pilot.activate(W @ x + bias, model) - x)


def slow_point(initial, advance, objective):
    x = initial
    for _ in range(20):
        x = advance(x)
    return minimize(objective, np.asarray(x, dtype=float), jac=True, method="L-BFGS-B",
                    options={"maxiter": 200})


def tangent(J, residual):
    values, left, right = eig(J, left=True, right=True)
    i = np.argmin(abs(values-1))
    u, v = left[:, i], right[:, i]
    overlap = abs(np.vdot(u, v))
    defect = abs(np.vdot(u, residual))/overlap if overlap else np.nan
    return values[i], defect


def energy(x, *args):
    return jnp.sum((step(x, *args)-x)**2)


# Reuse compiled kernels across gains of a given model and network size.
advance = jax.jit(step, static_argnums=4)
objective = jax.jit(jax.value_and_grad(energy), static_argnums=4)
jacobian = jax.jit(jax.jacfwd(step), static_argnums=4)


def diagnostics(states, epg, W, bias, rate, model):
    rows = []
    with jax.enable_x64():
        args = (jnp.asarray(W, float), jnp.asarray(bias, float), jnp.asarray(rate, float), model)
        move = partial(advance, W=args[0], bias=args[1], rate=args[2], model=model)
        for initial in states:
            fit = slow_point(initial, move, lambda x: objective(x, *args))
            x = fit.x
            contrast = np.ptp(x[epg])
            defect = distance = np.nan
            if np.isfinite(fit.fun) and np.isfinite(x).all():
                try:
                    multiplier, defect = tangent(np.asarray(jacobian(x, *args)), np.asarray(move(x))-x)
                    if multiplier != 0:
                        distance = abs(np.log(complex(multiplier)))
                except np.linalg.LinAlgError:
                    pass
            rows.append((contrast, distance, defect, fit.fun, fit.status))
    return np.asarray(rows)


def summarize(rows, floor, bound):
    contrast, distance, defect, energy_value, status = rows.T
    valid = len(rows) == K and np.isfinite(rows).all()
    return dict(tds=float(defect.mean()) if valid else np.nan,
                survives=bool(valid and contrast.min() >= floor and distance.max() <= bound),
                min_contrast=contrast.min(), max_log_distance=distance.max(),
                max_q=energy_value.max(), optimizer_warnings=int(np.count_nonzero(status)))


def analyze(template, phase, tid, epg, W, params, model):
    states = bumps(template, tid, phase)
    bias = params["b"][tid]
    rate = s.pilot.DT/jnp.exp(params["ltau"])[tid]
    return diagnostics(states, epg, W, bias, rate, model)


def calibrate(source):
    setting, hb, params, own = source[:4]
    net = s.htta.network(s.htta.inputs(hb, own), setting.model)
    trace = s.pilot.run(params, net, jnp.asarray(s.htta.ADAPT),
                        t_hold=s.grid.SETTLE+s.htta.LONG_STEPS, trace="states")
    tid, epg = np.asarray(hb["tid"]), np.asarray(hb["epg"])
    phase = phases(hb["counts"], epg)
    template = profile(np.asarray(trace[-1]), tid, phase)
    rows = analyze(template, phase, tid, epg, own, params, setting.model)
    floor, bound = rows[:, 0].min(), rows[:, 1].max()
    if not np.isfinite(rows).all() or floor <= 0:
        raise ValueError("Undefined hemibrain guard calibration")
    return template, floor, bound, rows
