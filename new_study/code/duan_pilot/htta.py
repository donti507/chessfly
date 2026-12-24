"""HTTA v1. Unsupervised objectives have access to activity only."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import grid, pilot
from x1_bumploss_types import LONG_STEPS

LABEL = "HTTA v1, settings fixed before results"
PARTS = {"H1": ("A", "C"), "H2": ("B", "D")}
ADAPT = -np.pi + (2*np.arange(16) + .5) * (2*np.pi / grid.HEADINGS)
MIN_SETPOINT = 1e-6
STEPS = 200
LR = .03
PLAIN = "no_refit"
STATIC = "CTIN-static"
ORACLE = "oracle"
VARIANTS = {"HTTA-6-mean": (6, False), "HTTA-6-meanstd": (6, True),
            "HTTA-36-mean": (36, False)}
METHODS = (PLAIN, STATIC, *VARIANTS, ORACLE)


def cues(check=None):
    if check is None:
        return ADAPT.copy()
    return (ADAPT - check["rotation_rad"]) * (-1 if check["mirrored"] else 1)


def apply_gains(W, tid, log_gain):
    """Rows are postsynaptic. Scale the recurrent input, leaving bias and cue alone."""
    if log_gain.shape == (6,):
        factors = jnp.exp(log_gain)[tid, None]
    elif log_gain.shape == (6, 6):
        factors = jnp.exp(log_gain)[tid[:, None], tid[None, :]]
    else:
        raise ValueError("Expected 6 postsynaptic or 36 post-by-pre gains")
    return W * factors


def activity_stats(states, tid, meanstd=True, exclude_std=None):
    """Population moments across hold steps, adaptation cues and cells of a type."""
    hold = states[pilot.T_CUE + grid.SETTLE:]
    if hold.shape[0] != LONG_STEPS:
        raise ValueError("Expected exactly 200 hold samples")
    membership = jax.nn.one_hot(tid, len(pilot.TYPES))
    counts = membership.sum(0)
    means = hold.mean((0, 1)) @ membership / counts
    if not meanstd:
        return means[None, :]
    centered = hold - means[tid]
    variance = (centered * centered).mean((0, 1)) @ membership / counts
    if exclude_std is not None:
        # Keep the derivative of sqrt(0) out of excluded std terms.
        variance = jnp.where(exclude_std, 1., variance)
    return jnp.stack((means, jnp.sqrt(variance)))


def moments(params, net, headings, meanstd=True, exclude_std=None):
    # The states branch returns before the task readout in pilot.run.
    states = pilot.run(params, net, headings, t_hold=grid.SETTLE + LONG_STEPS, trace="states")
    return activity_stats(states, net["tid"], meanstd, exclude_std), jnp.isfinite(states).all()


def relative_loss(stats, reference, meanstd):
    def term(i):
        excluded = reference[i] < MIN_SETPOINT
        residual = jnp.where(excluded, 0., stats[i] - reference[i])
        denominator = jnp.where(excluded, 1., reference[i])
        return jnp.square(residual / denominator).sum()
    return term(0) + .5 * term(1) if meanstd else term(0)


def objective(log_gain, params, net, headings, reference, meanstd):
    """Only log_gain is differentiated. Neither targets nor a decoded angle enter."""
    W = apply_gains(net["fixed_W"], net["tid"], log_gain)
    exclude_std = reference[1] < MIN_SETPOINT if meanstd else None
    stats, finite = moments(params, dict(net, fixed_W=W), headings, meanstd, exclude_std)
    value = relative_loss(stats, reference, meanstd)
    return jnp.where(finite, value, jnp.nan)


def inputs(net, W):
    return dict(fixed_W=W, tid=net["tid"], epg=net["epg"], ang=net["ang"])


def network(arrays, model):
    return dict(arrays, N=arrays["fixed_W"].shape[0], model=model)


@partial(jax.jit, static_argnames=("model",))
def setpoints(params, arrays, headings, model):
    return moments(params, network(arrays, model), headings)


def adam_step(gain, state, step, value, grad):
    gain, state = pilot.adam(gain, grad, state, LR, step)
    return gain, state, value, pilot.finite_tree((value, grad, gain, state, jnp.exp(gain)))


@partial(jax.jit, static_argnames=("model", "meanstd"))
def adapt_step(gain, state, step, params, arrays, headings, reference, model, meanstd):
    value, grad = jax.value_and_grad(objective)(
        gain, params, network(arrays, model), headings, reference, meanstd)
    return adam_step(gain, state, step, value, grad)


@partial(jax.jit, static_argnames=("model",))
def oracle_step(gain, state, step, params, arrays, headings, model):
    """Supervised comparator only. Use the existing training horizon and objective."""
    def supervised(g):
        W = apply_gains(arrays["fixed_W"], arrays["tid"], g)
        return pilot.loss(params, dict(network(arrays, model), fixed_W=W), headings)
    value, grad = jax.value_and_grad(supervised)(gain)
    return adam_step(gain, state, step, value, grad)
