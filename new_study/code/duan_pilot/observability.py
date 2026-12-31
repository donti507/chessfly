"""Structural projection and local activity observability (P0 design)."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from . import htta, search_confirm_design


def structural_gains(W_target, W_source, tid):
    """Closed-form per-type row projection; returns log g_hat in type order."""
    T, S, tid = np.asarray(W_target, float), np.asarray(W_source, float), np.asarray(tid)
    if T.shape != S.shape or T.shape != (len(tid), len(tid)):
        raise ValueError("Expected aligned square weights")
    g = []
    for k in range(int(tid.max()) + 1):
        rows = tid == k
        denom = np.sum(T[rows] ** 2)
        if denom == 0:
            raise ValueError(f"Zero target row-block norm for type {k}")
        g.append(np.sum(T[rows] * S[rows]) / denom)
    g = np.asarray(g)
    if not np.all(np.isfinite(g) & (g > 0)):
        raise ValueError("Projection outside the positive log-gain domain")
    return np.log(g)


def structural_residual(W_target, W_source, tid):
    """R_struct = ||diag(g_hat) W_T - W_S||_F / ||W_S||_F."""
    S, T = np.asarray(W_source, float), np.asarray(W_target, float)
    gain = np.exp(structural_gains(T, S, tid))[np.asarray(tid), None]
    return np.linalg.norm(gain * T - S) / np.linalg.norm(S)


def nonrepairable_share(W_target, W_source, tid):
    """rho; nan when W_T == W_S."""
    S, T = np.asarray(W_source, float), np.asarray(W_target, float)
    distance = np.linalg.norm(T - S)
    if distance == 0:
        return np.nan
    return structural_residual(T, S, tid) * np.linalg.norm(S) / distance


def synthetic_shift(W_source, tid, cell, rng, sigma, a):
    """Return W_target, generator log d (recovery target -log d), summary.

    In R and N-low the multiplier also acts on the anatomical input matrix.
    N-low block normalization uses |W|: for type-pair factors and type-constant
    transmitter signs, this is proportional to anatomical input in each block.
    """
    S, tid = np.asarray(W_source, float), np.asarray(tid)
    if cell in ("R-low", "R-high"):
        width = .3 if cell == "R-low" else 1.
        log_d = rng.uniform(-width, width, 6)
        multiplier = np.broadcast_to(np.exp(log_d[tid, None]), S.shape).copy()
        return S * multiplier, log_d, {"multiplier": multiplier}
    if cell == "N-low":
        multiplier = np.broadcast_to(np.exp(rng.normal(0, sigma, len(tid)))[:, None], S.shape).copy()
        before = search_confirm_design.type_blocks(np.abs(S), tid)
        after = search_confirm_design.type_blocks(np.abs(S * multiplier), tid)
        scale = np.divide(before, after, out=np.ones_like(before), where=after != 0)
        multiplier *= scale[np.ix_(tid, tid)]
        return S * multiplier, None, {"multiplier": multiplier}
    if cell == "N-high":
        log_c = rng.uniform(-a, a, 6)
        T = S * np.exp(log_c[tid])[None, :]
        moved = 0
        for k in range(6):
            for j in range(6):
                index = np.ix_(tid == k, tid == j)
                block = T[index].copy()
                values = block.ravel()
                edges = np.flatnonzero(values)
                n = int(.2 * len(edges))
                chosen = rng.choice(edges, n, replace=False)
                pool = np.concatenate((np.flatnonzero(values == 0), chosen))
                new_slots = rng.choice(pool, n, replace=False)
                old = values[chosen].copy()
                values[chosen] = 0
                values[new_slots] = old
                T[index] = block
                moved += n
        return T, None, {"log_c": log_c, "reshuffled_edges": moved}
    raise ValueError(f"Unknown shift cell {cell}")


@partial(jax.jit, static_argnames=("model",))
def activity_vector(log_gain, params, arrays, headings, model):
    W = htta.apply_gains(arrays["fixed_W"], arrays["tid"], log_gain)
    moments, finite = htta.moments(params, htta.network(dict(arrays, fixed_W=W), model), headings)
    return jnp.where(finite, moments.ravel(), jnp.nan)


def stats_jacobian(log_gain, params, arrays, headings, model, h=1e-4):
    """Central differences of 12 moments; for the independent check only."""
    with jax.enable_x64():
        l = np.asarray(log_gain, float)
        def column(e):
            plus = activity_vector(l + h * e, params, arrays, headings, model)
            minus = activity_vector(l - h * e, params, arrays, headings, model)
            return np.asarray(plus - minus) / (2 * h)
        return np.column_stack([column(e) for e in np.eye(6)])


def exact_stats_jacobian(log_gain, params, arrays, headings, model):
    """Exact derivative of the finite-time activity vector (Amendment 1)."""
    with jax.enable_x64():
        l = jnp.asarray(log_gain, dtype=jnp.float64)
        return np.asarray(jax.jacfwd(activity_vector, argnums=0)(l, params, arrays, headings, model))


@partial(jax.jit, static_argnames=("model",))
def activity_residual(log_gain, params, arrays, headings, reference, model):
    W = htta.apply_gains(arrays["fixed_W"], arrays["tid"], log_gain)
    excluded = reference < htta.MIN_SETPOINT
    moments, finite = htta.moments(params, htta.network(dict(arrays, fixed_W=W), model),
                                   headings, exclude_std=excluded[1])
    relative = jnp.where(excluded, 0., moments - reference) / jnp.where(excluded, 1., reference)
    return jnp.where(finite, (relative * jnp.array([1., np.sqrt(.5)])[:, None]).ravel(), jnp.nan)


def local_recovery(params, arrays, headings, reference, model):
    """Fit the HTTA residual from zero; return log-gains, cond(J), success (A only)."""
    if model != "A":
        raise ValueError("Amendment 2 restricts local recovery to model A")
    with jax.enable_x64():
        def residual(l):
            return np.asarray(activity_residual(l, params, arrays, headings, reference, model))
        def jacobian(l):
            return np.asarray(jax.jacfwd(activity_residual, argnums=0)(
                jnp.asarray(l, dtype=jnp.float64), params, arrays, headings, reference, model))
        fit = least_squares(residual, np.zeros(6), jac=jacobian, method="trf",
                            xtol=1e-12, ftol=1e-12, gtol=1e-12)
        J = exact_stats_jacobian(fit.x, params, arrays, headings, model)
    return fit.x, float(np.linalg.cond(J)), bool(fit.success)


def observability_index(log_gain, params, arrays, headings, model, grad_F, rtol=1e-3):
    """Fraction of the functional gradient in weakly observed directions of exact J (A only)."""
    if model != "A":
        raise ValueError("Amendment 2 restricts the observability index to model A")
    J = exact_stats_jacobian(log_gain, params, arrays, headings, model)
    _, s, Vh = np.linalg.svd(J, full_matrices=True)
    norm = np.linalg.norm(grad_F)
    if norm == 0:
        return np.nan
    if s.size == 0 or s[0] == 0:
        return 1.
    weak = np.pad(s, (0, len(Vh) - len(s))) < rtol * s[0]
    return np.linalg.norm(Vh[weak] @ grad_F) / norm
