"""EXPLORATORY Gemini claims; model A seed 0 only, no evaluation-based fitting."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import (confirm_design, grid, grid_fit, htta, htta_report, observability,
               pilot, runner, scoring)

LABEL = "EXPLORATORY"
D_VALUES = (0., .1, .2, .4, .8)
DRAWS = tuple(range(6))
OLD_SHA = "43a78217f5e00372834cdd3b971d699cc50b9f9d852db9635f92b8de296233ff"
TYPES = tuple(pilot.TYPES)
ER = TYPES.index("ER")


def pen_gain(d):
    gain = np.zeros(len(TYPES))
    gain[TYPES.index("PEN_a")] = d
    gain[TYPES.index("PEN_b")] = -d
    return gain


def random_gain(d, k):
    direction = np.random.Generator(np.random.PCG64(60_000+k)).standard_normal(len(TYPES))
    return direction / np.linalg.norm(direction) * np.linalg.norm(pen_gain(d))


@jax.jit
def htta_loss(gain, params, arrays, cues, reference):
    return htta.objective(gain, params, htta.network(arrays, "A"), cues, reference, True)


def evaluate(gain, setting, net, params, W, controls):
    # All heading data are confined to the existing evaluation path.
    items, _ = grid_fit.measure(setting, net, params,
                                htta.apply_gains(W, net["tid"], jnp.asarray(gain)))
    rows = pd.DataFrame([dict(condition="gain", start=i, **scoring.score(item, controls[i]))
                         for i, item in enumerate(items)])
    summary = htta_report.summarize(rows, pd.DataFrame([dict(condition="gain", status="ok")]),
                                   include_gap=False).iloc[0]
    changes = np.asarray([item["native_change"] if not item["diverged"] else np.nan
                          for item in items], dtype=float)
    defined = np.isfinite(changes)
    return dict(intact_pct=float(summary.intact_pct), eligible_cues=int(summary.eligible),
                eval_cues=len(items), heading_cues=int(defined.sum()),
                mean_abs_heading_deg=float(np.degrees(np.abs(changes[defined])).mean())
                if defined.any() else np.nan,
                eval_diverged=sum(bool(item["diverged"]) for item in items))


def test1_decision(table):
    """Apply the frozen criterion without optimizing any direction."""
    result = table.copy()
    pen = result.loc[result.direction.eq("PEN")]
    baseline = pen.loc[pen.d.eq(0), "intact_pct"]
    if len(baseline) != 1 or not np.isfinite(baseline.iloc[0]):
        return result, "INCOMPLETE"
    result["intact_drop_pp"] = baseline.iloc[0]-result.intact_pct
    result["random_median_loss"] = result.d.map(
        result.loc[result.direction.eq("random")].groupby("d").htta_loss.median())
    result["criterion_met"] = (result.direction.eq("PEN") & (result.htta_loss <= .05)
        & ((result.intact_drop_pp >= 20) | (result.mean_abs_heading_deg >= 45))
        & (result.random_median_loss > result.htta_loss))
    complete = (len(result) == 55 and len(pen) == 5
                and all(len(result.loc[result.d.eq(d) & result.direction.eq("random")]) == 10
                        for d in D_VALUES)
                and np.isfinite(result[["htta_loss", "intact_pct", "mean_abs_heading_deg"]]).all().all())
    verdict = "CONFIRMED" if complete and result.criterion_met.any() else "REJECTED" if complete else "INCOMPLETE"
    return result, verdict


def run_test1(params, net, W, headings, out):
    start = perf_counter()
    setting = confirm_design.setting("A")
    arrays = htta.inputs(net, W)
    reference, finite = htta.setpoints(params, arrays, headings, "A")
    if not bool(finite):
        raise FloatingPointError("Nonfinite source HTTA set points")
    controls, _ = grid_fit.measure(setting, net, params, W)
    rows = []
    for d in D_VALUES:
        for name, k, gain in [("PEN", -1, pen_gain(d))] + [
                ("random", k, random_gain(d, k)) for k in range(10)]:
            t = perf_counter()
            loss = float(htta_loss(jnp.asarray(gain), params, arrays, headings, reference))
            outcome = evaluate(gain, setting, net, params, W, controls)
            row = dict(label=LABEL, model="A", seed=0, d=d, direction=name, random_index=k,
                       log_gain_norm=float(np.linalg.norm(gain)),
                       **{f"gain_{name}": float(value) for name, value in zip(TYPES, gain)},
                       htta_loss=loss, **outcome, seconds=perf_counter()-t)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/"test1.csv", index=False)
            print("Test 1", d, name, k, "HTTA", loss, "intact", outcome["intact_pct"],
                  "mean abs change", outcome["mean_abs_heading_deg"], flush=True)
    table, verdict = test1_decision(pd.DataFrame(rows))
    table.to_csv(out/"test1.csv", index=False)
    return table, verdict, perf_counter()-start


def cue_er_moments(states, tid, exclude_std=False):
    """Cue-window ER population moments across time, adaptation cues and cells."""
    cue = states[:pilot.T_CUE]
    membership = (tid == ER).astype(cue.dtype)
    count = membership.sum()
    mean = cue.mean((0, 1)) @ membership / count
    variance = ((cue-mean)**2).mean((0, 1)) @ membership / count
    return jnp.stack((mean, jnp.sqrt(jnp.where(exclude_std, 1., variance))))


@jax.jit
def augmented_vector(gain, params, arrays, headings, exclude_hold_std, exclude_er_std):
    W = htta.apply_gains(arrays["fixed_W"], arrays["tid"], gain)
    states = pilot.run(params, htta.network(dict(arrays, fixed_W=W), "A"), headings,
                       t_hold=grid.SETTLE+htta.LONG_STEPS, trace="states")
    hold = htta.activity_stats(states, arrays["tid"], True, exclude_hold_std)
    cue = cue_er_moments(states, arrays["tid"], exclude_er_std)
    vector = jnp.concatenate((hold.ravel(), cue))
    return jnp.where(jnp.isfinite(states).all(), vector, jnp.nan)


def weighted_residual(moment, reference):
    excluded = reference < htta.MIN_SETPOINT
    weights = jnp.asarray([1.]*6+[np.sqrt(.5)]*6+[1., np.sqrt(.5)], dtype=moment.dtype)
    return jnp.where(excluded, 0., moment-reference) / jnp.where(excluded, 1., reference) * weights


@jax.jit
def augmented_residual(gain, params, arrays, headings, reference):
    excluded = reference < htta.MIN_SETPOINT
    moment = augmented_vector(gain, params, arrays, headings, excluded[6:12], excluded[13])
    return weighted_residual(moment, reference)


# Compile the exact residual derivative once rather than rebuilding the AD
# transform inside each TRF iteration. Solver, residual and tolerances unchanged.
residual_jacobian = jax.jit(jax.jacfwd(augmented_residual, argnums=0))
raw_jacobian = jax.jit(jax.jacfwd(augmented_vector, argnums=0))


def raw_vector(gain, params, arrays, headings):
    return augmented_vector(gain, params, arrays, headings,
                            jnp.zeros(6, dtype=bool), False)


def recovery(params, arrays, headings, reference):
    with jax.enable_x64():
        def residual(gain):
            return np.asarray(augmented_residual(jnp.asarray(gain, dtype=jnp.float64),
                                                 params, arrays, headings, reference))

        def jacobian(gain):
            return np.asarray(residual_jacobian(jnp.asarray(gain, dtype=jnp.float64),
                                                params, arrays, headings, reference))

        return least_squares(residual, np.zeros(6), jac=jacobian, method="trf",
                             xtol=1e-12, ftol=1e-12, gtol=1e-12)


def condition_metrics(J, Jplus):
    _, singular, Vh = np.linalg.svd(J, full_matrices=False)
    vector = Vh[-1]
    cond = float(np.linalg.cond(J.T @ J))
    cond_plus = float(np.linalg.cond(Jplus.T @ Jplus))
    with np.errstate(invalid="ignore", divide="ignore"):
        drop = float(np.divide(cond, cond_plus))
    return cond, cond_plus, drop, singular, vector, TYPES[int(np.argmax(np.abs(vector)))]


def test3_decision(table):
    if (len(table) != 6 or set(table.draw) != set(DRAWS)
            or table[["cond_gram_M", "cond_gram_Mplus", "condition_drop"]].isna().any().any()):
        return "INCOMPLETE"
    focus = table.loc[table.draw.isin((1, 3))]
    return "CONFIRMED" if (focus.dominant_type.eq("ER") & (focus.condition_drop >= 10)).all() else "REJECTED"


def run_test3(params, net, W, headings, out):
    start = perf_counter()
    # The P0 map was evaluated with float64 effective weights and gain points,
    # retaining the original cached parameters/angles/cues at their saved dtype.
    W = np.asarray(W, dtype=float)
    arrays = htta.inputs(net, W)
    tid = np.asarray(net["tid"])
    rows = []
    with jax.enable_x64():
        reference = raw_vector(jnp.zeros(6, dtype=jnp.float64), params, arrays, headings)
        for draw in DRAWS:
            t = perf_counter()
            rng = np.random.Generator(np.random.PCG64(40_000+draw))
            target, log_d, _ = observability.synthetic_shift(W, tid, "R-low", rng, None, None)
            true = -log_d
            target_arrays = dict(arrays, fixed_W=target)
            true_jax = jnp.asarray(true, dtype=jnp.float64)
            J = observability.exact_stats_jacobian(true_jax, params, target_arrays, headings, "A")
            Jplus = np.asarray(raw_jacobian(true_jax, params, target_arrays, headings,
                                             jnp.zeros(6, dtype=bool), False))
            same = float(np.max(np.abs(Jplus[:12]-J)))
            cond, cond_plus, drop, singular, vector, dominant = condition_metrics(J, Jplus)
            row = dict(label=LABEL, model="A", seed=0, cell="R-low", draw=draw,
                       cond_gram_M=cond, cond_gram_Mplus=cond_plus, condition_drop=drop,
                       dominant_type=dominant, jacobian_prefix_max_abs_diff=same,
                       **{f"v6_{name}": float(value) for name, value in zip(TYPES, vector)},
                       **{f"singular_{i+1}": float(value) for i, value in enumerate(singular)},
                       **{f"true_gain_{name}": float(value) for name, value in zip(TYPES, true)})
            print("Test 3", draw, "Gram conditions", cond, cond_plus, "drop", drop,
                  "dominant", dominant, "recovering", flush=True)
            fit = recovery(params, target_arrays, headings, reference)
            row.update(**{f"recovered_gain_{name}": float(value) for name, value in zip(TYPES, fit.x)},
                       max_recovery_error=float(np.max(np.abs(fit.x-true))), solver_success=bool(fit.success),
                       solver_status=int(fit.status), solver_message=str(fit.message), nfev=int(fit.nfev),
                       njev=int(fit.njev) if fit.njev is not None else None, seconds=perf_counter()-t)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/"test3.csv", index=False)
            print("Test 3", draw, "recovery error", row["max_recovery_error"],
                  "success", fit.success, "nfev", fit.nfev, "seconds", row["seconds"], flush=True)
    table = pd.DataFrame(rows)
    return table, test3_decision(table), perf_counter()-start


def read_source(cache):
    """Require the completed A/0 checkpoint; never train in this entry point."""
    setting = confirm_design.setting("A")
    folder = cache/"A"/"0"
    path = folder/"snapshot.npz"
    if not path.is_file():
        raise FileNotFoundError("Required A seed-0 checkpoint unavailable")
    with np.load(path, allow_pickle=False) as data:
        if int(data["seed"]) != 0 or str(data["setting"]) != json.dumps(asdict(setting), sort_keys=True):
            raise ValueError("Wrong checkpoint identity")
    hb, = runner.load_networks(runner.ARCHIVE, cache/"network", ("hemibrain",))
    net = grid_fit.configured(hb, setting)
    params = grid_fit.restore_fit(folder)
    W = pilot.weights(params, net)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return params, net, W, sha


def verify_diagnostic(params, net, W, headings, path):
    """Recompute the original P0c h=1e-4 diagnostics on the six relevant draws."""
    old = pd.read_csv(path)
    old = old.loc[np.isclose(old.h, 1e-4, rtol=0., atol=1e-12)].set_index("draw")
    arrays = htta.inputs(net, np.asarray(W, dtype=float))
    rows = []
    with jax.enable_x64():
        for draw in DRAWS:
            l = np.random.Generator(np.random.PCG64(40_000+draw)).uniform(-.3, .3, 6)
            J = observability.exact_stats_jacobian(l, params, arrays, headings, "A")
            fd = observability.stats_jacobian(l, params, arrays, headings, "A", h=1e-4)
            err = float(np.linalg.norm(fd-J)/np.linalg.norm(J))
            vector = np.asarray(observability.activity_vector(l, params, arrays, headings, "A"))
            applied = htta.apply_gains(arrays["fixed_W"], arrays["tid"], jnp.asarray(l))
            states = np.asarray(pilot.run(params, htta.network(dict(arrays, fixed_W=applied), "A"),
                                           headings, t_hold=grid.SETTLE+htta.LONG_STEPS, trace="states"))
            std = float(vector[6:].min())
            residual = float(np.max(np.abs(states[-1]-states[-2])))
            values = np.asarray([err, std, residual])
            expected = old.loc[draw, ["relative_error", "min_type_std", "settle_residual"]].to_numpy(dtype=float)
            match = bool(np.isclose(values[0], expected[0], rtol=1e-4, atol=1e-10)
                         and np.allclose(values[1:], expected[1:], rtol=1e-6, atol=1e-8))
            rows.append(dict(draw=draw, fd_error=err, prior_fd_error=expected[0], min_std=std,
                             prior_min_std=expected[1], settle_residual=residual,
                             prior_settle_residual=expected[2], match=match))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--source-training-seconds", type=float, required=True)
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    start = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    params, net, W, sha = read_source(args.cache)
    headings = jnp.asarray(htta.cues())
    t = perf_counter()
    comparison = verify_diagnostic(params, net, W, headings, args.diagnostic)
    verify_seconds = perf_counter()-t
    verification = comparison.to_string(index=False)
    print("Source SHA256", sha, "prior", OLD_SHA, "byte-identical", sha == OLD_SHA, flush=True)
    print("P0 diagnostic comparison\n"+verification, flush=True)
    summary = [LABEL+" — Gemini tests, A seed 0 only, CPU",
               f"Source reconstructed with explicit authorization; source training seconds: {args.source_training_seconds}",
               f"Source snapshot SHA256: {sha}; prior: {OLD_SHA}; byte-identical: {sha == OLD_SHA}",
               f"Prior P0 diagnostic comparison (h=1e-4; verification seconds {verify_seconds:.3f}):",
               verification, "Verification tolerances: FD relative error rtol=1e-4, atol=1e-10; std/residual rtol=1e-6, atol=1e-8."]
    if not comparison.match.all():
        summary.append("INCOMPLETE — reconstructed source does not match the recorded P0 diagnostics; no tests run.")
        (args.out/"summary.txt").write_text("\n".join(summary)+"\n")
        raise RuntimeError("Source diagnostic mismatch")
    table1, verdict1, sec1 = run_test1(params, net, W, headings, args.out)
    pen = table1.loc[table1.direction.eq("PEN")]
    summary += [f"Test 1: {verdict1}; seconds {sec1:.3f}",
                pen[["d", "htta_loss", "intact_pct", "intact_drop_pp", "mean_abs_heading_deg",
                     "random_median_loss", "criterion_met"]].to_string(index=False)]
    (args.out/"summary.txt").write_text("\n".join(summary)+"\n")
    table3, verdict3, sec3 = run_test3(params, net, W, headings, args.out)
    summary += [f"Test 3: {verdict3}; seconds {sec3:.3f}",
                table3[["draw", "cond_gram_M", "cond_gram_Mplus", "condition_drop", "dominant_type",
                        "max_recovery_error", "solver_success", "nfev"]].to_string(index=False),
                "Condition numbers and singular vectors evaluated at true gains; prior P0b at fitted gains.",
                f"Total CPU wall seconds for diagnostic and both tests: {perf_counter()-start:.3f}",
                "No seeds 40–49, GPU or Kaggle; earlier files untouched.",
                "AI-use disclosure: ChatGPT implemented and ran the exploratory tests specified by MD Ali Ashraf Yad."]
    report = "\n".join(summary)+"\n"
    (args.out/"summary.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
