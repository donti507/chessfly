"""Shared S1 primitives reused from PR #28 screens.py; S1_V2.md fixes the v2 protocol."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

import json
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from . import (confirm_design as design, duan_baseline as duan, grid, grid_fit,
               htta, htta_report, observability, pilot, runner, scoring,
               search_confirm_design as search, search_confirm_fit, stats,
               tta_baselines as baselines)

LABEL = "EXPLORATORY S1 v2"
TARGETS = design.TARGETS
MODELS = ("A",)
FAMILIES = tuple(f"F{i}" for i in range(1, 7))
BUDGET = 25
PLAIN, HTTA, DUAN, RANDOM, ORACLE = "none", "HTTA-search", "Duan-HOLD", "random", "oracle-best-of-25"
S1, S2, S3 = "S1", "S2", "S3"
COMPARATORS = (PLAIN, HTTA, DUAN, RANDOM, ORACLE)
GAINS = tuple(f"gain_{i}" for i in range(6))
SHAPES = ("vector_length", "circular_variance", "half_max_width", "peak_count")
FEATURES = tuple(f"{name}_{t}" for name in ("mean", "std", "relative_mean", "relative_std")
                 for t in pilot.TYPES) + SHAPES
LEAKY = ("leaky_change", "leaky_norm_ratio", "leaky_shape_corr", "leaky_peaks")
SCORE = {HTTA: "htta_score", DUAN: "duan_score", RANDOM: "random_score",
         S1: "prediction", S2: "shape_score", S3: "htta_score"}
START = pilot.T_CUE + grid.SETTLE
KEY = ["model", "seed", "target"]


def relative_residual(moment, reference):
    moment, reference = np.asarray(moment, float), np.asarray(reference, float)
    excluded = reference < htta.MIN_SETPOINT
    return np.where(excluded, 0., moment - reference) / np.where(excluded, 1., reference)


def _positive_log_ratio(a, b):
    a, b = np.asarray(a), np.asarray(b)
    good = (a > 0) & (b > 0)
    return float(np.median(np.abs(np.log(b[good] / a[good])))) if good.any() else np.nan


def wiring_calibration(source, targets, checks):
    """Use matched anatomical counts only, with post-by-pre orientation.

    Magnitudes match median absolute log changes (uniform width = 2*median,
    normal sigma = median/.67449); edge rates match observed occupancy changes.
    """
    rows = []
    for target in TARGETS:
        if target not in targets or checks[target].get("status") != "aligned":
            raise ValueError(f"Missing wiring calibration target: {target}")
        net = targets[target]
        pairs = np.asarray(checks[target]["target_to_source"])
        S = np.asarray(source["counts"], float).T[np.ix_(pairs, pairs)]
        T = np.asarray(net["counts"], float).T
        tid = np.asarray(net["tid"])
        src, dst = S > 0, T > 0
        lost = src & ~dst
        added = ~src & dst
        displacement = sum(min(lost[np.ix_(tid == i, tid == j)].sum(),
                               added[np.ix_(tid == i, tid == j)].sum())
                           for i in range(6) for j in range(6))
        rows.append(dict(target=target,
                         F1=2*_positive_log_ratio(grid.block_totals(S, tid).sum(1),
                                                  grid.block_totals(T, tid).sum(1)),
                         F2=_positive_log_ratio(S.sum(1), T.sum(1))/.6744897501960817,
                         F3=_positive_log_ratio(S.sum(0), T.sum(0))/.6744897501960817,
                         F4=lost.sum()/src.sum() if src.any() else np.nan,
                         F5=added.sum()/(~src).sum() if (~src).any() else np.nan,
                         F6=displacement/src.sum() if src.any() else np.nan))
    table = pd.DataFrame(rows)
    if not np.isfinite(table[list(FAMILIES)].to_numpy()).all():
        raise ValueError("Undefined wiring calibration; retain missing measurements")
    settings = table[list(FAMILIES)].median().to_dict()
    return settings, table


def _rewire(C, tid, rate, rng):
    result = C.copy()
    for i in range(6):
        for j in range(6):
            index = np.ix_(tid == i, tid == j)
            block = result[index].copy()
            flat = block.ravel()
            edges = np.flatnonzero(flat)
            n = int(rate*len(edges))
            chosen = rng.choice(edges, n, replace=False)
            pool = np.concatenate((np.flatnonzero(flat == 0), chosen))
            slots = rng.choice(pool, n, replace=False)
            values = flat[chosen].copy()
            flat[chosen] = 0
            flat[slots] = values
            result[index] = block
    return result


def synthetic_shift(C, tid, family, rng, magnitude):
    """Unsigned anatomical counts; source transmitter signs stay unchanged."""
    C, tid = np.asarray(C, float), np.asarray(tid)
    if family not in FAMILIES or not np.isfinite(magnitude) or magnitude < 0:
        raise ValueError("Invalid shift family or magnitude")
    if family in ("F4", "F5", "F6") and magnitude > 1:
        raise ValueError("Invalid Bernoulli or rewiring rate")
    if family == "F1":
        # R-high supplies the fixed six uniform log scales [-1,1].
        _, log_d, _ = observability.synthetic_shift(C, tid, "R-high", rng, None, None)
        return C * np.exp(magnitude*log_d[tid, None])
    if family == "F2":
        return C * np.exp(rng.normal(0, magnitude, len(tid)))[:, None]
    if family == "F3":
        return C * np.exp(rng.normal(0, magnitude, len(tid)))[None, :]
    if family == "F4":
        return np.where((C > 0) & (rng.random(C.shape) < magnitude), 0., C)
    if family == "F5":
        result = C.copy()
        added = (C == 0) & (rng.random(C.shape) < magnitude)
        # Match empirical positive synapse weights within the type block.
        for i in range(6):
            for j in range(6):
                index = np.ix_(tid == i, tid == j)
                block = result[index].copy()
                mask = added[index]
                weights = C[index][C[index] > 0]
                if not weights.size:
                    weights = C[C > 0]
                if mask.any() and not weights.size:
                    raise ValueError("No empirical positive synapse weights")
                block[mask] = rng.choice(weights, size=mask.sum(), replace=True)
                result[index] = block
        return result
    return _rewire(C, tid, magnitude, rng)


def shape_statistics(window, epg, angles):
    """Instantaneous angular shapes, averaged across time and adaptation samples.

    Rectify rates as in the v3 profile convention; integrate half-height
    angular width by linear interpolation on the circular anatomical grid.
    """
    x = np.maximum(np.asarray(window, float)[..., np.asarray(epg)], 0.)
    angle = np.mod(np.asarray(angles, float), 2*np.pi)
    unique, inverse = np.unique(angle, return_inverse=True)
    total = x.sum(axis=-1)
    valid = np.isfinite(x).all(axis=-1) & (total > 0)
    if len(unique) < 3 or not valid.all():
        return np.full(4, np.nan), int((~valid).sum()) if len(unique) >= 3 else int(valid.size)
    vector = np.abs(x @ np.exp(1j*angle))/total
    vector = np.clip(vector, 0., 1.)
    profile = np.stack([x[..., inverse == i].mean(axis=-1) for i in range(len(unique))], axis=-1)
    nxt = np.roll(profile, -1, axis=-1)
    prev = np.roll(profile, 1, axis=-1)
    half = .5*profile.max(axis=-1, keepdims=True)
    left, right = profile >= half, nxt >= half
    crossing = np.divide(np.abs(profile-half), np.abs(nxt-profile),
                         out=np.zeros_like(profile), where=nxt != profile)
    frac = np.where(left & right, 1., np.where(left & ~right, crossing,
                    np.where(~left & right, 1.-crossing, 0.)))
    intervals = np.mod(np.roll(unique, -1)-unique, 2*np.pi)
    width = (frac*intervals).sum(axis=-1)
    peaks = ((profile > prev) & (profile >= nxt)).sum(axis=-1)
    return np.array([vector.mean(), (1.-vector).mean(), width.mean(), peaks.mean()]), 0


def allowed_features(window, tid, epg, angles, reference):
    """Only post-settle adaptation activity and anatomical angular positions."""
    window, tid = np.asarray(window, float), np.asarray(tid)
    if window.ndim != 3 or len(window) != htta.LONG_STEPS:
        raise ValueError("Expected the HTTA 200-sample activity window")
    moments = np.array([[window[..., tid == k].mean() for k in range(6)],
                        [window[..., tid == k].std() for k in range(6)]])
    residual = relative_residual(moments, reference)
    shape, undefined = shape_statistics(window, epg, angles)
    return np.concatenate((moments.ravel(), residual.ravel(), shape)), undefined


def shape_loss(shape, reference):
    if not np.isfinite(reference).all() or not np.isfinite(shape).all():
        return np.nan
    return float(np.square(relative_residual(shape, reference)).sum())


def leaky_features(rows):
    """LEAKY UPPER BOUND only: evaluation-derived scorer outputs, never allowed features."""
    return dict(zip(LEAKY, (rows.drift_deg.abs().mean(), rows.epg_norm_ratio.mean(),
                            rows.shape_corr.mean(), rows.n_peaks.mean())))


@partial(jax.jit, static_argnames=("model",))
def _candidate_activity(gain, params, arrays, cues, reference, C, model, m0):
    W = htta.apply_gains(arrays["fixed_W"], arrays["tid"], gain)
    net = htta.network(dict(arrays, fixed_W=W), model)
    states = pilot.run(params, net, cues, t_hold=grid.SETTLE+htta.LONG_STEPS, trace="states")
    moments = htta.activity_stats(states, net["tid"], True, reference[1] < htta.MIN_SETPOINT)
    losses = duan.loss_terms(states[pilot.T_CUE-1:], gain, net["tid"], net["epg"], net["ang"], C)
    return (states[START:], htta.relative_loss(moments, reference, True),
            losses[0]+losses[1]+losses[2]+duan.REG_WEIGHT*(losses[3]+losses[4]),
            baselines.guard(states, net["epg"], m0))


def source_reference(params, hb, W, model):
    arrays = htta.inputs(hb, W)
    cues = jnp.asarray(htta.ADAPT)
    ref, finite = htta.setpoints(params, arrays, cues, model)
    if not bool(finite):
        ref = jnp.full((2, 6), jnp.nan)
    states = pilot.run(params, htta.network(arrays, model), cues,
                       t_hold=grid.SETTLE+htta.LONG_STEPS, trace="states")
    shape, undefined = shape_statistics(np.asarray(states[START:]), hb["epg"], hb["ang"])
    return ref, shape, undefined


def candidate_table(starts, params, arrays, cues, C, reference, source_shape, model, m0):
    rows = []
    for i, gain in enumerate(starts):
        t = perf_counter()
        window, hl, dl, flags = _candidate_activity(jnp.asarray(gain), params, arrays, cues,
                                                     reference, C, model, m0)
        features, undefined = allowed_features(window, arrays["tid"], arrays["epg"],
                                                arrays["ang"], reference)
        finite, burst, collapse = map(bool, flags)
        sl = shape_loss(features[-4:], source_shape)
        rows.append(dict(candidate=i, **dict(zip(GAINS, gain)), **dict(zip(FEATURES, features)),
                         undefined_shape_samples=undefined, finite=finite, burst=burst,
                         collapsed=collapse, htta_score=-float(hl), duan_score=-float(dl),
                         shape_score=-(float(hl)+sl), forward_evals=1, backward_evals=0,
                         seconds=perf_counter()-t))
    return pd.DataFrame(rows)


def guard_mask(table):
    return table.finite & ~table.burst & ~table.collapsed


def select(table, starts, method):
    """Every shared selector is passed the exact same candidate array."""
    if not np.array_equal(table[list(GAINS)].to_numpy(), starts):
        raise ValueError("Candidate table and shared array differ")
    column = SCORE[method]
    selection = search.Selection()
    for i, row in enumerate(table.itertuples(index=False)):
        selection.consider(i, starts[i], -getattr(row, column), row.finite, row.burst, row.collapsed)
    gain, meta = selection.result()
    return gain, meta


def new_predictor():
    return HistGradientBoostingRegressor()


def predict(model, table, columns=FEATURES):
    result = np.full(len(table), np.nan)
    good = np.isfinite(table[list(columns)]).all(axis=1)
    if good.any():
        result[good] = model.predict(table.loc[good, list(columns)].to_numpy())
    return result


def rank_correlation(score, intact):
    score, intact = np.asarray(score, float), np.asarray(intact, float)
    good = np.isfinite(score) & np.isfinite(intact)
    x, y = score[good], intact[good]
    if len(x) < 2 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan
    return float(spearmanr(x, y).statistic)


def correlation_summary(detail, field):
    rows = []
    for name, group in [(n, g) for n, g in detail.groupby(field)] + [("pooled", detail)]:
        rows.append({field: name, "mean_spearman": group.spearman.mean(),
                     "valid": int(group.spearman.count()), "undefined": int(group.spearman.isna().sum())})
    return pd.DataFrame(rows)


def paired_bootstrap(table, method, comparator, models, seeds, targets=TARGETS):
    expected = pd.MultiIndex.from_product([seeds, models, targets],
                                          names=["seed", "model", "target"])
    data = table.loc[table.method.isin([method, comparator])]
    rates = data.pivot(index=["seed", "model", "target"], columns="method",
                       values="intact_pct").reindex(index=expected, columns=[method, comparator])
    diff = (rates[method]-rates[comparator]).to_numpy(dtype=float).reshape(len(seeds), len(models), len(targets))
    missing = rates.index[~np.isfinite(rates).all(axis=1)]
    # Equal weight for each model, even when a descriptive grid is incomplete.
    sums = np.nansum(diff, axis=2)
    counts = np.isfinite(diff).sum(axis=2)
    per_model = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    rng = np.random.Generator(np.random.PCG64(search.RANDOM_STATE))
    sampled = rng.integers(len(seeds), size=(search.DRAWS, len(seeds)))
    indices = np.vstack([np.arange(len(seeds)), sampled])
    # Reuse stats' paired whole-seed mean convention after target averaging.
    by_model = [stats.estimate(np.full_like(per_model[:, i:i+1], np.nan),
                               per_model[:, i:i+1], indices)[1] for i in range(len(models))]
    means = np.mean(by_model, axis=0)
    valid = means[1:][np.isfinite(means[1:])]
    lo, hi = np.percentile(valid, [2.5, 97.5], method="linear") if valid.size else (np.nan, np.nan)
    return dict(method=method, comparator=comparator, models="+".join(models),
                estimate=means[0], lower_95=lo, upper_95=hi, draws=search.DRAWS,
                undefined_draws=search.DRAWS-len(valid), complete=not len(missing),
                missing=[dict(zip(expected.names, key)) for key in missing])


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    grid_fit.save_csv(frame.assign(run_label=LABEL), path)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def begin_attempt(folder, done):
    """An incomplete start consumes one of the initial attempt + two reruns."""
    folder.mkdir(parents=True, exist_ok=True)
    if done.exists():
        return False
    log = folder/"attempts.jsonl"
    count = len(log.read_text().splitlines()) if log.exists() else 0
    if count >= 3:
        print("Missing after two reruns:", folder, flush=True)
        return False
    with log.open("a") as stream:
        stream.write(json.dumps(dict(attempt=count+1, rerun=count > 0,
                                     reason="prior incomplete attempt" if count else "initial",
                                     utc=datetime.now(timezone.utc).isoformat()))+"\n")
    print("Attempt", count+1, folder, flush=True)
    return True


def record_failure(folder, exc):
    with (folder/"attempt_errors.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(error=type(exc).__name__, detail=str(exc)))+"\n")


def prepare_wiring(out, archive=runner.ARCHIVE):
    hb, = runner.load_networks(archive, out, ("hemibrain",))
    targets, checks = {}, {}
    for target, net in zip(TARGETS, runner.load_networks(archive, out, TARGETS)):
        checks[target] = dict(scoring.alignment(hb, net), status="aligned")
        targets[target] = net
    magnitude, calibration = wiring_calibration(hb, targets, checks)
    save(calibration, out/"wiring_calibration.csv")
    write_json(out/"magnitudes.json", magnitude)
    return hb, targets, checks, magnitude


def source_for(out, hb, model, seed, update, allowed_seeds, allowed_models=MODELS):
    if model not in allowed_models or seed not in allowed_seeds:
        raise ValueError("Exploratory source identity only")
    setting = design.setting(model)
    net = grid_fit.configured(hb, setting)
    folder = out/model/str(seed)
    path = folder/"source.npz"
    failed = folder/"source_failed.json"
    if failed.exists():
        return None
    if not path.exists():
        if not begin_attempt(folder, path):
            return None
        t = perf_counter()
        try:
            params = grid_fit.train(setting, net, seed, update, folder)
            grid_fit.save_npz(path, model=model, seed=seed, **params)
        except pilot.TrainingFailure as exc:
            write_json(failed, dict(error=str(exc), seconds=perf_counter()-t))
            print("Completed numerical training failure", model, seed, exc, flush=True)
            return None
        except (OSError, MemoryError, TimeoutError) as exc:
            record_failure(folder, exc)
            raise
        finally:
            print("Source seconds", model, seed, perf_counter()-t, flush=True)
    with np.load(path, allow_pickle=False) as data:
        if str(data["model"]) != model or int(data["seed"]) != seed:
            raise ValueError("Source identity mismatch")
    # The source checkpoint has the existing fit parameters, not a new layout.
    with np.load(path, allow_pickle=False) as data:
        params = {name: jnp.asarray(data[name]) for name in ("b", "ltau", "lw0", "Z")}
    W = pilot.weights(params, net)
    reference, shape, undefined = source_reference(params, net, W, model)
    return setting, net, params, W, reference, shape, undefined


def evaluate_gain(gain, setting, net, params, raw, check, source_controls):
    t = perf_counter()
    W = htta.apply_gains(raw, net["tid"], jnp.asarray(gain))
    items, _ = grid_fit.measure(setting, net, params, W, check)
    if len(items) != len(grid_fit.CUES):
        raise ValueError("Incomplete v3 evaluation")
    rows = pd.DataFrame([dict(condition="candidate", start=i,
                              eval_diverged=int(item["diverged"]), **scoring.score(item, source_controls[i]))
                         for i, item in enumerate(items)])
    summary = htta_report.summarize(rows, pd.DataFrame([dict(condition="candidate", status="ok")]),
                                   include_gap=False).iloc[0].to_dict()
    return dict(intact_pct=summary["intact_pct"], eligible_cues=summary["eligible"],
                eval_diverged=int(rows.eval_diverged.sum()), evaluation_seconds=perf_counter()-t,
                evaluation_forward_evals=1, **leaky_features(rows))


def _prepare_case(source, net, check):
    setting, _, params, _, reference, shape, _ = source
    raw = pilot.weights(params, net)
    arrays = htta.inputs(net, raw)
    cues = jnp.asarray(htta.cues(check))
    m0 = float(baselines.unadapted_norm(params, arrays, cues, setting.model))
    if not np.isfinite(m0):
        m0 = np.nan
    return raw, arrays, cues, m0, reference, shape


def _evaluate_candidates(table, starts, setting, net, params, raw, check, controls):
    # Evaluate all candidates, including guard-rejected ones, for transparent
    # descriptive records; oracle and correlations separately apply eligibility.
    return pd.concat([table.reset_index(drop=True), pd.DataFrame([
        evaluate_gain(g, setting, net, params, raw, check, controls) for g in starts])], axis=1)


def _exhausted(folder):
    log = folder/"attempts.jsonl"
    return log.exists() and len(log.read_text().splitlines()) >= 3

