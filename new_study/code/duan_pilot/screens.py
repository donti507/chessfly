"""January exploratory screens. SCREENS.md fixes the protocol before results."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
import hashlib
import json
import pickle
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

LABEL = "January exploratory screens"
SEEDS = tuple(range(10))
TARGETS = design.TARGETS
MODELS = ("A", "C")
FAMILIES = tuple(f"F{i}" for i in range(1, 7))
BUDGET = 25
SHIFTS = 15
PLAIN, HTTA, DUAN, RANDOM, ORACLE = "none", "HTTA-search", "Duan-HOLD", "random", "oracle-best-of-25"
S1, S2, S3 = "S1", "S2", "S3"
COMPARATORS = (PLAIN, HTTA, DUAN, RANDOM, ORACLE)
SCREENS = {S1: ("A",), S2: MODELS, S3: MODELS}
PARTS = {"SC_A": "A", "SC_C": "C"}
GAINS = tuple(f"gain_{i}" for i in range(6))
SHAPES = ("vector_length", "circular_variance", "half_max_width", "peak_count")
FEATURES = tuple(f"{name}_{t}" for name in ("mean", "std", "relative_mean", "relative_std")
                 for t in pilot.TYPES) + SHAPES
LEAKY = ("leaky_change", "leaky_norm_ratio", "leaky_shape_corr", "leaky_peaks")
SCORE = {HTTA: "htta_score", DUAN: "duan_score", RANDOM: "random_score",
         S1: "prediction", S2: "shape_score", S3: "htta_score"}
START = pilot.T_CUE + grid.SETTLE
KEY = ["model", "seed", "target"]


def case_seed(model, seed, target):
    if model not in MODELS or seed not in SEEDS or target not in TARGETS:
        raise ValueError("Only exploratory A/C, seeds 0–9 and the seven targets")
    return [search.RANDOM_STATE, seed, design.MODELS.index(model), TARGETS.index(target),
            baselines.METHODS.index(baselines.RANDOM) + 1]


def shared_candidates(model, seed, target, budget=BUDGET):
    case_seed(model, seed, target)
    if not 1 <= budget <= BUDGET:
        raise ValueError("Invalid exploratory budget")
    return baselines.candidates(baselines.RANDOM, model, seed, target)[:budget]


def relative_residual(moment, reference):
    moment, reference = np.asarray(moment, float), np.asarray(reference, float)
    excluded = reference < htta.MIN_SETPOINT
    return np.where(excluded, 0., moment - reference) / np.where(excluded, 1., reference)


def active_types(moment, reference):
    residual = relative_residual(moment, reference)
    mismatch = residual[0]**2 + .5 * residual[1]**2
    if not np.isfinite(mismatch).all():
        return np.array([], dtype=int)
    return np.argsort(-mismatch, kind="stable")[:3]


def sparse_candidates(model, seed, target, active, budget=BUDGET):
    rng = np.random.Generator(np.random.PCG64(case_seed(model, seed, target)))
    if len(active) != 3 or len(set(active)) != 3:
        raise ValueError("Expected three distinct active types")
    result = np.zeros((budget, 6))
    result[:, active] = rng.uniform(-1.5, 1.5, (budget, 3))
    return result


def shift_family(seed, shift, smoke=False):
    if seed not in SEEDS or not 0 <= shift < SHIFTS:
        raise ValueError("Invalid synthetic shift identity")
    return FAMILIES[shift if smoke else (SHIFTS*seed + shift) % len(FAMILIES)]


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


def sparse_table(starts, params, arrays, cues, reference, model, m0):
    rows = []
    for i, gain in enumerate(starts):
        t = perf_counter()
        loss, flags = search_confirm_fit.search_loss(jnp.asarray(gain), params, arrays,
                                                     cues, reference, model, m0)
        finite, burst, collapse = map(bool, flags)
        rows.append(dict(candidate=i, **dict(zip(GAINS, gain)), finite=finite,
                         burst=burst, collapsed=collapse, htta_score=-float(loss),
                         forward_evals=1, backward_evals=0, seconds=perf_counter()-t))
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


def random_scores(model, seed, target, budget):
    parts = case_seed(model, seed, target)
    rng = np.random.Generator(np.random.PCG64([*parts[:-1], 991]))
    return rng.permutation(budget).astype(float)


def new_predictor():
    return HistGradientBoostingRegressor()


def train_predictor(table, held_out=False, leaky=False):
    columns = LEAKY if leaky else FEATURES
    eligible = guard_mask(table) & np.isfinite(table["intact_pct"])
    eligible &= np.isfinite(table[list(columns)]).all(axis=1)
    if held_out:
        eligible &= table.family.isin(FAMILIES[:4])
    train = table.loc[eligible]
    if train.empty:
        raise ValueError("No eligible synthetic training examples")
    model = new_predictor()
    model.fit(train[list(columns)].to_numpy(), train.intact_pct.to_numpy())
    return model, train.index.to_numpy()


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


def heldout_report(table):
    model, _ = train_predictor(table, held_out=True)
    test = table.loc[table.family.isin(FAMILIES[4:])].copy()
    test["prediction"] = predict(model, test)
    rows = []
    for (family, seed, shift), group in test.groupby(["family", "seed", "shift"]):
        valid = group.loc[guard_mask(group)]
        rows.append(dict(family=family, seed=seed, shift=shift,
                         spearman=rank_correlation(valid.prediction, valid.intact_pct)))
    detail = pd.DataFrame(rows)
    return detail, correlation_summary(detail, "family")


def correlation_summary(detail, field):
    rows = []
    for name, group in [(n, g) for n, g in detail.groupby(field)] + [("pooled", detail)]:
        rows.append({field: name, "mean_spearman": group.spearman.mean(),
                     "valid": int(group.spearman.count()), "undefined": int(group.spearman.isna().sum())})
    return pd.DataFrame(rows)


def paired_bootstrap(table, method, comparator, models, seeds=SEEDS, targets=TARGETS):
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


def screen_statistics(table):
    rows = []
    for method, models in SCREENS.items():
        subset = table.loc[table.model.isin(models)]
        for comparator in (HTTA, DUAN):
            rows.append(paired_bootstrap(subset, method, comparator, models))
            if len(models) > 1:
                rows.extend(paired_bootstrap(subset.loc[subset.model.eq(m)], method, comparator, (m,))
                            for m in models)
    return pd.DataFrame(rows)


def winner(report):
    eligible = []
    for method, models in SCREENS.items():
        rows = report.loc[(report.method == method) & (report.models == "+".join(models))]
        h = rows.loc[rows.comparator.eq(HTTA)]
        d = rows.loc[rows.comparator.eq(DUAN)]
        if len(h) != 1 or len(d) != 1:
            continue
        h, d = h.iloc[0], d.iloc[0]
        if h.complete and d.complete and h.estimate >= 3 and h.lower_95 > 0 and d.estimate >= 0:
            eligible.append((method, h.estimate))
    return max(eligible, key=lambda x: x[1])[0] if eligible else None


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


def source_for(out, hb, model, seed, update):
    if model not in MODELS or seed not in SEEDS:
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


def synthetic_case(out, source, seed, shift, magnitude, budget=BUDGET, smoke=False):
    family = shift_family(seed, shift, smoke)
    folder = out/"synthetic"/str(seed)/str(shift)
    done = folder/"scores.csv"
    if not begin_attempt(folder, done):
        return
    t = perf_counter()
    setting, hb, params, own, reference, shape, _ = source
    rng = np.random.Generator(np.random.PCG64(50_000+100*seed+shift))
    C = np.asarray(hb["counts"], float).T
    changed = synthetic_shift(C, hb["tid"], family, rng, magnitude[family])
    net = dict(hb, counts=changed.T, C=jnp.asarray(changed/C[C > 0].mean()))
    starts = shared_candidates("A", seed, TARGETS[shift % len(TARGETS)], budget)
    raw, arrays, cues, m0, _, _ = _prepare_case(source, net, None)
    if not np.isfinite(m0):
        m0 = np.inf
    objectives = folder/"objectives.csv"
    if objectives.exists():
        table = pd.read_csv(objectives, float_precision="round_trip")
    else:
        table = candidate_table(starts, params, arrays, cues, changed, reference, shape,
                                setting.model, m0)
        save(table, objectives)
    controls, _ = grid_fit.measure(setting, hb, params, own)
    evaluated = _evaluate_candidates(table, starts, setting, net, params, raw, None, controls)
    identity = dict(family=family, seed=seed, shift=shift, magnitude=magnitude[family])
    save(evaluated[["candidate", *LEAKY]].assign(**identity), folder/"leaky_scores.csv")
    save(evaluated.drop(columns=list(LEAKY)).assign(**identity), done)
    print("Synthetic", seed, shift, family, len(table), "seconds", perf_counter()-t, flush=True)


def synthetic_table(out, seeds=SEEDS, shifts=SHIFTS):
    frames, missing = [], []
    for seed in seeds:
        for shift in range(shifts):
            path = out/"synthetic"/str(seed)/str(shift)/"scores.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
            else:
                missing.append((seed, shift))
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing


def fit_predictors(out, seeds=SEEDS, shifts=SHIFTS):
    table, missing = synthetic_table(out, seeds, shifts)
    write_json(out/"synthetic_missing.json", missing)
    if missing:
        print("Missing synthetic cells", missing, flush=True)
    if table.empty:
        return None, None
    t = perf_counter()
    allowed, idx = train_predictor(table)
    leak = pd.concat([pd.read_csv(out/"synthetic"/str(seed)/str(shift)/"leaky_scores.csv")
                      for seed in seeds for shift in range(shifts)
                      if (seed, shift) not in missing], ignore_index=True)
    leak_table = table.merge(leak[["seed", "shift", "candidate", *LEAKY]],
                             on=["seed", "shift", "candidate"], validate="one_to_one")
    if (guard_mask(leak_table) & np.isfinite(leak_table[list(LEAKY)+["intact_pct"]]).all(axis=1)).any():
        leaky, leak_idx = train_predictor(leak_table, leaky=True)
    else:
        leaky, leak_idx = None, []
        print("LEAKY UPPER BOUND: no finite eligible training rows", flush=True)
    detail, summary = heldout_report(table)
    save(detail, out/"heldout_family_cases.csv")
    save(summary, out/"heldout_family_summary.csv")
    write_json(out/"predictor_training.json", dict(training_rows=len(idx), leaky_training_rows=len(leak_idx),
                                                   total_rows=len(table), missing=missing,
                                                   params=allowed.get_params(), seconds=perf_counter()-t))
    print("S1 synthetic training rows", len(idx), "held-out family", summary.to_string(index=False),
          "seconds", perf_counter()-t, flush=True)
    return allowed, leaky


def real_case(out, source, seed, net, check, predictor, leaky, budget=BUDGET):
    setting, hb, params, own, reference, shape, undefined = source
    model, target = setting.model, net["name"]
    net = grid_fit.configured(net, setting)
    folder = out/"real"/model/str(seed)/target
    done = folder/"methods.csv"
    if not begin_attempt(folder, done):
        return
    t = perf_counter()
    raw, arrays, cues, m0, _, _ = _prepare_case(source, net, check)
    if not np.isfinite(m0):
        m0 = np.inf
    starts = shared_candidates(model, seed, target, budget)
    lock = folder/"selection_metadata.json"
    if lock.exists():
        table = pd.read_csv(folder/"candidate_scores.csv", float_precision="round_trip")
        if not np.array_equal(table[list(GAINS)].to_numpy(), starts):
            raise ValueError("Stored shared candidates differ")
        active = np.array(json.loads(lock.read_text())["active_types"], dtype=int)
        sparse_scores = (pd.read_csv(folder/"sparse_scores.csv", float_precision="round_trip")
                         if len(active) else pd.DataFrame())
        sparse = sparse_scores[list(GAINS)].to_numpy() if len(active) else np.empty((0, 6))
        selection_rows = pd.read_csv(folder/"selection.csv", float_precision="round_trip")
        selections = {}
        for _, row in selection_rows.iterrows():
            meta = {k: v for k, v in row.items() if k not in (*GAINS, "method", "analysis", "run_label")}
            meta["selected"] = int(meta["selected"])
            selections[row.method] = (row[list(GAINS)].to_numpy(dtype=float), meta)
    else:
        table = candidate_table(starts, params, arrays, cues, np.asarray(net["counts"]).T,
                                reference, shape, model, m0)
        table["random_score"] = random_scores(model, seed, target, budget)
        if model == "A":
            table["prediction"] = predict(predictor, table) if predictor is not None else np.nan
        methods = (HTTA, DUAN, RANDOM, S2) + ((S1,) if model == "A" else ())
        selections = {m: select(table, starts, m) for m in methods}
        zero, finite = htta.moments(params, htta.network(arrays, model), cues)
        active = active_types(zero, reference) if bool(finite) else np.array([], dtype=int)
        if len(active) == 3:
            sparse = sparse_candidates(model, seed, target, active, budget)
            sparse_scores = sparse_table(sparse, params, arrays, cues, reference, model, m0)
            selections[S3] = select(sparse_scores, sparse, S3)
        else:
            sparse, sparse_scores = np.empty((0, 6)), pd.DataFrame()
            selections[S3] = (np.zeros(6), dict(status="fallback", selected=-1, warning="undefined zero-gain mismatch"))
        selections[PLAIN] = (np.zeros(6), dict(status="ok", selected=-1, warning=""))
        # Lock both arrays, objective tables and every unsupervised selection before evaluation.
        save(table, folder/"candidate_scores.csv")
        save(sparse_scores, folder/"sparse_scores.csv")
        selection_rows = pd.DataFrame([dict(method=m, **dict(zip(GAINS, gain)), **meta)
                                       for m, (gain, meta) in selections.items()])
        save(selection_rows, folder/"selection.csv")
        write_json(lock, dict(active_types=active.tolist(), source_shape_undefined=undefined,
                              preparation_forward_evals=2, fit_seconds=perf_counter()-t))
    controls, _ = grid_fit.measure(setting, hb, params, own)
    evaluated = _evaluate_candidates(table, starts, setting, net, params, raw, check, controls)
    sparse_eval = _evaluate_candidates(sparse_scores, sparse, setting, net, params, raw, check, controls) if len(sparse) else sparse_scores
    if model == "A" and leaky is not None:
        # Separate evaluation-only diagnostic; no leaky predictor scores enter selection.csv.
        evaluated["LEAKY_UPPER_BOUND"] = predict(leaky, evaluated, LEAKY)
    guard = guard_mask(evaluated)
    oracle = evaluated.loc[guard & np.isfinite(evaluated.intact_pct)].sort_values(
        ["intact_pct", "candidate"], ascending=[False, True])
    zero_result = evaluate_gain(np.zeros(6), setting, net, params, raw, check, controls)
    if oracle.empty:
        selections[ORACLE] = (np.zeros(6), dict(status="fallback", selected=-1, warning="no scored eligible candidate"))
    else:
        idx = int(oracle.iloc[0].candidate)
        selections[ORACLE] = (starts[idx], dict(status="ok", selected=idx, warning="evaluation only"))
    rows, ranks = [], []
    for method, (gain, meta) in selections.items():
        group = sparse_eval if method == S3 else evaluated
        idx = meta["selected"]
        outcome = zero_result if idx < 0 else group.loc[group.candidate.eq(idx)].iloc[0].to_dict()
        rows.append(dict(model=model, seed=seed, target=target, method=method,
                         **dict(zip(GAINS, gain)), **meta, intact_pct=outcome["intact_pct"],
                         eligible_cues=outcome["eligible_cues"], eval_diverged=outcome["eval_diverged"]))
        if method in SCORE:
            valid = group.loc[guard_mask(group)] if len(group) else group
            rho = rank_correlation(valid[SCORE[method]], valid.intact_pct) if len(valid) else np.nan
            ranks.append(dict(model=model, seed=seed, target=target, method=method, spearman=rho))
    if model == "A" and leaky is not None:
        valid = evaluated.loc[guard]
        ranks.append(dict(model=model, seed=seed, target=target, method="LEAKY UPPER BOUND",
                          spearman=rank_correlation(valid.LEAKY_UPPER_BOUND, valid.intact_pct)))
        save(evaluated[["candidate", *LEAKY, "LEAKY_UPPER_BOUND", "intact_pct"]],
             folder/"leaky_evaluation_only.csv")
    # Keep evaluation-derived leaky features separate from the shared result table.
    save(evaluated.drop(columns=[*LEAKY, "LEAKY_UPPER_BOUND"], errors="ignore"), folder/"candidate_evaluation.csv")
    save(sparse_eval.drop(columns=list(LEAKY), errors="ignore"), folder/"sparse_evaluation.csv")
    save(pd.DataFrame(ranks), folder/"spearman.csv")
    save(pd.DataFrame([dict(candidate_forward_evals=int(table.forward_evals.sum()),
                            sparse_forward_evals=int(sparse_scores.forward_evals.sum()) if len(sparse_scores) else 0,
                            evaluation_forward_evals=len(evaluated)+len(sparse_eval)+2,
                            backward_evals=0, seconds=perf_counter()-t)]), folder/"case_cost.csv")
    save(pd.DataFrame(rows), done)
    print("Real", model, seed, target, "seconds", perf_counter()-t, flush=True)


def _exhausted(folder):
    log = folder/"attempts.jsonl"
    return log.exists() and len(log.read_text().splitlines()) >= 3


def pending_cells(out, seeds=SEEDS, targets=TARGETS, shifts=SHIFTS):
    """Distinguish not-yet-run/infrastructure-pending from terminal missing."""
    pending = []
    for model in MODELS:
        for seed in seeds:
            source = out/model/str(seed)
            source_missing = not (source/"source.npz").exists()
            terminal_source = source_missing and ((source/"source_failed.json").exists() or _exhausted(source))
            if terminal_source:
                continue
            if source_missing:
                pending.append(f"source/{model}/{seed}")
                continue
            if model == "A":
                for shift in range(shifts):
                    folder = out/"synthetic"/str(seed)/str(shift)
                    if not (folder/"scores.csv").exists() and not _exhausted(folder):
                        pending.append(f"synthetic/{seed}/{shift}")
            for target in targets:
                folder = out/"real"/model/str(seed)/target
                if not (folder/"methods.csv").exists() and not _exhausted(folder):
                    pending.append(f"real/{model}/{seed}/{target}")
    return pending


def collect(out):
    frames, correlations = [], []
    for path in sorted((out/"real").glob("*/*/*/methods.csv")):
        frames.append(pd.read_csv(path))
        correlations.append(pd.read_csv(path.with_name("spearman.csv")))
    if not frames:
        print("No completed real cases", flush=True)
        return
    table = pd.concat(frames, ignore_index=True)
    save(table, out/"per_case.csv")
    report = screen_statistics(table)
    save(report, out/"statistics.csv")
    details = pd.concat(correlations, ignore_index=True)
    save(details, out/"spearman_cases.csv")
    save(correlation_summary(details, "method"), out/"spearman_summary.csv")
    _, missing = synthetic_table(out)
    pending = pending_cells(out)
    chosen = None if pending else winner(report.loc[report.method.ne(S1)] if missing else report)
    write_json(out/"winner.json", dict(winner=chosen, decision="pending" if pending else "final",
                                       pending_cells=pending, synthetic_missing=missing,
                                       report="incomplete" if missing or not report.complete.all() else "complete"))
    print(report.to_string(index=False), "\nWinner:", chosen, "pending cells:", len(pending), flush=True)


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"screens_design.json"
    spec = dict(label=LABEL, models=MODELS, seeds=SEEDS, targets=TARGETS, budget=BUDGET,
                shifts_per_seed=SHIFTS, random_state=search.RANDOM_STATE,
                code_sha256={n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                             for n in ("SCREENS.md", "screens.py", "kaggle_grids.py")})
    canonical = json.dumps(spec, indent=2)
    if path.exists() and path.read_text() != canonical:
        raise ValueError("Incompatible screen design or code; use the identical frozen code")
    if not path.exists():
        write_json(path, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--phase", choices=("freeze", "fit", "train", "run", "collect"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    out, model = args.out, PARTS[args.part]
    freeze(out)
    if args.phase == "freeze":
        return
    if args.phase == "collect":
        collect(out)
        return
    predictor_file = out/"predictors.pkl"
    if args.phase == "train":
        if model == "A" and not predictor_file.exists():
            predictors = fit_predictors(out)
            tmp = predictor_file.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                pickle.dump(predictors, stream)
            tmp.replace(predictor_file)
        return
    # Each worker gets its own extraction scratch directory.
    hb, targets, checks, magnitude = prepare_wiring(out/"wiring"/model/str(args.worker))
    setting = design.setting(model)
    update = grid_fit.make_update(grid_fit.configured(hb, setting))
    predictor, leaky = None, None
    if model == "A" and args.phase == "run":
        with predictor_file.open("rb") as stream:
            predictor, leaky = pickle.load(stream)
    for seed in SEEDS[args.worker::args.workers]:
        source = source_for(out, hb, model, seed, update)
        if source is None:
            continue
        if args.phase == "fit" and model == "A":
            for shift in range(SHIFTS):
                synthetic_case(out, source, seed, shift, magnitude)
        if args.phase == "run":
            for target in TARGETS:
                real_case(out, source, seed, targets[target], checks[target], predictor, leaky)


if __name__ == "__main__":
    main()
