"""EXPLORATORY S5 L2. Case orchestration adapted from PR #32 at 75641cd."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import screens_common as s

from . import s5_tangent as tangent

MODELS = ("A", "C")
SEEDS = tuple(range(10))
PRIMARY = "S5"
FULL = "S5-full"
SCORES = {m: s.SCORE[m] for m in (s.HTTA, s.DUAN, s.RANDOM)}
METHODS = (PRIMARY, FULL, *s.COMPARATORS)
LABEL = "EXPLORATORY S5 L2"


def candidates(model, seed, target, budget):
    if model not in MODELS or seed not in SEEDS or target not in s.TARGETS or not 1 <= budget <= 25:
        raise ValueError("Development grid only")
    # PR #28 shared_candidates and random_scores use separate deterministic streams.
    starts = s.baselines.candidates(s.baselines.RANDOM, model, seed, target)[:budget]
    parts = [s.search.RANDOM_STATE, seed, s.design.MODELS.index(model), s.TARGETS.index(target), 991]
    return starts, np.random.default_rng(parts).permutation(budget)


def objectives(source, net, check, starts, random_scores, reference):
    setting, _, params = source[:3]
    raw, arrays, cues, m0, moments, _ = s._prepare_case(source, net, check)
    template, floor, bound, _ = reference
    tid, epg = np.asarray(net["tid"]), np.asarray(net["epg"])
    phase = tangent.phases(net["counts"], epg)
    rows = []
    for i, gain in enumerate(starts):
        t = perf_counter()
        _, hl, dl, flags = s._candidate_activity(
            s.jnp.asarray(gain), params, arrays, cues, moments, np.asarray(net["counts"]).T,
            setting.model, m0 if np.isfinite(m0) else np.inf)
        finite, burst, collapsed = map(bool, flags)
        W = s.htta.apply_gains(raw, arrays["tid"], s.jnp.asarray(gain))
        points = tangent.analyze(template, phase, tid, epg, W, params, setting.model)
        rows.append(dict(candidate=i, **dict(zip(s.GAINS, gain)), finite=finite,
                         burst=burst, collapsed=collapsed, htta_score=-float(hl),
                         duan_score=-float(dl), random_score=random_scores[i],
                         **tangent.summarize(points, floor, bound),
                         seconds=perf_counter()-t))
    return raw, pd.DataFrame(rows)


def selections(table, starts):
    choices = {s.PLAIN: dict(status="ok", selected=-1)}
    for method, field in SCORES.items():
        selection = s.search.Selection()
        for row in table.itertuples():
            i = row.candidate
            selection.consider(i, starts[i], -getattr(row, field), row.finite, row.burst, row.collapsed)
        choices[method] = selection.result()[1]
    eligible = table.loc[s.guard_mask(table) & np.isfinite(table.htta_score)]
    shortlist = eligible.nlargest(5, "htta_score")
    for method, pool in ((PRIMARY, shortlist), (FULL, table.loc[s.guard_mask(table)])):
        survivors = pool.loc[pool.survives & np.isfinite(pool.tds)]
        best = survivors.sort_values(["tds", "candidate"])
        choices[method] = dict(status="fallback" if best.empty else "ok",
                               selected=-1 if best.empty else int(best.iloc[0].candidate),
                               n_survivors=len(best))
    return choices


def outcomes(evaluated, choices, zero):
    valid = evaluated.loc[s.guard_mask(evaluated)]
    ranked = valid.dropna(subset=["intact_pct"])
    oracle = -1 if ranked.empty else int(ranked.intact_pct.idxmax())
    choices[s.ORACLE] = dict(selected=oracle, status="fallback" if oracle < 0 else "ok")
    rows = []
    for method, meta in choices.items():
        i = meta["selected"]
        item = zero if i < 0 else evaluated.iloc[i]
        rho = s.rank_correlation(valid[SCORES[method]], valid.intact_pct) if method in SCORES else np.nan
        raw_rho = np.nan
        if method in (PRIMARY, FULL):
            # Rank every bump survivor, including separate HTTA guard rejections.
            survivors = evaluated.loc[evaluated.survives]
            raw_rho = s.rank_correlation(survivors.tds, survivors.intact_pct)
            rho = s.rank_correlation(-survivors.tds, survivors.intact_pct)
        rows.append(dict(method=method, **meta, intact_pct=item["intact_pct"],
                         eligible_cues=item["eligible_cues"], spearman=rho, raw_spearman=raw_rho))
    return pd.DataFrame(rows)


def save(table, path):
    s.grid_fit.save_csv(table.assign(run_label=LABEL), path)


def run_case(folder, source, reference, seed, net, check, target, budget=25):
    if not s.begin_attempt(folder, folder/"done.json"):
        return
    start = perf_counter()
    setting, hb, params, own = source[:4]
    starts, random_scores = candidates(setting.model, seed, target, budget)
    # Recover locked adaptation scores after an interrupted evaluation.
    scores = folder/"scores.csv"
    if scores.exists():
        table = pd.read_csv(scores, float_precision="round_trip")
        if not np.array_equal(table[list(s.GAINS)].to_numpy(), starts):
            raise ValueError("Candidate mismatch on resume")
        raw = s.pilot.weights(params, net)
    else:
        raw, table = objectives(source, net, check, starts, random_scores, reference)
        save(table, scores)
    choices = selections(table, starts)
    save(pd.DataFrame(choices).T.rename_axis("method").reset_index(), folder/"selection.csv")
    controls, _ = s.grid_fit.measure(setting, hb, params, own)
    evaluated = s._evaluate_candidates(table, starts, setting, net, params, raw, check, controls)
    save(evaluated, folder/"evaluation.csv")
    zero = s.evaluate_gain(np.zeros(6), setting, net, params, raw, check, controls)
    methods = outcomes(evaluated, choices, zero)
    save(methods.assign(model=setting.model, seed=seed, target=target), folder/"methods.csv")
    s.write_json(folder/"done.json", dict(seconds=perf_counter()-start, budget=budget))


def prepare(out, sources, hb, model, seed):
    if model not in MODELS or seed not in SEEDS:
        raise ValueError("Development only")
    checkpoint = sources/model/str(seed)/"source.npz"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    source = s.source_for(sources, hb, model, seed, None, SEEDS, MODELS)
    if source is None:
        raise ValueError("Unavailable source")
    folder = out/model/str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    reference = tangent.calibrate(source)
    template, floor, bound, points = reference
    s.grid_fit.save_npz(folder/"calibration.npz", template=template, points=points)
    s.write_json(folder/"guards.json", dict(floor=floor, bound=bound,
                 source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    return source, reference


def aggregate(series):
    """Average targets, then seeds within model, then give A and C equal weight."""
    return series.groupby(level=["model", "seed"]).mean().groupby(level="model").mean().reindex(MODELS)


def statistics(table):
    expected = pd.MultiIndex.from_product([MODELS, SEEDS, s.TARGETS, METHODS],
                                          names=[*s.KEY, "method"])
    actual = table.set_index(expected.names)
    if not actual.index.is_unique or len(actual.index.difference(expected)):
        raise ValueError("Unexpected or duplicate cell")
    missing = expected.difference(actual.index).tolist()
    counts = table.groupby(s.KEY).eligible_cues
    if counts.nunique().gt(1).any() or table.eligible_cues.isna().any():
        raise ValueError("Source eligibility must agree across methods")
    excluded = counts.first().loc[lambda x: x == 0].index.tolist()
    eligible = table.loc[table.eligible_cues > 0]
    cases = eligible.loc[eligible.method == PRIMARY].set_index(s.KEY)
    rho = aggregate(cases.spearman).mean(skipna=False)
    raw = aggregate(cases.raw_spearman).mean(skipna=False)
    rates = eligible.pivot(index=s.KEY, columns="method", values="intact_pct").reindex(columns=METHODS)
    delta = rates[PRIMARY] - rates[s.HTTA]
    gains = aggregate(delta)
    target_gain = delta.groupby(level=["target", "model"]).mean().unstack("model")
    target_gain = target_gain.reindex(index=s.TARGETS, columns=MODELS).mean(axis=1, skipna=False)
    comparisons = {}
    for selector in (PRIMARY, FULL):
        comparisons[selector] = {}
        for comparator in (s.HTTA, s.DUAN):
            result = s.paired_bootstrap(eligible, selector, comparator, MODELS, SEEDS)
            result["missing"] = [row for row in result["missing"]
                                 if tuple(row[k] for k in s.KEY) not in excluded]
            result["complete"] = not result["missing"]
            comparisons[selector][comparator] = result
    h, d = comparisons[PRIMARY][s.HTTA], comparisons[PRIMARY][s.DUAN]
    complete = not missing
    gate = "incomplete" if missing else "undefined" if not np.isfinite(rho) else (
        "early kill" if rho < .2 else "passed")
    winner = (gate == "passed" and h["complete"] and d["complete"] and h["estimate"] >= 3
              and h["lower_95"] > 0 and d["estimate"] >= 0 and (target_gain >= 0).sum() >= 5)
    return dict(label=LABEL, winner=bool(winner), gate=gate, complete=complete, missing=missing,
                source_ineligible=excluded, comparisons=comparisons, per_target=target_gain.to_dict(),
                per_model=gains.to_dict(), C_minus_A=gains["C"]-gains["A"],
                spearman=rho, raw_spearman=raw, valid_cases=int(cases.spearman.count()),
                undefined_cases=int(cases.spearman.isna().sum()))


def collect(out):
    tables = []
    for folder in sorted((out/"real").glob("*/*/*")):
        if (folder/"done.json").exists():
            tables.append(pd.read_csv(folder/"methods.csv"))
    empty = pd.DataFrame(columns=[*s.KEY, "method", "eligible_cues", "intact_pct", "spearman", "raw_spearman"])
    data = pd.concat(tables, ignore_index=True) if tables else empty
    data["source_ineligible"] = data.eligible_cues.eq(0)
    save(data, out/"methods.csv")
    summary = statistics(data)
    # Pandas converts undefined correlations and intervals to JSON null.
    s.write_json(out/"summary.json", json.loads(pd.Series(summary).to_json(double_precision=15)))
    print(summary, flush=True)


def freeze(out, sources):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"design.json"
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path(__file__).with_name("S5_TANGENT.md")]
    spec = dict(label=LABEL, code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                archive=hashlib.sha256(s.runner.ARCHIVE.read_bytes()).hexdigest())
    spec["sources"] = {f"{m}/{i}": hashlib.sha256((sources/m/str(i)/"source.npz").read_bytes()).hexdigest() for m in MODELS for i in SEEDS}
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Resume requires identical code and inputs")
    else:
        s.write_json(path, spec)


def run(args):
    out = args.out
    if s.jax.default_backend() != "cpu" or not 0 <= args.worker < args.workers:
        raise ValueError("Expected CPU and a valid worker partition")
    if args.phase != "freeze" and not (out/"design.json").exists():
        raise ValueError("Freeze before workers start")
    freeze(out, args.sources)
    if args.phase == "freeze":
        return
    if args.phase == "collect":
        collect(out)
        return
    hb, targets, checks, _ = s.prepare_wiring(out/"wiring"/str(args.worker))
    for model in MODELS:
        for seed in SEEDS[args.worker::args.workers]:
            source, reference = prepare(out, args.sources, hb, model, seed)
            for target in s.TARGETS:
                folder = out/"real"/model/str(seed)/target
                net = s.grid_fit.configured(targets[target], source[0])
                run_case(folder, source, reference, seed, net, checks[target], target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--part", choices=["S5"], required=True)
    parser.add_argument("--phase", choices=["freeze", "run", "collect"], required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
