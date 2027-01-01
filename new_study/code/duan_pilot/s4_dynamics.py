"""EXPLORATORY S4. Fit only to adaptation activity, separately from v3 scoring."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import screens_common as s

MODELS = ("A", "C")
SEEDS = tuple(range(10))
S4 = "S4"
SCORES = {S4: "s4_score", **{m: s.SCORE[m] for m in (s.HTTA, s.DUAN, s.RANDOM)}}
METHODS = (S4, *s.COMPARATORS)
LABEL = "EXPLORATORY S4"


def state(window, tid, epg, angles):
    x = np.asarray(window, float)
    if x.shape != (200, 16, len(tid)):
        raise ValueError("Expected HTTA time × cue × neuron activity")
    bins = np.floor(np.mod(np.asarray(angles, float), 2*np.pi)*8/np.pi).astype(int) % 16
    # Canonical cyclic permutation avoids SVD roundoff from relabelling bins.
    bins = (bins - bins[0]) % 16
    groups = [np.asarray(epg)[bins == i] for i in range(16)]
    groups += [np.flatnonzero(np.asarray(tid) == i) for i in range(1, 6)]
    if any(len(g) == 0 for g in groups):
        raise ValueError("Missing anatomical group")
    return np.stack([x[..., g].mean(axis=-1) for g in groups], axis=-1)


def spectrum(x):
    """Five consecutive states per snapshot. Never join the ends of two cues."""
    delays = np.lib.stride_tricks.sliding_window_view(x, 5, axis=0)
    width = 5*x.shape[-1]
    left = delays[:-1].reshape(-1, width)
    right = delays[1:].reshape(-1, width)
    operator = np.linalg.lstsq(left, right, rcond=None)[0]
    values = np.linalg.eigvals(operator).astype(complex)
    return values[np.lexsort((np.angle(values), -np.abs(values)))[:8]]


def log_spectrum(window, net):
    if not np.isfinite(window).all():
        return np.full(8, np.nan)
    try:
        values = spectrum(state(window, net["tid"], net["epg"], net["ang"]))
    except np.linalg.LinAlgError:
        return np.full(8, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(values)


def score(window, net, reference):
    candidate = log_spectrum(window, net)
    if not (np.isfinite(candidate).all() and np.isfinite(reference).all()):
        return np.nan
    return -float(np.abs(candidate-reference).sum())


def source_log(source):
    setting, hb, params, own = source[:4]
    net = s.htta.network(s.htta.inputs(hb, own), setting.model)
    trace = s.pilot.run(params, net, s.jnp.asarray(s.htta.ADAPT),
                        t_hold=s.grid.SETTLE+s.htta.LONG_STEPS, trace="states")
    return log_spectrum(np.asarray(trace[s.START:]), hb)


def candidates(model, seed, target, budget):
    if model not in MODELS or seed not in SEEDS or target not in s.TARGETS or not 1 <= budget <= 25:
        raise ValueError("Development grid only")
    # PR #28 shared_candidates and random_scores use separate deterministic streams.
    starts = s.baselines.candidates(s.baselines.RANDOM, model, seed, target)[:budget]
    parts = [s.search.RANDOM_STATE, seed, s.design.MODELS.index(model), s.TARGETS.index(target), 991]
    return starts, np.random.default_rng(parts).permutation(budget)


def shifted(hb, seed, shift, magnitude):
    family = s.FAMILIES[(15*seed + shift) % 6]
    rng = np.random.default_rng(50_000+100*seed+shift)
    counts = np.asarray(hb["counts"], float).T
    changed = s.synthetic_shift(counts, hb["tid"], family, rng, magnitude[family])
    return dict(hb, counts=changed.T, C=s.jnp.asarray(changed/counts[counts > 0].mean())), family


def objectives(source, net, check, starts, random_scores, reference):
    setting, _, params = source[:3]
    raw, arrays, cues, m0, moments, _ = s._prepare_case(source, net, check)
    rows = []
    for i, gain in enumerate(starts):
        t = perf_counter()
        window, hl, dl, flags = s._candidate_activity(
            s.jnp.asarray(gain), params, arrays, cues, moments, np.asarray(net["counts"]).T,
            setting.model, m0 if np.isfinite(m0) else np.inf)
        finite, burst, collapsed = map(bool, flags)
        rows.append(dict(candidate=i, **dict(zip(s.GAINS, gain)), finite=finite,
                         burst=burst, collapsed=collapsed, htta_score=-float(hl),
                         duan_score=-float(dl), random_score=random_scores[i],
                         s4_score=score(np.asarray(window), arrays, reference),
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
        rows.append(dict(method=method, **meta, intact_pct=item["intact_pct"],
                         eligible_cues=item["eligible_cues"], spearman=rho))
    return pd.DataFrame(rows)


def save(table, path):
    s.grid_fit.save_csv(table.assign(run_label=LABEL), path)


def run_case(folder, source, reference, seed, net, check, target, budget, shift=None):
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
    if shift is not None:
        evaluated = evaluated.assign(seed=seed, shift=shift, family=s.FAMILIES[(15*seed + shift) % 6])
    save(evaluated, folder/"evaluation.csv")
    if shift is None:
        zero = s.evaluate_gain(np.zeros(6), setting, net, params, raw, check, controls)
        methods = outcomes(evaluated, choices, zero)
        save(methods.assign(model=setting.model, seed=seed, target=target), folder/"methods.csv")
    s.write_json(folder/"done.json", dict(seconds=perf_counter()-start, shift=shift, budget=budget))


def gate_report(data, missing):
    # PR #28 leaky_change is mean absolute v3 drift_deg over valid evaluation cues.
    valid = np.isfinite(data.s4_score) & np.isfinite(data.leaky_change)
    rho = s.rank_correlation(data.s4_score, data.leaky_change)
    complete = not missing and len(data) == 3750
    status = "incomplete"
    if complete and np.isfinite(rho):
        status = "LEAKY" if abs(rho) > .8 else "passed"
    return dict(status=status, rho=rho if np.isfinite(rho) else None, total=len(data),
                valid=int(valid.sum()), excluded=int((~valid).sum()), missing=missing)


def gate(out):
    tables, missing = [], []
    for seed in SEEDS:
        for shift in range(15):
            folder = out/"synthetic"/str(seed)/str(shift)
            if (folder/"done.json").exists():
                data = pd.read_csv(folder/"evaluation.csv", float_precision="round_trip")
                if data.candidate.tolist() == list(range(25)):
                    tables.append(data)
                    continue
            missing.append([seed, shift])
    empty = pd.DataFrame(columns=["s4_score", "leaky_change"], dtype=float)
    report = gate_report(pd.concat(tables) if tables else empty, missing)
    s.write_json(out/"gate.json", report)
    print("Synthetic gate", report["status"], "rho", report["rho"], "valid", report["valid"],
          "missing shifts", len(missing), flush=True)
    return report


def statistics(table, report):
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
    comparisons = {}
    for comparator in (s.HTTA, s.DUAN):
        result = s.paired_bootstrap(eligible, S4, comparator, MODELS, SEEDS)
        # The common bootstrap represents both excluded and missing rates as NaN.
        result["missing"] = [row for row in result["missing"]
                             if tuple(row[k] for k in s.KEY) not in excluded]
        result["complete"] = not result["missing"]
        comparisons[comparator] = result
    h, d = comparisons[s.HTTA], comparisons[s.DUAN]
    complete = not missing
    winner = (complete and report["status"] == "passed" and h["complete"] and d["complete"]
              and h["estimate"] >= 3 and h["lower_95"] > 0 and d["estimate"] >= 0)
    ranks = eligible.loc[eligible.method.isin(SCORES)].groupby("method").spearman
    role = "LEAKY control only" if report["status"] == "LEAKY" else "exploratory selector"
    return dict(label=LABEL, gate=report, role=role, winner=bool(winner), complete=complete,
                missing=missing, source_ineligible=excluded, comparisons=comparisons,
                spearman=ranks.agg(["count", "size", "mean"]).to_dict("index"))


def collect(out, report):
    tables = []
    for folder in sorted((out/"real").glob("*/*/*")):
        if (folder/"done.json").exists():
            tables.append(pd.read_csv(folder/"methods.csv"))
    empty = pd.DataFrame(columns=[*s.KEY, "method", "eligible_cues", "intact_pct", "spearman"])
    data = pd.concat(tables, ignore_index=True) if tables else empty
    data["source_ineligible"] = data.eligible_cues.eq(0)
    data["leaky_control"] = data.method.eq(S4) & (report["status"] == "LEAKY")
    save(data, out/"methods.csv")
    summary = statistics(data, report)
    # Pandas converts undefined correlations and intervals to JSON null.
    s.write_json(out/"summary.json", json.loads(pd.Series(summary).to_json(double_precision=15)))
    print(summary, flush=True)


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"design.json"
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path(__file__).with_name("S4_DYNAMICS.md")]
    spec = dict(label=LABEL, code={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                archive=hashlib.sha256(s.runner.ARCHIVE.read_bytes()).hexdigest())
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Resume requires identical code and inputs")
    else:
        s.write_json(path, spec)


def run(args):
    out = args.out
    if s.jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    if not 0 <= args.worker < args.workers:
        raise ValueError("Invalid worker partition")
    if args.phase == "freeze":
        freeze(out)
        return
    if not (out/"design.json").exists():
        raise ValueError("Freeze before workers start")
    freeze(out)
    if args.phase in ("gate", "run", "collect"):
        if args.phase == "gate":
            gate(out)
            return
        report = json.loads((out/"gate.json").read_text())
        if report["status"] not in ("passed", "LEAKY"):
            raise ValueError("Complete the synthetic gate before any real results")
        if args.phase == "collect":
            collect(out, report)
            return
    hb, targets, checks, magnitude = s.prepare_wiring(out/"wiring"/str(args.worker))
    for model in (("A",) if args.phase == "fit" else MODELS):
        setting = s.design.setting(model)
        update = s.grid_fit.make_update(s.grid_fit.configured(hb, setting))
        for seed in SEEDS[args.worker::args.workers]:
            source = s.source_for(out, hb, model, seed, update, SEEDS, MODELS)
            if source is None:
                continue
            reference = source_log(source)
            if args.phase == "fit":
                for shift in range(15):
                    net, _ = shifted(source[1], seed, shift, magnitude)
                    folder = out/"synthetic"/str(seed)/str(shift)
                    run_case(folder, source, reference, seed, net, None,
                             s.TARGETS[shift % len(s.TARGETS)], 25, shift)
            else:
                for target in s.TARGETS:
                    folder = out/"real"/model/str(seed)/target
                    net = s.grid_fit.configured(targets[target], setting)
                    run_case(folder, source, reference, seed, net, checks[target], target, 25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=["S4"], required=True)
    parser.add_argument("--phase", choices=["freeze", "fit", "gate", "run", "collect"], required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
