"""Resumable CPU new-seed confirmation; only completed parts enter pooled inference."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from . import search_confirm_design as c, search_confirm_fit as adapt
from . import tta_baselines as b, tta_runner as old, htta_runner as worker
from . import confirm_design as d, grid_fit as fit, htta_report, pilot, runner, scoring, swap
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

ERRORS = old.ERRORS
EIG_METHODS = (c.PLAIN, c.STABLE, c.SEARCH)


def save(frame, path):
    fit.save_csv(frame.assign(run_label=c.LABEL), path)


def freeze(root, part):
    root.mkdir(exist_ok=True, parents=True)
    spec = dict(label=c.LABEL, part=part, setting=asdict(d.setting(c.PARTS[part])),
                seeds=c.SEEDS, targets=d.TARGETS, methods=c.METHODS, budgets=c.BUDGETS,
                draws=c.DRAWS, random_state=c.RANDOM_STATE,
                adaptation=b.h.ADAPT.tolist(), evaluation=fit.CUES.tolist(),
                protocol=Path(__file__).with_name("CONFIRM_SEARCH.md").read_text())
    text = json.dumps(spec, indent=2)
    path = root/f"{part}_design.json"
    if path.exists() and path.read_text() != text:
        raise ValueError("Incompatible checkpoint protocol")
    if not path.exists():
        path.write_text(text)


def metadata():
    return dict(warning="", reason="", nonfinite=0, eval_diverged=0, intact_pct=np.nan,
                burst_rejections=0, collapse_rejections=0, invalid_candidates=0,
                coral_masked_terms=0, selected=-1, seconds=0.)


def error_text(exc):
    return f"{type(exc).__name__}: {exc}"


def plan(dest, method, setting, seed, net, mapped, raw, check, ref, m0):
    path = dest/"selection.npz"
    budgets = c.BUDGETS if method == c.SEARCH else (200,)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if (str(data["run_label"]), str(data["model"]), int(data["seed"]),
                str(data["target"]), str(data["method"])) != (
                    c.LABEL, setting.name, seed, net["name"], method):
                raise ValueError("Selection checkpoint mismatch")
            return {budget: (data[f"gain_{budget}"], json.loads(str(data[f"meta_{budget}"])))
                    for budget in budgets}
    start = perf_counter()
    try:
        selected = adapt.adapt(method, setting, seed, net, mapped, raw, check, ref, m0)
    except ERRORS as exc:
        if method == c.PLAIN:
            raise
        selected = {n: (np.zeros(6), dict(status="fallback", warning=error_text(exc),
                                            nonfinite=int(isinstance(exc, FloatingPointError))))
                    for n in budgets}
    records = {}
    for budget, (gain, meta) in selected.items():
        W = b.h.apply_gains(raw, net["tid"], jnp.asarray(gain))
        if not np.isfinite(np.asarray(W)).all():
            gain = np.zeros(6)
            meta.update(status="fallback", nonfinite=1, selected=-1,
                        warning=meta.get("warning", "")+" | nonfinite final wiring")
        meta.update(fit_seconds=perf_counter()-start, m0=m0 if np.isfinite(m0) else None)
        records[f"gain_{budget}"] = gain
        records[f"meta_{budget}"] = json.dumps(meta)
        selected[budget] = (gain, meta)
    fit.save_npz(path, run_label=c.LABEL, model=setting.name, seed=seed, target=net["name"],
                 method=method, **records)
    return selected


def evaluate(dest, setting, net, seed, method, budget, mapped, raw, check, controls,
             gain, details, reuse):
    """Persist each prefix; evaluation is reused for identical gains."""
    dest.mkdir(parents=True, exist_ok=True)
    done = dest/"status.csv"
    if done.exists():
        status = pd.read_csv(done).iloc[0].to_dict()
        if (dest/"results.csv").exists() and status["status"] in ("ok", "fallback"):
            reuse[np.asarray(gain, dtype=np.float64).tobytes()] = pd.read_csv(dest/"results.csv")
        return status
    meta = dict(metadata(), **details)
    start = perf_counter()
    W = b.h.apply_gains(raw, net["tid"], jnp.asarray(gain))
    key = np.asarray(gain, dtype=np.float64).tobytes()
    need_eig = budget == 200 and method in EIG_METHODS
    try:
        fit.save_npz(dest/"fit.npz", run_label=c.LABEL, model=setting.name, seed=seed,
                     target=net["name"], method=method, budget=budget, W=W, log_gain=gain,
                     metadata=json.dumps(details), adaptation_rad=b.h.cues(check),
                     target_to_source=check["target_to_source"], **mapped)
        if key in reuse and not need_eig:
            rows = reuse[key].copy()
            rows["condition"] = method
            bad = int(rows["eval_diverged"].sum())
        else:
            items, settled = fit.measure(setting, net, mapped, W, check, full=need_eig)
            rows = pd.DataFrame([dict(condition=method, start=i, cue_rad=fit.CUES[i],
                                      eval_diverged=int(item["diverged"]),
                                      **scoring.score(item, controls[i])) for i, item in enumerate(items)])
            if len(rows) != len(fit.CUES):
                raise ValueError("Incomplete evaluation")
            bad = int(rows.eval_diverged.sum())
            reuse[key] = rows.copy()
            if need_eig:
                failures = old.spectra(dest, np.asarray(W), mapped, net, settled)
                spectra = pd.read_csv(dest/"eig.csv")
                save(spectra, dest/"eig.csv")
                if failures:
                    meta["warning"] = " | ".join(filter(None, [meta["warning"], *failures]))
        save(rows, dest/"results.csv")
        status = pd.DataFrame([dict(condition=method, status=meta["status"],
                                    reason=meta["warning"], eval_diverged=bad)])
        meta.update(htta_report.summarize(rows, status, include_gap=False).iloc[0].to_dict())
        if bad:
            meta["nonfinite"] = 1
        if not np.isfinite(meta["intact_pct"]):
            meta["warning"] = " | ".join(filter(None, [meta["warning"], "no eligible evaluation cues"]))
    except ERRORS as exc:
        meta.update(status="failed", reason=error_text(exc), intact_pct=np.nan)
    meta.update(seconds=details.get("fit_seconds", 0.)+perf_counter()-start)
    record = dict(model=setting.name, seed=seed, target=net["name"], method=method,
                  budget=budget, **meta)
    save(pd.DataFrame([record]), done)
    if meta["status"] != "ok" or meta["warning"]:
        print(c.LABEL, dest, meta["status"], meta["reason"], meta["warning"], flush=True)
    return record


def failed(dest, model, seed, target, method, budget, reason):
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest/"status.csv").exists():
        save(pd.DataFrame([dict(metadata(), model=model, seed=seed, target=target,
                                method=method, budget=budget, status="failed", reason=reason)]),
             dest/"status.csv")
        print(c.LABEL, dest, reason, flush=True)


def entries(folder, method):
    dest = folder/method
    return [(n, dest if n == 200 else dest/"prefix"/str(n))
            for n in (c.BUDGETS if method == c.SEARCH else (200,))]


def run_seed(root, setting, hb, targets, checks, seed, update):
    folder = root/setting.name/str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    expected = [dest/"status.csv" for target in d.TARGETS for method in c.METHODS
                for _, dest in entries(folder/target, method)]
    if all(path.exists() for path in expected):
        return
    try:
        params, own, _, controls = worker.source(folder, setting, hb, seed, update)
        try:
            ref = b.references(params, hb, own)
        except ERRORS as exc:
            ref = dict(error=error_text(exc))
        source_error = ""
    except ERRORS as exc:
        source_error = error_text(exc)
    for target in d.TARGETS:
        check = checks[target]
        error = source_error or (check.get("reason", "Unaligned") if check["status"] != "aligned" else "")
        if not error:
            try:
                net = fit.configured(targets[target], setting)
                mapped = swap.transfer(params, hb, net, check["target_to_source"])
                raw = pilot.weights(mapped, net)
                target_ref = ref
                try:
                    m0 = float(b.unadapted_norm(mapped, b.h.inputs(net, raw),
                               jnp.asarray(b.h.cues(check)), setting.model))
                except ERRORS as exc:
                    m0 = np.nan
                    target_ref = dict(ref, error=error_text(exc))
            except ERRORS as exc:
                error = error_text(exc)
        for method in c.METHODS:
            items = entries(folder/target, method)
            if all((dest/"status.csv").exists() for _, dest in items):
                continue
            if error:
                for budget, dest in items:
                    failed(dest, setting.name, seed, target, method, budget, error)
                continue
            dest = folder/target/method
            dest.mkdir(parents=True, exist_ok=True)
            try:
                selected = plan(dest, method, setting, seed, net, mapped, raw, check, target_ref, m0)
                reuse = {}
                # Evaluate primary first, then reuse it for matching prefixes.
                for budget, path in reversed(items):
                    gain, meta = selected[budget]
                    evaluate(path, setting, net, seed, method, budget, mapped, raw,
                             check, controls, gain, meta, reuse)
            except ERRORS as exc:
                for budget, path in items:
                    failed(path, setting.name, seed, target, method, budget, error_text(exc))


def collect(root, part):
    model = c.PARTS[part]
    tables, budgets, spectra = [], [], []
    for seed in c.SEEDS:
        for target in d.TARGETS:
            for method in c.METHODS:
                for budget, dest in entries(root/model/str(seed)/target, method):
                    row = pd.read_csv(dest/"status.csv")
                    if len(row) != 1 or row.run_label.iat[0] != c.LABEL:
                        raise ValueError(f"Invalid status: {dest}")
                    if budget == 200:
                        tables.append(row)
                    if method == c.SEARCH:
                        budgets.append(row)
                    if method in EIG_METHODS and budget == 200:
                        path = dest/"eig.csv"
                        eig = pd.read_csv(path) if path.exists() else row[["status", "reason"]]
                        spectra.append(eig.assign(model=model, seed=seed, target=target, method=method))
    out = root/part
    out.mkdir(exist_ok=True)
    frames = c.reports(pd.concat(tables, ignore_index=True))
    frames.update(budget=pd.concat(budgets, ignore_index=True), eig=pd.concat(spectra, ignore_index=True))
    for name, frame in frames.items():
        save(frame, out/(name+".csv"))
    combine(root)


def combine(root):
    tables, budgets, spectra = [], [], []
    for part, model in c.PARTS.items():
        folder = root/part
        paths = [folder/(name+".csv") for name in ("per_seed", "budget", "eig")]
        if not all(path.exists() for path in paths):
            continue
        table, budget, eig = map(pd.read_csv, paths)
        if not all(frame.run_label.eq(c.LABEL).all() for frame in (table, budget, eig)):
            raise ValueError(f"Incompatible export: {part}")
        keys = [*c.KEY, "method"]
        expected = {(model, s, t, m) for s in c.SEEDS for t in d.TARGETS for m in c.METHODS}
        if len(table) != len(expected) or set(table[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Incomplete or duplicated fits: {part}")
        expected_budget = {(model, s, t, c.SEARCH, n) for s in c.SEEDS for t in d.TARGETS for n in c.BUDGETS}
        if len(budget) != len(expected_budget) or set(budget[keys+["budget"]].itertuples(index=False, name=None)) != expected_budget:
            raise ValueError(f"Incomplete or duplicated prefixes: {part}")
        tables.append(table.drop(columns=["ceiling_pct", "plain_pct", "gap_closed", "gap_status",
                                         "fallback", "failed"]))
        budgets.append(budget)
        spectra.append(eig)
    if not tables:
        raise FileNotFoundError("No complete part exports")
    frames = c.reports(pd.concat(tables, ignore_index=True), complete=len(tables)==2)
    budget = pd.concat(budgets, ignore_index=True)
    prefix_failures = budget.loc[budget.budget.ne(200) & (budget.status.ne("ok") |
                              budget.warning.fillna("").ne("") | budget.eval_diverged.gt(0))]
    frames["failures"] = pd.concat([frames["failures"], prefix_failures], ignore_index=True)
    frames.update(budget=budget, eig=pd.concat(spectra, ignore_index=True))
    for name, frame in frames.items():
        save(frame, root/(name+".csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=c.PARTS)
    parser.add_argument("--phase", choices=("freeze", "run", "collect", "combine"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    worker.LABEL.set(c.LABEL)
    if args.phase == "combine":
        return combine(args.out)
    if not args.part:
        parser.error("--part required except for combine")
    if args.phase == "collect":
        return collect(args.out, args.part)
    freeze(args.out, args.part)
    if args.phase == "freeze":
        return
    if jax.default_backend() != "cpu" or not 0 <= args.worker < args.workers:
        raise RuntimeError("Expected valid CPU worker")
    work = args.out/args.part/f"worker{args.worker}"
    work.mkdir(parents=True, exist_ok=True)
    hb, = runner.load_networks(runner.ARCHIVE, work, ("hemibrain",))
    targets, checks = runner.prepare_targets(SimpleNamespace(archive=runner.ARCHIVE, out=work, model="A"),
                                             hb, d.TARGETS)
    setting = d.setting(c.PARTS[args.part])
    hb = fit.configured(hb, setting)
    update = fit.make_update(hb)
    for seed in c.SEEDS[args.worker::args.workers]:
        run_seed(args.out, setting, hb, targets, checks, seed, update)


if __name__ == "__main__":
    main()
