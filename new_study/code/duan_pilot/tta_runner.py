"""Exploratory TTA worker. Requires frozen PR #13 source files."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import BadZipFile

from . import tta_baselines as b, tta_report, confirm_design as d, grid_fit as fit
from . import htta_runner as worker, htta_report, pilot, runner, scoring, swap
from .principle_cache import Confirmation
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

ERRORS = (ValueError, KeyError, TypeError, IndexError, FloatingPointError, OSError,
          EOFError, BadZipFile, np.linalg.LinAlgError, RuntimeError)


def save(frame, path):
    fit.save_csv(frame.assign(run_label=b.LABEL), path)


def freeze(root, part, roots):
    root.mkdir(exist_ok=True, parents=True)
    spec = dict(label=b.LABEL, models=b.PARTS[part], methods=b.METHODS, seeds=d.SEEDS,
                targets=d.TARGETS, confirmation=list(map(str, roots)),
                design=Path(__file__).with_name("TTA_BASELINES.md").read_text(),
                adaptation=b.h.ADAPT.tolist(), evaluation=fit.CUES.tolist())
    path = root / f"{part}_design.json"
    text = json.dumps(spec, indent=2)
    if path.exists() and path.read_text() != text:
        raise ValueError("Incompatible checkpoint directory")
    path.write_text(text)


def jobs(part):
    return [(model, seed) for model in b.PARTS[part] for seed in d.SEEDS]


def load_source(cache, setting, hb, seed):
    data = cache.source(setting.name, seed, hb["N"])
    if data is None:
        raise FileNotFoundError(f"Missing PR #13 {setting.name}/{seed}/source.npz")
    params = jax.tree.map(jnp.asarray, data)
    W = pilot.weights(params, hb)
    controls, _ = fit.measure(setting, hb, params, W, full=True)
    try:
        ref = b.references(params, hb, W)
    except ERRORS as exc:
        ref = dict(error=f"{type(exc).__name__}: {exc}")
    return params, W, controls, ref


def spectra(dest, W, params, net, settled):
    records, failures = [], []
    tid = np.asarray(net["tid"])
    bias = np.asarray(params["b"])[tid]
    tau = np.exp(np.asarray(params["ltau"], dtype=float))[tid]
    for i, state in enumerate(settled):
        row = dict(start=i, cue_rad=fit.CUES[i], status="ok", reason="")
        try:
            values, radius = b.eigenvalues(W, bias, state, net["model"], tau)
            row["discrete_spectral_radius"] = radius
            for name, value in zip(("top1", "top2", "top3", "top4", "top5", "nearest"), values):
                row[name+"_real"], row[name+"_imag"] = value.real, value.imag
        except ERRORS as exc:
            row.update(status="failed", reason=str(exc))
            failures.append(f"eig {i}: {exc}")
        records.append(row)
    save(pd.DataFrame(records), dest/"eig.csv")
    return failures


def evaluate(dest, setting, seed, hb, net, check, source, method, meta, guard_cache):
    params, own, controls, ref = source
    mapped = swap.transfer(params, hb, net, check["target_to_source"])
    path = dest/"fit.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if (str(data["run_label"]) != b.LABEL or str(data["model"]) != setting.name
                    or int(data["seed"]) != seed or str(data["target"]) != net["name"]
                    or str(data["method"]) != method):
                raise ValueError("Fit checkpoint identity mismatch")
            W = jnp.asarray(data["W"])
            meta.update(json.loads(str(data["metadata"])))
    else:
        raw = pilot.weights(mapped, net)
        start = perf_counter()
        if method in (*b.SAFE, b.RANDOM):
            if "m0" not in guard_cache:
                guard_cache["m0"] = float(b.unadapted_norm(
                    mapped, b.h.inputs(net, raw), jnp.asarray(b.h.cues(check)), setting.model))
            meta["m0"] = guard_cache["m0"]
            if not np.isfinite(meta["m0"]):
                raise FloatingPointError("Nonfinite unadapted EPG norm")
        if method == b.CORAL and "coral" in ref:
            meta["coral_masked_terms"] = int(b.coral_terms(ref["coral"])[1].sum())
        W, gain, details = b.adapt(dest, method, setting, seed, hb, net, mapped,
                                   own, raw, check, ref, meta.get("m0"))
        meta.update(details, fit_seconds=perf_counter()-start)
        fit.save_npz(path, run_label=b.LABEL, model=setting.name, target=net["name"],
                     method=method, seed=seed, W=W, log_gain=gain,
                     metadata=json.dumps(meta), adaptation_rad=b.h.cues(check),
                     target_to_source=check["target_to_source"], **mapped)
        (dest/"progress.npz").unlink(missing_ok=True)
    start = perf_counter()
    need_eig = method in (b.h.PLAIN, b.STABLE)
    items, settled = fit.measure(setting, net, mapped, W, check, full=need_eig)
    rows = pd.DataFrame([dict(condition=method, start=i, cue_rad=fit.CUES[i],
                              **scoring.score(item, controls[i])) for i, item in enumerate(items)])
    if len(rows) != len(fit.CUES):
        raise ValueError("Incomplete evaluation")
    save(rows, dest/"results.csv")
    bad = sum(int(item["diverged"]) for item in items)
    status = pd.DataFrame([dict(condition=method, status="ok", reason="", eval_diverged=bad)])
    summary = htta_report.summarize(rows, status, include_gap=False).iloc[0].to_dict()
    meta["seconds"] = meta["fit_seconds"] + perf_counter()-start
    if need_eig:
        failures = spectra(dest, np.asarray(W), mapped, net, settled)
        if failures:
            meta["warning"] = " | ".join(filter(None, [meta["warning"], *failures]))
    return summary


def run_seed(root, cache, model, seed, hb, targets, checks):
    setting = d.setting(model)
    folder = root/model/str(seed)
    hb = fit.configured(hb, setting)
    source, error = None, None
    for target in d.TARGETS:
        check = checks[target]
        guard_cache = {}
        for method in b.METHODS:
            dest = folder/target/method
            done = dest/"status.csv"
            if done.exists():
                continue
            dest.mkdir(exist_ok=True, parents=True)
            meta = dict(warning="", nonfinite=0, eval_diverged=0, intact_pct=np.nan,
                        collapse_rejections=0, coral_masked_terms=0, m0=None)
            start = perf_counter()
            try:
                if check["status"] != "aligned":
                    raise ValueError(check.get("reason", "Unaligned"))
                if source is None and error is None:
                    try:
                        source = load_source(cache, setting, hb, seed)
                    except ERRORS as exc:
                        error = exc
                if error is not None:
                    raise error.with_traceback(None)
                net = fit.configured(targets[target], setting)
                meta.update(evaluate(dest, setting, seed, hb, net, check, source, method, meta, guard_cache))
            except ERRORS as exc:
                meta.update(status="failed", reason=f"{type(exc).__name__}: {exc}",
                            seconds=perf_counter()-start)
                if isinstance(exc, b.Collapse):
                    meta["collapse_rejections"] = exc.collapse_rejections
                    meta["invalid_candidates"] = exc.invalid_candidates
                    meta["warning"] = str(exc)
                    meta["nonfinite"] = int(exc.invalid_candidates > 0)
                if isinstance(exc, FloatingPointError):
                    meta["nonfinite"] = 1
            if meta["eval_diverged"]:
                meta["nonfinite"] = 1
            if meta["status"] != "ok" or meta["warning"]:
                print(b.LABEL, dest, meta.get("reason"), meta["warning"], flush=True)
            save(pd.DataFrame([dict(model=model, seed=seed, target=target, method=method,
                                    analog=b.ANALOG.get(method, ""), **meta)]), done)
        print(b.LABEL, folder, target, flush=True)


def collect(root, part):
    tables, eig = [], []
    for model, seed in jobs(part):
        for target in d.TARGETS:
            for method in b.METHODS:
                dest = root/model/str(seed)/target/method
                status = pd.read_csv(dest/"status.csv")
                if len(status) != 1 or status.run_label.iat[0] != b.LABEL:
                    raise ValueError(f"Invalid status at {dest}")
                tables.append(status)
                if method in (b.STABLE, b.h.PLAIN):
                    path = dest/"eig.csv"
                    frame = pd.read_csv(path) if path.exists() else status[["status", "reason"]]
                    eig.append(frame.assign(model=model, seed=seed, target=target, method=method))
    out = root/part
    out.mkdir(exist_ok=True)
    table = pd.concat(tables, ignore_index=True)
    table["analog"] = table.analog.fillna("")
    frames = tta_report.reports(table)
    frames["eig"] = pd.concat(eig, ignore_index=True)
    for name, frame in frames.items():
        save(frame, out/(name+".csv"))
    combine(root)


def combine(root):
    """Combine complete exports, preferring single-model parts on overlap."""
    tables, spectra_by_model = {}, {}
    for part in b.PARTS:
        folder = root/part
        if not all((folder/name).is_file() for name in ("per_seed.csv", "eig.csv")):
            continue
        table = pd.read_csv(folder/"per_seed.csv")
        eig = pd.read_csv(folder/"eig.csv")
        if not all(frame.run_label.eq(b.LABEL).all() for frame in (table, eig)):
            raise ValueError(f"Incompatible part label in {part}")
        keys = [*tta_report.KEY, "method"]
        expected = {(m, seed, t, method) for m, seed in jobs(part)
                    for t in d.TARGETS for method in b.METHODS}
        if len(table) != len(expected) or set(table[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Incomplete or duplicated fits in {part}")
        for model, rows in table.groupby("model"):
            tables[model] = rows
            spectra_by_model[model] = eig.loc[eig.model.eq(model)]
    if not tables:
        raise FileNotFoundError("No complete baseline part exports found")
    table = pd.concat(tables.values(), ignore_index=True)
    table["analog"] = table.analog.fillna("")
    frames = tta_report.reports(table.drop(columns=["ceiling_pct", "plain_pct"]))
    frames["eig"] = pd.concat(spectra_by_model.values(), ignore_index=True)
    for name, frame in frames.items():
        save(frame, root/(name+".csv"))
    print(b.LABEL, frames["summary"].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=b.PARTS)
    parser.add_argument("--phase", choices=("freeze", "run", "collect", "combine"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--confirmation", type=Path, action="append", default=[])
    args = parser.parse_args()
    worker.LABEL.set(b.LABEL)
    root, part = args.out, args.part
    if args.phase == "combine":
        return combine(root)
    if not part:
        parser.error("--part is required except for combine")
    if args.phase == "collect":
        return collect(root, part)
    cache = Confirmation(args.confirmation)
    if not any(model in cache.roots for model in b.PARTS[part]):
        raise FileNotFoundError(f"{part} requires PR #13 confirmation outputs. No retraining.")
    if args.phase == "freeze":
        return freeze(root, part, args.confirmation)
    if jax.default_backend() != "cpu" or not 0 <= args.worker < args.workers:
        raise RuntimeError("Expected a valid CPU worker")
    work = root/part/f"worker{args.worker}"
    work.mkdir(parents=True, exist_ok=True)
    hb, = runner.load_networks(runner.ARCHIVE, work, ("hemibrain",))
    config = SimpleNamespace(archive=runner.ARCHIVE, out=work, model="A")
    targets, checks = runner.prepare_targets(config, hb, d.TARGETS)
    for model, seed in jobs(part)[args.worker::args.workers]:
        run_seed(root, cache, model, seed, hb, targets, checks)


if __name__ == "__main__":
    main()
