"""HTTA CPU worker. A fit never consumes a score or an evaluation heading."""
import argparse
from dataclasses import asdict
from contextvars import ContextVar
from . import confirm_design as d
import json
from pathlib import Path
from types import SimpleNamespace

from . import htta as h, grid, grid_fit as fit, htta_report, pilot, runner, scoring, swap
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd


LABEL = ContextVar("run_label", default=h.LABEL)


def design(part):
    if part in d.PARTS:
        return d
    return SimpleNamespace(PARTS=h.PARTS, SEEDS=grid.SEEDS, TARGETS=grid.TARGETS,
                           METHODS=h.METHODS, LABEL=h.LABEL,
                           setting=lambda model: grid.Setting(model, model))


def save(frame, path):
    fit.save_csv(frame.assign(run_label=LABEL.get()), path)


def snapshot(path, **values):
    fit.save_npz(path, run_label=LABEL.get(), **values)


def protocol(root, part):
    root.mkdir(exist_ok=True, parents=True)
    plan = design(part)
    spec = dict(label=plan.LABEL, part=part, models=plan.PARTS[part], targets=plan.TARGETS,
                seeds=plan.SEEDS, methods=plan.METHODS, optimizer="Adam", lr=h.LR,
                updates=h.STEPS, adaptation_rad=h.ADAPT.tolist(), evaluation_rad=fit.CUES.tolist(),
                settle=grid.SETTLE, hold=h.LONG_STEPS, gap_min_pp=5, std_weight=.5,
                min_setpoint=h.MIN_SETPOINT)
    if plan is d:
        spec.update(settings=[asdict(d.setting(m)) for m in d.PARTS[part]],
                    draws=d.DRAWS, random_state=d.RANDOM_STATE,
                    protocol=Path(__file__).with_name("CONFIRMATION.md").read_text())
    path = root / "protocol.json"
    text = json.dumps(spec, indent=2)
    if path.exists() and path.read_text() != text:
        raise ValueError("Incompatible checkpoint directory")
    path.write_text(text)


def optimize(folder, method, model, params, arrays, headings, reference):
    """Restart each method from zero, or resume its own Adam checkpoint."""
    oracle = method == h.ORACLE
    size, meanstd = (6, False) if oracle else h.VARIANTS[method]
    if not oracle:
        needed = reference if meanstd else reference[:1]
        if not np.isfinite(needed).all():
            raise FloatingPointError("Non-finite source set point")
        if np.all(needed < h.MIN_SETPOINT):
            raise ValueError("All applicable set points below 1e-6")
    gain = jnp.zeros((6,) if size == 6 else (6, 6))
    state = (jnp.zeros_like(gain), jnp.zeros_like(gain))
    start = 0
    progress = folder / "progress.npz"
    if progress.exists():
        with np.load(progress, allow_pickle=False) as data:
            gain = jnp.asarray(data["gain"])
            state = (jnp.asarray(data["m"]), jnp.asarray(data["v"]))
            start = int(data["step"])
    for step in range(start+1, h.STEPS+1):
        inputs = gain, state, step, params, arrays, headings
        if oracle:
            gain, state, value, ok = h.oracle_step(*inputs, model)
        else:
            gain, state, value, ok = h.adapt_step(*inputs, reference, model, meanstd)
        if not bool(ok):
            raise FloatingPointError(f"Non-finite loss, gradient or Adam state at step {step}")
        if step % 50 == 0 and step < h.STEPS:
            snapshot(progress, gain=gain, step=step, m=state[0], v=state[1])
    return gain, float(value)


def fit_method(folder, method, setting, hb, net, params, own_W, raw_W, check, reference):
    arrays = h.inputs(net, raw_W)
    headings = jnp.asarray(h.cues(check))
    gain, value = np.empty(0), np.nan
    if method == h.PLAIN:
        W = raw_W
    elif method == h.STATIC:
        W = grid.normalize(own_W, raw_W, hb["tid"], net["tid"], "typenorm")
    else:
        gain, value = optimize(folder, method, setting.model, params, arrays, headings, reference)
        W = h.apply_gains(raw_W, net["tid"], gain)
    if not np.isfinite(np.asarray(W)).all():
        raise FloatingPointError("Non-finite final weights")
    snapshot(folder / "fit.npz", method=method, model=setting.name, W=W, log_gain=gain,
             last_preupdate_loss=value, adaptation_rad=headings,
             target_to_source=check["target_to_source"], **params)
    (folder / "progress.npz").unlink(missing_ok=True)
    return W


def run_method(folder, setting, method, hb, net, params, own_W, raw_W, check, reference, controls):
    folder.mkdir(exist_ok=True, parents=True)
    done = folder / "status.csv"
    if done.exists():
        return
    path = folder / "fit.npz"
    try:
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                W = jnp.asarray(data["W"])
        else:
            W = fit_method(folder, method, setting, hb, net, params, own_W, raw_W,
                           check, reference)
    except (FloatingPointError, ValueError) as exc:
        status = "nonfinite" if isinstance(exc, FloatingPointError) else "undefined"
        print(LABEL.get(), folder, status, exc, flush=True)
        save(pd.DataFrame([dict(condition=method, status=status, reason=str(exc))]), done)
        return
    items, settled = fit.measure(setting, net, params, W, check, full=True)
    snapshot(folder / "settled.npz", states=settled, cue_rad=fit.CUES, settle=grid.SETTLE)
    rows = [dict(condition=method, start=i, cue_rad=fit.CUES[i],
                 **scoring.score(item, controls[i])) for i, item in enumerate(items)]
    save(pd.DataFrame(rows), folder / "results.csv")
    bad = sum(int(item["diverged"]) for item in items)
    save(pd.DataFrame([dict(condition=method, status="ok", reason="", eval_diverged=bad)]), done)


def source(folder, setting, hb, seed, update):
    path = folder / "source.npz"
    if not path.exists():
        params = fit.train(setting, hb, seed, update, folder)
        snapshot(path, model=setting.name, seed=seed, **params)
        (folder / "progress.npz").unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as data:
        params = {k: jnp.asarray(data[k]) for k in ("b", "ltau", "lw0", pilot.MODELS[setting.model][1])}
    W = pilot.weights(params, hb)
    points, finite = h.setpoints(params, h.inputs(hb, W), jnp.asarray(h.ADAPT), setting.model)
    reference = np.asarray(points)
    if not bool(finite):
        reference = np.full_like(reference, np.nan)
    excluded = reference < h.MIN_SETPOINT
    save(pd.DataFrame(dict(model=setting.name, seed=seed, cell_type=pilot.TYPES,
                           mean_excluded=excluded[0], std_excluded=excluded[1],
                           excluded_mean_types=excluded[0].sum(), excluded_std_types=excluded[1].sum(),
                           mean=reference[0], std=reference[1],
                           finite=bool(finite) and np.isfinite(reference).all())), folder / "setpoints.csv")
    controls, states = fit.measure(setting, hb, params, W, full=True)
    snapshot(folder / "own.npz", states=states, setpoints=reference, cue_rad=fit.CUES,
             adaptation_rad=h.ADAPT, model=setting.name, seed=seed, **params)
    save(pd.DataFrame([dict(start=i, **scoring.score(c, c)) for i, c in enumerate(controls)]),
         folder / "own.csv")
    return params, W, reference, controls


def run_seed(root, setting, hb, targets, checks, seed, update, plan=None):
    if plan is None:
        plan = design("H1")
    folder = root / setting.name / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    done = folder / "summary.csv"
    if done.exists():
        return
    failure = None
    try:
        params, W, reference, controls = source(folder, setting, hb, seed, update)
    except pilot.TrainingFailure as exc:
        failure = str(exc)
    reports = []
    for name in plan.TARGETS:
        check = checks[name]
        key = dict(model=setting.name, seed=seed, target=name)
        if failure or check["status"] != "aligned":
            status = "training_failed" if failure else "skipped"
            report = pd.DataFrame(dict(condition=plan.METHODS, status=status,
                                       reason=failure or check.get("reason", "")))
            reports.append(htta_report.summarize(pd.DataFrame(), report).assign(**key))
            continue
        net = fit.configured(targets[name], setting)
        mapped = swap.transfer(params, hb, net, check["target_to_source"])
        raw = pilot.weights(mapped, net)
        statuses, outputs = [], []
        for method in plan.METHODS:
            dest = folder / name / method
            run_method(dest, setting, method, hb, net, mapped, W, raw, check, reference, controls)
            status = pd.read_csv(dest / "status.csv")
            statuses.append(status)
            if status.status.iat[0] == "ok":
                outputs.append(pd.read_csv(dest / "results.csv"))
        rows = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()
        if not rows.empty:
            save(rows.assign(**key), folder / name / "results.csv")
        reports.append(htta_report.summarize(rows, pd.concat(statuses, ignore_index=True), reference).assign(**key))
        print(LABEL.get(), key, flush=True)
    save(pd.concat(reports, ignore_index=True), done)


def collect(root, part):
    plan = design(part)
    folders = [root / model / str(seed) for model in plan.PARTS[part] for seed in plan.SEEDS]
    table = pd.concat([pd.read_csv(d/"summary.csv") for d in folders], ignore_index=True)
    save(table, root / "per_seed.csv")
    summary = htta_report.pool(table)
    save(summary, root / "summary.csv")
    paths = [d/"setpoints.csv" for d in folders if (d/"setpoints.csv").exists()]
    if paths:
        save(pd.concat(map(pd.read_csv, paths), ignore_index=True), root / "setpoints.csv")
    paths = [d/name/"results.csv" for d in folders for name in plan.TARGETS if (d/name/"results.csv").exists()]
    if paths:
        save(pd.concat(map(pd.read_csv, paths), ignore_index=True), root / "results.csv")
    print(LABEL.get(), summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=(*h.PARTS, *d.PARTS), required=True)
    parser.add_argument("--phase", choices=("freeze", "run", "collect"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    plan = design(args.part)
    token = LABEL.set(plan.LABEL)
    try:
        execute(args, plan)
    finally:
        LABEL.reset(token)


def execute(args, plan):
    if args.phase == "freeze":
        return protocol(args.out, args.part)
    if args.phase == "collect":
        return collect(args.out, args.part)
    if jax.default_backend() != "cpu" or not 0 <= args.worker < args.workers:
        raise RuntimeError("Expected a valid CPU worker")
    work = args.out / f"worker{args.worker}"
    work.mkdir(parents=True, exist_ok=True)
    hb, = runner.load_networks(runner.ARCHIVE, work, ("hemibrain",))
    if set(hb["types"]) != set(pilot.TYPES):
        raise ValueError("Incomplete source")
    config = SimpleNamespace(archive=runner.ARCHIVE, out=work, model="A")
    targets, checks = runner.prepare_targets(config, hb, plan.TARGETS)
    for i, model in enumerate(plan.PARTS[args.part]):
        setting = plan.setting(model)
        net = fit.configured(hb, setting)
        update = fit.make_update(net)
        for pos, seed in enumerate(plan.SEEDS):
            if (i * len(plan.SEEDS) + pos) % args.workers == args.worker:
                run_seed(args.out, setting, net, targets, checks, seed, update, plan)


if __name__ == "__main__":
    main()
