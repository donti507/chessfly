"""CPU workers for PRINCIPLE v1, fixed before results."""
import argparse
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile

from . import grid_fit as fit, confirm_design as d, grid, htta_report, htta_runner as worker
from . import pilot, principle as p, runner, scoring
from .principle_cache import Confirmation

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

ERRORS = (pilot.TrainingFailure, ValueError, FloatingPointError, KeyError, BadZipFile, EOFError)


def freeze(root, part, roots):
    root.mkdir(exist_ok=True, parents=True)
    spec = dict(label=p.LABEL, part=part, seeds=d.SEEDS, settle=grid.SETTLE,
                settings=[asdict(d.setting(m)) for m in p.PARTS[part]],
                headings=fit.CUES.tolist(), hold=scoring.x1.LONG_STEPS,
                confirmation=list(map(str, roots)),
                protocol=Path(__file__).with_name("PRINCIPLE.md").read_text())
    if part == "P1":
        spec.update(conditions=p.COARSE, bins=p.BINS, distance_targets=d.TARGETS)
    else:
        spec.update(conditions=(*p.BASELINES, "MCT"), folds={t: p.fold(t) for t in p.FLIES})
    path = root / "protocol.json"
    text = json.dumps(spec, indent=2)
    if path.exists() and path.read_text() != text:
        raise ValueError("Incompatible checkpoint directory")
    path.write_text(text)


def jobs(part):
    return [(d.setting(m), seed) for m in p.PARTS[part] for seed in d.SEEDS]


def conditions(part):
    if part == "P1":
        return [("hemibrain", c) for c in p.COARSE]
    return [(t, c) for t in p.FLIES for c in (*p.BASELINES, "MCT")]


def fitted(folder, setting, hb, seed, update, cache=None):
    """Separate source and fold checkpoints. Never warm-start MCT from confirmation."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "source.npz"
    failed = folder / "training_failure.txt"
    if failed.exists():
        raise pilot.TrainingFailure(failed.read_text())
    if not path.exists():
        params = cache.source(setting.name, seed, hb["N"]) if cache is not None else None
        origin = "confirmation"
        if params is None:
            origin = "retrained_hemibrain" if cache is not None else "trained_MCT"
            print(p.LABEL, folder, origin, flush=True)
            try:
                params = fit.train(setting, hb, seed, update, folder)
            except pilot.TrainingFailure as exc:
                failed.write_text(f"{origin}: {exc}")
                raise pilot.TrainingFailure(failed.read_text()) from exc
        worker.snapshot(path, model=setting.name, seed=seed, origin=origin, **params)
        (folder / "progress.npz").unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as data:
        keys = ("b", "ltau", "lw0", pilot.MODELS[setting.model][1])
        return {k: jnp.asarray(data[k]) for k in keys}, str(data["origin"])


def scored(method, items, controls):
    if len(items) != grid.HEADINGS or len(controls) != grid.HEADINGS:
        raise ValueError("Incomplete evaluation")
    rows = pd.DataFrame([dict(condition=method, start=i, cue_rad=fit.CUES[i],
                              **scoring.score(item, controls[i])) for i, item in enumerate(items)])
    status = pd.DataFrame([dict(condition=method, status="ok", reason="",
                                eval_diverged=sum(int(item["diverged"]) for item in items))])
    return htta_report.summarize(rows, status, include_gap=False), rows


def mct_update(setting, held, nets):
    if setting.name not in p.PARTS["P2"]:
        raise ValueError("Shared type gains required")
    train = tuple(nets[name] for name in p.fold(held))
    return fit.make_update(train[0], objective=partial(p.shared_loss, nets=train))


class Experiment:
    def __init__(self, root, setting, hb, targets, checks, cache):
        self.setting, self.cache, self.checks = setting, cache, checks
        self.root = root / setting.name
        self.nets = {k: fit.configured(v, setting) for k, v in dict(targets, hemibrain=hb).items()}
        self.hb = self.nets["hemibrain"]
        self.updates = {}

    def source(self, baseline):
        if self.own is None:
            folder = self.folder / "hemibrain"
            if "hemibrain" not in self.updates:
                self.updates["hemibrain"] = fit.make_update(self.hb)
            params, self.origin = fitted(folder, self.setting, self.hb, self.seed,
                                         self.updates["hemibrain"], self.cache)
            if baseline:
                self.own = worker.source(folder, self.setting, self.hb, self.seed, None)
            else:
                W = pilot.weights(params, self.hb)
                controls, _ = fit.measure(self.setting, self.hb, params, W, full=True)
                self.own = params, W, None, controls
        return self.own

    def coarse(self, method):
        params, W, _, controls = self.source(False)
        items = controls
        if method != "original":
            labels = p.groups(self.hb, int(method.split("_")[1]))
            weights = p.coarse(W, labels)
            items, _ = fit.measure(self.setting, self.hb, params, weights, full=True)
        return scored(method, items, controls), self.origin

    def aligned(self, target):
        check = self.checks[target]
        if check["status"] != "aligned":
            raise ValueError(f"{target}: {check.get('reason', 'unaligned')}")
        return check

    def multi(self, target, dest):
        check = self.aligned(target)
        for name in p.fold(target)[1:]:
            self.aligned(name)
        if target not in self.updates:
            self.updates[target] = mct_update(self.setting, target, self.nets)
        params, origin = fitted(dest, self.setting, self.hb, self.seed, self.updates[target])
        net = self.nets[target]
        controls, states = fit.measure(self.setting, self.hb, params, pilot.weights(params, self.hb),
                                       full=True)
        worker.snapshot(dest/"own.npz", states=states, training_flies=p.fold(target),
                        held_out=target, cue_rad=fit.CUES, settle=grid.SETTLE)
        items, _ = fit.measure(self.setting, net, params, pilot.weights(params, net), check, full=True)
        return scored("MCT", items, controls), origin

    def comparator(self, target, method, dest):
        cached = self.cache.comparison(self.setting.name, self.seed, target, method)
        if cached is not None:
            return cached, "confirmation_results"
        check = self.aligned(target)
        print(p.LABEL, dest, "recomputing comparator", flush=True)
        params, W, reference, controls = self.source(True)
        net = self.nets[target]
        worker.run_method(dest, self.setting, method, self.hb, net, params, W,
                          pilot.weights(params, net), check, reference, controls)
        status = pd.read_csv(dest/"status.csv")
        rows = pd.read_csv(dest/"results.csv") if status.status.iat[0] == "ok" else pd.DataFrame()
        summary = htta_report.summarize(rows, status, reference, include_gap=False)
        return (summary, rows), "recomputed_from_" + self.origin

    def run(self, part, seed):
        self.seed, self.own = seed, None
        self.folder = self.root / str(seed)
        for target, method in conditions(part):
            dest = self.folder / target / method
            dest.mkdir(exist_ok=True, parents=True)
            if (dest/"summary.csv").exists():
                continue
            key = dict(model=self.setting.name, seed=seed, target=target, condition=method)
            try:
                if part == "P1":
                    result, origin = self.coarse(method)
                elif method == "MCT":
                    result, origin = self.multi(target, dest)
                else:
                    result, origin = self.comparator(target, method, dest)
                summary, rows = result
            except ERRORS as exc:
                status = "training_failed" if isinstance(exc, pilot.TrainingFailure) else "failed"
                summary = pd.DataFrame([dict(status=status, reason=f"{type(exc).__name__}: {exc}")])
                rows, origin = pd.DataFrame(), "failed"
            if method == "MCT":
                key["training_flies"] = ",".join(p.fold(target))
            if not rows.empty:
                worker.save(rows.assign(**key, origin=origin), dest/"results.csv")
            worker.save(summary.assign(**key, origin=origin, start_rows=len(rows)), dest/"summary.csv")
            print(p.LABEL, key, summary.status.iat[0], summary.iloc[0].get("reason", "")
                  if summary.status.iat[0] != "ok" else "", flush=True)


def collect(root, part):
    summaries, starts = [], []
    for setting, seed in jobs(part):
        for target, method in conditions(part):
            dest = root / setting.name / str(seed) / target / method
            summary = pd.read_csv(dest/"summary.csv")
            if len(summary) != 1 or summary.run_label.iat[0] != p.LABEL:
                raise ValueError(f"Invalid condition checkpoint at {dest}")
            summaries.append(summary)
            if summary.start_rows.iat[0]:
                starts.append(pd.read_csv(dest/"results.csv"))
    table = pd.concat(summaries, ignore_index=True)
    for col in ("eligible", "intact", "collapse", "runaway", "deformed"):
        if col not in table:
            table[col] = np.nan
    worker.save(table, root/"per_seed.csv")
    worker.save(table.loc[table.status.ne("ok")], root/"failures.csv")
    if starts:
        worker.save(pd.concat(starts, ignore_index=True), root/"results.csv")
    pooled = htta_report.pool(table, include_gap=False)
    worker.save(pooled, root/"summary.csv")
    for method, group in pooled.groupby("condition"):
        worker.save(group, root/f"summary_{method}.csv")
    print(p.LABEL, pooled.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=p.PARTS, required=True)
    parser.add_argument("--phase", choices=("freeze", "run", "collect"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--confirmation", type=Path, action="append", default=[])
    args = parser.parse_args()
    worker.LABEL.set(p.LABEL)
    root, part = args.out, args.part
    if args.phase == "freeze":
        Confirmation(args.confirmation)
        return freeze(root, part, args.confirmation)
    if args.phase == "collect":
        return collect(root, part)
    if jax.default_backend() != "cpu" or not 0 <= args.worker < args.workers:
        raise RuntimeError("Expected a valid CPU worker")
    cache = Confirmation(args.confirmation)
    work = root / f"worker{args.worker}"
    work.mkdir(parents=True, exist_ok=True)
    hb, = runner.load_networks(runner.ARCHIVE, work, ("hemibrain",))
    if set(hb["types"]) != set(pilot.TYPES):
        raise ValueError("Incomplete hemibrain source")
    targets, checks = {}, {}
    if part == "P2" or args.worker == 0:
        config = SimpleNamespace(archive=runner.ARCHIVE, out=work, model="A")
        names = d.TARGETS if part == "P1" else p.FLIES
        targets, checks = runner.prepare_targets(config, hb, names)
        if part == "P1":
            worker.save(pd.DataFrame(p.distances(hb, targets, checks)), root/"wiring_distances.csv")
    current = None
    for setting, seed in jobs(part)[args.worker::args.workers]:
        if current is None or setting != current.setting:
            current = Experiment(root, setting, hb, targets, checks, cache)
        current.run(part, seed)


if __name__ == "__main__":
    main()
