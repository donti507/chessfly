"""Exploratory fixed grids. Run phases in order via kaggle_grids.py."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from . import grid, grid_fit as fit, grid_eval, runner, pilot


def settings(part):
    return {"A": grid.BASE, "B1": grid.DIAL, "B2": grid.EFFORT}[part]


def initial_seeds(part):
    return grid.SELECTION_SEEDS if part == "B2" else grid.SEEDS


def fit_plan(root, part, phase):
    if phase == "fit":
        return settings(part), initial_seeds(part)
    if phase == "extend" and part == "B2":
        return chosen(root, part), tuple(i for i in grid.SEEDS if i not in grid.SELECTION_SEEDS)
    raise ValueError(f"Unexpected fit phase {phase} for {part}")


def fit_table(directory, seeds):
    return pd.concat([pd.read_csv(directory / str(i) / "fit.csv") for i in seeds],
                     ignore_index=True)


def freeze(root, part):
    root.mkdir(exist_ok=True, parents=True)
    protocol = dict(analysis=grid.LABEL, part=part, settings=list(map(asdict, settings(part))),
                    targets=grid.TARGETS, modes=grid.MODES, seeds=grid.SEEDS,
                    settle=grid.SETTLE, headings=grid.HEADINGS, steps=fit.LONG_STEPS,
                    normalization="absolute weights per postsynaptic cell",
                    selection_seeds=grid.SELECTION_SEEDS if part == "B2" else (),
                    selection="minimum pooled own exclusions among complete fits, grid order breaks ties"
                    if part == "B2" else None)
    path = root / "protocol.json"
    text = json.dumps(protocol, indent=2)
    if path.exists() and path.read_text() != text:
        raise ValueError("Output directory belongs to another protocol")
    path.write_text(text)


def select(root, part):
    rows, counts = [], {}
    seeds = initial_seeds(part)
    for setting in settings(part):
        directory = root / setting.name
        table = fit_table(directory, seeds)
        fit.save_csv(table, directory / ("selection_fits.csv" if part == "B2" else "fits.csv"))
        complete = (table.seed.tolist() == list(seeds) and table.status.eq("completed").all()
                    and table.starts.eq(grid.HEADINGS).all() and table.excluded.notna().all())
        excluded = int(table.excluded.sum()) if complete else None
        counts[setting.name] = excluded
        rows.append(dict(**asdict(setting), complete=complete, excluded=excluded,
                         seeds=",".join(map(str, seeds)), starts=int(table.starts.sum()),
                         exclusion_pct=100*excluded/(grid.HEADINGS*len(seeds)) if complete else None))
    result = pd.DataFrame(rows)
    if part == "B2":
        candidates = result[result.relative_floor].copy()
        winners = [grid.choose(m, counts) for m in "CD"]
        candidates["selected"] = candidates.name.isin([s.name for s in winners if s])
        fit.save_csv(candidates, root / "selection.csv")
        print(grid.LABEL, candidates.to_string(index=False), flush=True)
    fit.save_csv(result, root / "own_fits.csv")


def chosen(root, part):
    if part != "B2":
        return settings(part)
    table = pd.read_csv(root / "selection.csv")
    winners = set(table.loc[table.selected, "name"])
    return tuple(s for s in grid.EFFORT if s.name in winners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", required=True, choices=["A", "B1", "B2"])
    parser.add_argument("--phase", choices=["freeze", "fit", "select", "extend", "evaluate", "collect"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root, part = args.out, args.part
    if not 0 <= args.worker < args.workers:
        parser.error("invalid worker index")
    if args.phase == "freeze":
        freeze(root, part)
        return
    if args.phase == "select":
        select(root, part)
        return
    if args.phase == "collect":
        checks = json.loads((root / "worker0/alignment.json").read_text())
        rows = []
        for s in chosen(root, part):
            if part == "B2":
                fit.save_csv(fit_table(root / s.name, grid.SEEDS), root / s.name / "fits.csv")
            rows.extend(grid_eval.collect(s, root / s.name, checks))
        fit.save_csv(pd.DataFrame(rows), root / "dose_response.csv")
        print(grid.LABEL, pd.DataFrame(rows).to_string(index=False))
        return
    if fit.jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    tmp = root / f"worker{args.worker}"
    tmp.mkdir(exist_ok=True, parents=True)
    hb, = runner.load_networks(runner.ARCHIVE, tmp, ("hemibrain",))
    if set(hb["types"]) != set(pilot.TYPES):
        raise ValueError("Incomplete hemibrain")
    if args.phase in ("fit", "extend"):
        candidates, seeds = fit_plan(root, part, args.phase)
        for i, setting in enumerate(candidates):
            net = fit.configured(hb, setting)
            update = fit.make_update(net)
            for j, seed in enumerate(seeds):
                if (i * len(seeds) + j) % args.workers == args.worker:
                    fit.fit_one(setting, net, seed, update, root / setting.name / str(seed))
        return
    selected = chosen(root, part)
    config = SimpleNamespace(archive=runner.ARCHIVE, out=tmp, model="A")
    targets, checks = runner.prepare_targets(config, hb, grid.TARGETS)
    for name, net in targets.items():
        checks[name].update(grid.distance(hb, net))
    (tmp / "alignment.json").write_text(json.dumps(checks, indent=2, allow_nan=False))
    for i, setting in enumerate(selected):
        nets = {k: fit.configured(v, setting) for k, v in targets.items()}
        for seed in grid.SEEDS:
            if (i * len(grid.SEEDS) + seed) % args.workers == args.worker:
                grid_eval.evaluate_seed(setting, fit.configured(hb, setting), nets, checks,
                                        seed, root / setting.name / str(seed))


if __name__ == "__main__":
    main()
