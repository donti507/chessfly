"""Resumable CPU new-seed confirmation; only completed parts enter pooled inference."""
import argparse
from dataclasses import asdict
import json
import hashlib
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
    fit.save_csv(frame.assign(run_label=c.LABEL, amendment=c.AMENDMENT), path)


def protocol_marker(root, create=False):
    """Refuse pre-amendment checkpoints, including directories with no protocol."""
    spec = Path(__file__).with_name("CONFIRM_SEARCH.md").read_bytes()
    marker = root/"amendment.json"
    expected = json.dumps(dict(amendment=c.AMENDMENT, protocol_sha256=hashlib.sha256(spec).hexdigest()))
    if marker.exists():
        if marker.read_text() != expected:
            raise ValueError("Incompatible amendment checkpoint")
    elif create:
        if root.exists() and any(root.iterdir()):
            raise ValueError("Existing CF output without amendment marker; stop")
        root.mkdir(exist_ok=True, parents=True)
        marker.write_text(expected)
    else:
        raise ValueError("Missing amendment marker; stop")


def freeze(root, part):
    protocol_marker(root, create=True)
    spec = dict(label=c.LABEL, part=part, setting=asdict(d.setting(c.PARTS[part])),
                seeds=c.SEEDS, targets=d.TARGETS, methods=c.part_methods(part), amendment=c.AMENDMENT, budgets=c.BUDGETS,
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
                coral_masked_terms=0, selected=-1, seconds=0., fit_seconds=0.,
                forward_evals=0, backward_evals=0, reused_forward_evals=0,
                reused_backward_evals=0, reused_fit_seconds=0.)


def error_text(exc):
    return f"{type(exc).__name__}: {exc}"


def load_selection(path, method, model, seed, target):
    with np.load(path, allow_pickle=False) as data:
        if (str(data["run_label"]), int(data["amendment"]), str(data["model"]),
            int(data["seed"]), str(data["target"]), str(data["method"])) != (
                c.LABEL, c.AMENDMENT, model, seed, target, method):
            raise ValueError("Selection checkpoint mismatch")
        budgets = c.BUDGETS if method == c.SEARCH else (200,)
        return {budget: (data[f"gain_{budget}"], json.loads(str(data[f"meta_{budget}"])))
                for budget in budgets}


def plan(dest, method, setting, seed, net, mapped, raw, check, ref, m0, source, winner=None):
    path = dest/"selection.npz"
    budgets = c.BUDGETS if method == c.SEARCH else (200,)
    if path.exists():
        return load_selection(path, method, setting.name, seed, net["name"])
    start = perf_counter()
    counts = dict(forward_evals=0, backward_evals=0)
    try:
        selected = adapt.adapt(method, setting, seed, net, mapped, raw, check, ref, m0,
                               counts, source=source, winner=winner)
    except ERRORS as exc:
        if method == c.PLAIN:
            raise
        if method == c.HYBRID and winner is not None and winner[1]["status"] == "ok":
            selected = {200: (winner[0], dict(status="ok", selected=0, loss=winner[1]["loss"],
                                               warning=error_text(exc)))}
        else:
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
        for name, value in counts.items():
            meta.setdefault(name, value)
        meta.update(fit_seconds=perf_counter()-start, m0=m0 if np.isfinite(m0) else None)
        if winner is not None:
            for name in ("forward_evals", "backward_evals", "fit_seconds"):
                meta["reused_"+name] = winner[1].get(name, 0)
        records[f"gain_{budget}"] = gain
        records[f"meta_{budget}"] = json.dumps(meta)
        selected[budget] = (gain, meta)
    fit.save_npz(path, run_label=c.LABEL, amendment=c.AMENDMENT, model=setting.name, seed=seed, target=net["name"],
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
    structural_rows = meta.pop("structural_rows", None)
    if structural_rows is not None:
        save(pd.DataFrame(structural_rows).assign(model=setting.name, seed=seed, target=net["name"]),
             dest/"structural.csv")
    meta.update({f"gain_{i}": float(g) for i,g in enumerate(gain)})
    start = perf_counter()
    W = b.h.apply_gains(raw, net["tid"], jnp.asarray(gain))
    key = np.asarray(gain, dtype=np.float64).tobytes()
    need_eig = budget == 200 and method in EIG_METHODS
    try:
        fit.save_npz(dest/"fit.npz", run_label=c.LABEL, amendment=c.AMENDMENT, model=setting.name, seed=seed,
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


def run_seed(root, setting, hb, targets, checks, seed, update, part):
    folder = root/setting.name/str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    methods = c.part_methods(part)
    extra = part.endswith("_extra")
    expected = [dest/"status.csv" for target in d.TARGETS for method in methods
                for _, dest in entries(folder/target, method)]
    if all(path.exists() for path in expected):
        return
    if extra and not (folder/"source.npz").exists():
        # A failed completed source is reportable; an unfinished source is deferred.
        if not all((folder/t/c.PLAIN/"status.csv").exists() for t in d.TARGETS):
            print("Deferred extra seed; source unavailable", setting.name, seed, flush=True)
            return
        source_error = "Base source training failed; extra methods unavailable"
        for target in d.TARGETS:
            for method in methods:
                for budget, dest in entries(folder/target, method):
                    failed(dest, setting.name, seed, target, method, budget, source_error)
        return
    try:
        if extra:
            with np.load(folder/"source.npz", allow_pickle=False) as source_data:
                if (str(source_data["run_label"]), str(source_data["model"]), int(source_data["seed"])) != (
                        c.LABEL, setting.name, seed):
                    raise ValueError("Source checkpoint identity mismatch")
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
        for method in methods:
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
                winner = None
                if method == c.HYBRID:
                    path = folder/target/c.SEARCH/"selection.npz"
                    if not path.exists():
                        done = folder/target/c.SEARCH/"status.csv"
                        if not done.exists():
                            print("Deferred hybrid; search checkpoint unavailable", target, seed, flush=True)
                            continue
                        status = validated(pd.read_csv(done), part)
                        if status.status.iat[0] != "failed":
                            raise ValueError("Completed search missing selection checkpoint")
                        winner = (np.zeros(6), dict(status="fallback", warning="Base search failed without selection"))
                    else:
                        winner = load_selection(path, c.SEARCH, setting.name, seed, target)[200]
                selected = plan(dest, method, setting, seed, net, mapped, raw, check, target_ref, m0,
                                (own, hb["tid"]), winner)
                reuse = {}
                # Evaluate primary first, then reuse it for matching prefixes.
                for budget, path in reversed(items):
                    gain, meta = selected[budget]
                    evaluate(path, setting, net, seed, method, budget, mapped, raw,
                             check, controls, gain, meta, reuse)
            except ERRORS as exc:
                for budget, path in items:
                    failed(path, setting.name, seed, target, method, budget, error_text(exc))


def validated(frame, part):
    if not frame.empty and (not frame.run_label.eq(c.LABEL).all()
                            or not frame.amendment.eq(c.AMENDMENT).all()):
        raise ValueError(f"Incompatible export: {part}")
    return frame


def raw_tables(root, part):
    model = c.PARTS[part]
    tables = {"per_seed": [], "budget": [], "eig": [], "structural": []}
    for seed in c.SEEDS:
        for target in d.TARGETS:
            for method in c.part_methods(part):
                for budget, dest in entries(root/model/str(seed)/target, method):
                    status_path = dest/"status.csv"
                    if not status_path.exists():
                        continue
                    row = validated(pd.read_csv(status_path), part)
                    if len(row) != 1 or tuple(row[[*c.KEY,"method","budget"]].iloc[0]) != (
                            model, seed, target, method, budget):
                        raise ValueError(f"Invalid status: {dest}")
                    if budget == 200:
                        tables["per_seed"].append(row)
                    if method == c.SEARCH:
                        tables["budget"].append(row)
                    if method in EIG_METHODS and budget == 200:
                        path = dest/"eig.csv"
                        eig = pd.read_csv(path) if path.exists() else row[["status", "reason"]]
                        tables["eig"].append(eig.assign(model=model, seed=seed, target=target, method=method))
                    if method == c.STRUCTURAL and (dest/"structural.csv").exists():
                        tables["structural"].append(validated(pd.read_csv(dest/"structural.csv"), part))
    return {name: pd.concat(rows, ignore_index=True) for name,rows in tables.items() if rows}


def collect(root, part):
    protocol_marker(root)
    out = root/part
    out.mkdir(exist_ok=True)
    for name, frame in raw_tables(root, part).items():
        path = out/(name+".csv")
        if path.exists():
            previous = validated(pd.read_csv(path), part)
            frame = merge_rows([previous, frame], name)
        save(frame, path)
    path = out/"per_seed.csv"
    if path.exists():
        part_table = validated(pd.read_csv(path), part)
        frames = c.reports(part_table)
        for name in ("summary","stats","failures"):
            save(frames[name], out/(name+".csv"))
    combine(root)


def merge_rows(frames, name):
    """Prefer raw checkpoint rows over earlier exports, preserving partial sessions."""
    keys = [*c.KEY, "method"]
    if name == "budget":
        keys += ["budget"]
    if name == "eig":
        keys += ["start"]
    if name == "structural":
        keys = [*c.KEY, "cell_type"]
    frame = pd.concat(frames, ignore_index=True)
    if name == "eig" and "start" not in frame:
        frame["start"] = np.nan
    return frame.drop_duplicates(keys, keep="last")


def combine(root):
    protocol_marker(root)
    tables = {name: [] for name in ("per_seed", "budget", "eig", "structural")}
    for part, model in c.PARTS.items():
        folder = root/part
        raw = raw_tables(root, part)
        for name in tables:
            path = folder/(name+".csv")
            if path.exists():
                tables[name].append(validated(pd.read_csv(path), part))
            if name in raw:
                tables[name].append(raw[name])
    if not tables["per_seed"]:
        raise FileNotFoundError("No confirmation status rows")
    combined = {name: merge_rows(frames, name) for name,frames in tables.items() if frames}
    table = combined["per_seed"].drop(columns=["ceiling_pct", "plain_pct", "gap_closed", "gap_status",
                                               "fallback", "failed", "original_ceiling_pct",
                                               "original_gap_closed"], errors="ignore")
    keys = set(table[[*c.KEY,"method"]].itertuples(index=False, name=None))
    def expected(methods):
        return {(model,s,t,m) for model in ("A","C") for s in c.SEEDS
                for t in d.TARGETS for m in methods}
    if not keys <= expected(c.METHODS):
        raise ValueError("Unknown confirmation row")
    expected_budget = {(model,s,t,c.SEARCH,n) for model in ("A","C") for s in c.SEEDS
                       for t in d.TARGETS for n in c.BUDGETS}
    budget_keys = (set(combined["budget"][[*c.KEY,"method","budget"]].itertuples(index=False,name=None))
                   if "budget" in combined else set())
    complete = expected(c.BASE_METHODS) <= keys and expected_budget <= budget_keys
    complete_extra = complete and expected(c.EXTRA_METHODS) <= keys
    frames = c.reports(table, complete=complete, complete_extra=complete_extra)
    if "budget" in combined:
        budget = combined["budget"]
        prefix_failures = budget.loc[budget.budget.ne(200) & (budget.status.ne("ok") |
                                  budget.warning.fillna("").ne("") | budget.eval_diverged.gt(0))]
        frames["failures"] = pd.concat([frames["failures"], prefix_failures], ignore_index=True)
        frames["budget"] = budget
    if "eig" in combined:
        frames["eig"] = combined["eig"]
    if "structural" in combined:
        structural = combined["structural"]
        # Join on type index and exact source/target identity, with fit status visible.
        for method, prefix in ((c.SEARCH, "search"), (c.ORACLE, "oracle")):
            gain_columns = [f"gain_{i}" for i in range(6)]
            comparator = table.loc[table.method.eq(method)].reindex(
                columns=[*c.KEY, "status", *gain_columns])
            long = comparator.melt(id_vars=[*c.KEY,"status"], value_vars=gain_columns,
                                   var_name="cell_type", value_name=prefix+"_log_gain")
            long["cell_type"] = long.cell_type.map(dict(zip(gain_columns,c.TYPES)))
            structural = structural.merge(long.rename(columns={"status": prefix+"_status"}),
                                          on=[*c.KEY,"cell_type"], how="left", validate="one_to_one")
        frames["structural"] = structural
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
        run_seed(args.out, setting, hb, targets, checks, seed, update, args.part)


if __name__ == "__main__":
    main()
