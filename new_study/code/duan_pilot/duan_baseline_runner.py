"""Resumable exploratory Duan HOLD baseline on saved search_confirm sources."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import (confirm_design as d, duan_baseline as duan, grid_fit as fit,
               pilot, post_confirmation as post, runner, search_confirm_design as c,
               search_confirm_runner as cf, swap, tta_baselines as b)

PARTS = {"DUAN_A": "A", "DUAN_C": "C"}
COMPARATORS = (c.PLAIN, c.SEARCH, c.MATCHED)
KEY = [*c.KEY, "method"]
LABEL = duan.LABEL


def save(frame, path):
    fit.save_csv(frame.assign(run_label=LABEL), path)


def freeze(out, part, confirmation):
    cf.protocol_marker(confirmation)
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(label=LABEL, part=part, setting=asdict(d.setting(PARTS[part])),
                seeds=c.SEEDS, targets=d.TARGETS, methods=duan.METHODS,
                budget=200, draws=c.DRAWS, random_state=c.RANDOM_STATE,
                adaptation=b.h.ADAPT.tolist(), evaluation=fit.CUES.tolist(),
                confirmation=str(confirmation.resolve()),
                confirmation_marker=(confirmation/"amendment.json").read_text(),
                code_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                             for name in ("DUAN_BASELINE.md", "duan_baseline.py", Path(__file__).name)})
    path = out/f"{part}_design.json"
    value = json.dumps(spec, indent=2)
    if path.exists() and path.read_text() != value:
        raise ValueError("Incompatible Duan exploratory design")
    if not path.exists():
        path.write_text(value)


def selected(dest, method, setting, seed, net, params, raw, check):
    path = dest/"selection.npz"
    identity = dict(run_label=LABEL, model=setting.name, seed=seed, target=net["name"], method=method)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if any(str(data[k]) != str(v) for k,v in identity.items()):
                raise ValueError("Selection checkpoint identity mismatch")
            return data["gain"], json.loads(str(data["meta"]))
    gain, meta = duan.adapt(method, setting.model, seed, net["name"], params,
                            b.h.inputs(net, raw), jnp.asarray(b.h.cues(check)), jnp.asarray(net["counts"].T))
    fit.save_npz(path, **identity, gain=gain, meta=json.dumps(meta))
    return gain, meta


def failure(dest, identity, reason):
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest/"status.csv").exists():
        save(pd.DataFrame([dict(identity, status="failed", warning=reason, intact_pct=np.nan)]),
             dest/"status.csv")


def run_seed(out, confirmation, setting, hb, targets, checks, seed):
    source = confirmation/setting.name/str(seed)
    dest = out/setting.name/str(seed)
    pending = [(t,m) for t in d.TARGETS for m in duan.METHODS
               if not (dest/t/m/"status.csv").exists()]
    if not pending:
        return
    files = [source/"source.npz", source/"own.npz"]
    if not all(p.exists() for p in files):
        if all((source/t/c.PLAIN/"status.csv").exists() for t in d.TARGETS):
            for target, method in pending:
                failure(dest/target/method, dict(model=setting.name, seed=seed, target=target, method=method),
                        "Completed source missing checkpoint")
        else:
            print("Deferred missing source", setting.name, seed, flush=True)
        return
    try:
        params = post.load_source(source, setting.name, seed)
    except cf.ERRORS as exc:
        for target, method in pending:
            failure(dest/target/method, dict(model=setting.name, seed=seed, target=target, method=method),
                    cf.error_text(exc))
        return
    controls = None
    for target, method in pending:
        case = dest/target/method
        case.mkdir(parents=True, exist_ok=True)
        identity = dict(model=setting.name, seed=seed, target=target, method=method)
        check = checks[target]
        if check["status"] != "aligned":
            failure(case, identity, check.get("reason", "Unaligned"))
            continue
        try:
            net = fit.configured(targets[target], setting)
            mapped = swap.transfer(params, hb, net, check["target_to_source"])
            raw = pilot.weights(mapped, net)
        except cf.ERRORS as exc:
            failure(case, identity, cf.error_text(exc))
            continue
        post.fingerprint(case, files, raw, dict(check, counts_sha256=hashlib.sha256(
            np.asarray(net["counts"]).tobytes()).hexdigest()))
        gain, meta = selected(case, method, setting, seed, net, mapped, raw, check)
        # Evaluation-only controls are not passed into selected() or adapt().
        if controls is None:
            start = perf_counter()
            try:
                controls, _ = fit.measure(setting, hb, params, pilot.weights(params, hb), full=True)
            except cf.ERRORS as exc:
                save(pd.DataFrame([dict(dict(identity, **meta), status="failed", fit_status=meta["status"], intact_pct=np.nan,
                                        evaluation_error=cf.error_text(exc))]), case/"status.csv")
                continue
            with (dest/"evaluation_source_cost.jsonl").open("a") as log:
                log.write(json.dumps(dict(model=setting.name, seed=seed, forward_evals=1,
                                          seconds=perf_counter()-start))+"\n")
        details = post.evaluate_once(case/"winner", gain, mapped, setting, net, raw, check, controls, method)
        evaluation_status = details.pop("status")
        details["evaluation_backward_evals"] = details.pop("backward_evals")
        status = meta["status"] if evaluation_status == "ok" else "failed"
        record = dict(identity, **meta)
        record.update(details, status=status, evaluation_status=evaluation_status,
                      fit_status=meta["status"])
        if not np.isfinite(record.get("intact_pct", np.nan)) and evaluation_status == "ok":
            record["warning"] = " | ".join(filter(None, (meta["warning"], "no eligible evaluation cues")))
        fit.save_npz(case/"fit.npz", run_label=LABEL, **identity, log_gain=gain,
                     W=b.h.apply_gains(raw, net["tid"], jnp.asarray(gain)), **mapped)
        save(pd.DataFrame([record]), case/"status.csv")


def paired_statistics(table):
    """Use exactly the existing paired seed resampling with descriptive names."""
    frames = []
    expected = {(m,s,t) for m in "AC" for s in c.SEEDS for t in d.TARGETS}
    for method in duan.METHODS:
        for comparator in COMPARATORS:
            pair = table.loc[table.method.isin([method, comparator])].copy()
            if pair.empty:
                continue
            complete = all(set(pair.loc[pair.method.eq(name), c.KEY].itertuples(index=False, name=None))
                           == expected for name in (method, comparator))
            pair.loc[~pair.status.isin(["ok", "fallback"]), "intact_pct"] = np.nan
            pair["method"] = pair.method.map({method:c.SEARCH, comparator:c.PLAIN})
            stats = c.statistics(pair, complete=complete)
            stats = stats.loc[stats.comparator.eq(c.PLAIN)].drop(columns=["hypothesis", "success"])
            frames.append(stats.assign(method=method, comparator=comparator, complete=complete))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def comparator_rows(confirmation):
    # Existing exported rows can survive Kaggle sessions even if raw statuses do not.
    frames = []
    for part in c.PARTS:
        path = confirmation/part/"per_seed.csv"
        if path.exists():
            frames.append(cf.validated(pd.read_csv(path), part))
        raw = cf.raw_tables(confirmation, part)
        if "per_seed" in raw:
            frames.append(raw["per_seed"])
    path = confirmation/"per_seed.csv"
    if path.exists():
        frames.insert(0, cf.validated(pd.read_csv(path), "combined"))
    if not frames:
        return pd.DataFrame(columns=[*KEY,"status","intact_pct"])
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.loc[rows.method.isin(COMPARATORS) & rows.budget.eq(200)]
    return rows.drop_duplicates(KEY, keep="last")


def collect(out, confirmation):
    rows, pending = [], []
    for model in "AC":
        for seed in c.SEEDS:
            for target in d.TARGETS:
                for method in duan.METHODS:
                    path = out/model/str(seed)/target/method/"status.csv"
                    identity = (model, seed, target, method)
                    if not path.exists():
                        pending.append(dict(zip(KEY, identity)))
                        continue
                    frame = pd.read_csv(path)
                    if (len(frame) != 1 or tuple(frame[KEY].iloc[0]) != identity
                            or frame.run_label.iat[0] != LABEL):
                        raise ValueError(f"Invalid exploratory row: {path}")
                    rows.append(frame)
    save(pd.DataFrame(pending, columns=KEY), out/"pending.csv")
    if not rows:
        return
    results = pd.concat(rows, ignore_index=True)
    save(results, out/"per_seed.csv")
    failed = results.status.ne("ok") | results.warning.fillna("").ne("")
    if "eval_diverged" in results:
        failed |= results.eval_diverged.fillna(0).gt(0)
    save(results.loc[failed], out/"failures.csv")
    table = pd.concat([results, comparator_rows(confirmation)], ignore_index=True)
    save(table, out/"paired_cases.csv")
    save(paired_statistics(table), out/"stats.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--phase", choices=("freeze","run","collect"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if (args.out.resolve().is_relative_to(args.confirmation.resolve())
            or args.confirmation.resolve().is_relative_to(args.out.resolve())):
        parser.error("Use a separate exploratory output root")
    if not 0 <= args.worker < args.workers:
        parser.error("Invalid worker")
    freeze(args.out, args.part, args.confirmation)
    if args.phase == "collect":
        collect(args.out, args.confirmation)
    elif args.phase == "run":
        if jax.default_backend() != "cpu":
            raise RuntimeError("Expected CPU backend")
        work = args.out/args.part/f"worker{args.worker}"
        work.mkdir(parents=True, exist_ok=True)
        hb, = runner.load_networks(runner.ARCHIVE, work, ("hemibrain",))
        targets, checks = runner.prepare_targets(SimpleNamespace(archive=runner.ARCHIVE, out=work, model="A"),
                                                 hb, d.TARGETS)
        setting = d.setting(PARTS[args.part])
        hb = fit.configured(hb, setting)
        for seed in c.SEEDS[args.worker::args.workers]:
            run_seed(args.out, args.confirmation, setting, hb, targets, checks, seed)


if __name__ == "__main__":
    main()
