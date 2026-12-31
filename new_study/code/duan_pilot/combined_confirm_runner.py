"""Fresh-seed combined-objective grid and optional saved-source oracle."""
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

from . import (combined_confirm as cb, confirm_design as d, duan_baseline as duan,
               grid_fit as fit, htta_runner as worker, pilot, post_confirmation as post,
               runner, search_confirm_design as c, search_confirm_runner as cf,
               swap, tta_baselines as b)

KEY = [*c.KEY,"method"]


def save(frame,path):
    fit.save_csv(frame.assign(run_label=cb.LABEL),path)


def freeze(out,part):
    out.mkdir(parents=True,exist_ok=True)
    spec = dict(label=cb.LABEL, seeds=cb.SEEDS, targets=d.TARGETS, methods=cb.METHODS,
                settings={m:asdict(d.setting(m)) for m in "AC"}, draws=c.DRAWS,
                random_state=c.RANDOM_STATE, adaptation=b.h.ADAPT.tolist(),evaluation=fit.CUES.tolist(),
                code_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                             for n in ("CONFIRM_COMBINED.md","combined_confirm.py",Path(__file__).name)})
    path = out/"combined_design.json"
    value = json.dumps(spec,indent=2)
    if path.exists():
        if path.read_text()!=value:
            raise ValueError("Incompatible combined design")
    elif part.startswith("ORC") or any(out.iterdir()):
        raise ValueError("Missing combined design; use a fresh CB root")
    else:
        path.write_text(value)


def plan(dest,setting,seed,net,params,raw,check,reference,reference_error):
    path = dest/"selection.npz"
    scores = dest/"candidate_scores.csv"
    starts = duan.candidates(setting.name,seed,net["name"])
    identity = dict(run_label=cb.LABEL,model=setting.name,seed=seed,target=net["name"])
    if path.exists():
        table = pd.read_csv(scores,float_precision="round_trip")
        if not np.array_equal(table.candidate,np.arange(200)) or not np.array_equal(table[cb.GAINS],starts):
            raise ValueError("Candidate checkpoint mismatch")
        with np.load(path,allow_pickle=False) as data:
            if any(str(data[k])!=str(v) for k,v in identity.items()):
                raise ValueError("Selection identity mismatch")
            if str(data["scores_sha256"])!=hashlib.sha256(scores.read_bytes()).hexdigest():
                raise ValueError("Candidate scores changed")
            return {m:(data[f"gain_{i}"],json.loads(str(data[f"meta_{i}"]))) for i,m in enumerate(cb.METHODS)}
    start = perf_counter()
    counts = dict(forward_evals=0,backward_evals=0,preparation_forward_evals=0)
    arrays = b.h.inputs(net,raw)
    cues = jnp.asarray(b.h.cues(check))
    C = jnp.asarray(net["counts"].T)
    valid_C = bool(np.isfinite(C).all() and (C>=0).all() and (C>0).any())
    ref_ok = not reference_error
    if not ref_ok:
        reference = jnp.full((2,6),jnp.nan)
    warning = ""
    try:
        counts["preparation_forward_evals"] += 1
        m0 = float(b.unadapted_norm(params,arrays,cues,setting.model))
        if not np.isfinite(m0):
            raise FloatingPointError("Nonfinite unadapted EPG norm")
        def score(g):
            return cb.both_losses(g,params,arrays,cues,reference,C,setting.model,m0)
        table = cb.score_table(starts,score,counts,ref_ok,valid_C)
        if table.error.ne("").any():
            raise RuntimeError("Shared candidate objective exception; see candidate_scores.csv")
        def mean_guard(g):
            counts["forward_evals"] += 1
            try:
                _,_,flags = score(jnp.asarray(g))
                return flags
            except cf.ERRORS as exc:
                counts["mean_guard_error"] = cf.error_text(exc)
                return False,False,False
        selected = cb.select(table,mean_guard)
    except cf.ERRORS as exc:
        warning = cf.error_text(exc)
        # Match the original fit-exception fallback; retain completed table if any.
        if "table" not in locals():
            table = cb.rank_table(pd.DataFrame(dict(candidate=np.arange(200),htta_loss=np.nan,
                                 duan_loss=np.nan,finite=False,burst=False,collapsed=False,
                                 attempted=False,error=warning,
                                 **dict(zip(cb.GAINS,starts.T)))))
        selected = cb.select(table.iloc[:0],lambda g: (False,False,False))
    save(table,scores)
    records = {}
    for i,m in enumerate(cb.METHODS):
        gain,meta = selected[m]
        extra = warning if m!=c.PLAIN else ""
        if m not in (c.PLAIN,duan.SEARCH) and reference_error:
            extra = " | ".join(filter(None,(extra,reference_error)))
        if m not in (c.PLAIN,c.SEARCH) and not valid_C:
            extra = " | ".join(filter(None,(extra,"Invalid target counts")))
        if m==cb.MEAN and counts.get("mean_guard_error"):
            extra = " | ".join(filter(None,(extra,counts["mean_guard_error"])))
        if extra:
            meta["warning"] = " | ".join(filter(None,(meta["warning"],extra)))
        if not np.isfinite(b.h.apply_gains(raw,net["tid"],jnp.asarray(gain))).all():
            gain = np.zeros(6)
            meta.update(status="fallback",selected=-1,warning=meta["warning"]+" | nonfinite final wiring")
        records[f"gain_{i}"],records[f"meta_{i}"] = gain,json.dumps(meta)
        selected[m] = gain,meta
    save(pd.DataFrame([dict(identity,**counts,fit_seconds=perf_counter()-start,
                            warning=warning,reference_error=reference_error)]),dest/"candidate_cost.csv")
    fit.save_npz(path,**identity,scores_sha256=hashlib.sha256(scores.read_bytes()).hexdigest(),**records)
    return selected


def failure(dest,identity,reason):
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/"status.csv").exists():
        save(pd.DataFrame([dict(identity,status="failed",warning=reason,intact_pct=np.nan)]),dest/"status.csv")


def evaluate(dest,setting,seed,net,mapped,raw,check,controls,method,gain,meta):
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"status.csv").exists():
        return
    identity = dict(model=setting.name,seed=seed,target=net["name"],method=method)
    start = perf_counter()
    record = dict(identity,**meta)
    try:
        fit.save_npz(dest/"fit.npz",run_label=cb.LABEL,**identity,log_gain=gain,
                     W=b.h.apply_gains(raw,net["tid"],jnp.asarray(gain)),**mapped)
        rows,details = post.evaluation(gain,mapped,setting,net,raw,check,controls,method)
        save(rows,dest/"results.csv")
        details.pop("status")
        record.update(details)
        if not np.isfinite(record["intact_pct"]):
            record["warning"] = " | ".join(filter(None,(meta["warning"],"no eligible evaluation cues")))
    except cf.ERRORS as exc:
        record.update(status="failed",intact_pct=np.nan,warning=meta["warning"]+" | "+cf.error_text(exc))
    record.update(evaluation_seconds=perf_counter()-start,evaluation_forward_evals=1,
                  evaluation_backward_evals=0,**dict(zip(cb.GAINS,gain)))
    save(pd.DataFrame([record]),dest/"status.csv")


def run_seed(out,setting,hb,targets,checks,seed,update,oracle=False):
    folder = out/setting.name/str(seed)
    methods = (c.ORACLE,) if oracle else cb.METHODS
    pending = [t for t in d.TARGETS if any(not (folder/t/m/"status.csv").exists() for m in methods)]
    if not pending:
        return
    if oracle and not (folder/"source.npz").exists():
        print("Deferred oracle; saved source absent",setting.name,seed,flush=True)
        return
    folder.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    training_calls = 0
    source_prepared = False
    def counted(*args):
        nonlocal training_calls
        if oracle:
            raise RuntimeError("Oracle part must not train")
        training_calls += 1
        return update(*args)
    try:
        if (folder/"source.npz").exists():
            with np.load(folder/"source.npz",allow_pickle=False) as data:
                if (str(data["run_label"]),str(data["model"]),int(data["seed"]))!=(cb.LABEL,setting.name,seed):
                    raise ValueError("Source checkpoint identity mismatch")
        params,W,_,controls = worker.source(folder,setting,hb,seed,counted)
        source_prepared = True
    except cf.ERRORS as exc:
        for t in pending:
            for m in methods:
                failure(folder/t/m,dict(model=setting.name,seed=seed,target=t,method=m),cf.error_text(exc))
        return
    finally:
        with (folder/"source_cost.jsonl").open("a") as log:
            log.write(json.dumps(dict(model=setting.name,seed=seed,training_forward_evals=training_calls,
                                      training_backward_evals=training_calls,source_preparation_forward_evals=2 if source_prepared else None,
                                      source_seconds=perf_counter()-start))+"\n")
    reference,reference_error = None,""
    if not oracle:
        start = perf_counter()
        try:
            reference = b.references(params,hb,W)["moments"]
            b.require_points(reference)
        except cf.ERRORS as exc:
            reference_error = cf.error_text(exc)
        with (folder/"source_cost.jsonl").open("a") as log:
            log.write(json.dumps(dict(model=setting.name,seed=seed,reference_forward_evals=2 if not reference_error else None,
                                      reference_seconds=perf_counter()-start,reference_error=reference_error))+"\n")
    for t in pending:
        dest = folder/t
        dest.mkdir(exist_ok=True)
        check = checks[t]
        try:
            if check["status"]!="aligned":
                raise ValueError(check.get("reason","unaligned"))
            net = fit.configured(targets[t],setting)
            mapped = swap.transfer(params,hb,net,check["target_to_source"])
            raw = pilot.weights(mapped,net)
        except cf.ERRORS as exc:
            for m in methods:
                failure(dest/m,dict(model=setting.name,seed=seed,target=t,method=m),cf.error_text(exc))
            continue
        post.fingerprint(dest,[folder/"source.npz"],raw,dict(check,counts_sha256=hashlib.sha256(
            np.asarray(net["counts"]).tobytes()).hexdigest()))
        if oracle:
            path = dest/c.ORACLE/"selection.npz"
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                with np.load(path,allow_pickle=False) as data:
                    gain,meta = data["gain"],json.loads(str(data["meta"]))
            else:
                counts = dict(forward_evals=0,backward_evals=0)
                start = perf_counter()
                try:
                    gain,meta = b.search(b.ORACLE,b.candidates(b.ORACLE,setting.name,seed,t),mapped,
                                        b.h.inputs(net,raw),jnp.asarray(b.h.cues(check)),None,setting.model,counts=counts)
                    meta.update(status="ok")
                except cf.ERRORS as exc:
                    gain,meta = np.zeros(6),dict(status="fallback",selected=-1,warning=cf.error_text(exc))
                meta.update(counts,fit_seconds=perf_counter()-start)
                fit.save_npz(path,run_label=cb.LABEL,gain=gain,meta=json.dumps(meta))
            selected = {c.ORACLE:(gain,meta)}
        else:
            selected = plan(dest,setting,seed,net,mapped,raw,check,reference,reference_error)
        for method,(gain,meta) in selected.items():
            evaluate(dest/method,setting,seed,net,mapped,raw,check,controls,method,gain,meta)


def collect(out):
    rows,costs,pending = [],[],[]
    for model,seed,target,method in sorted(cb.expected((*cb.METHODS,c.ORACLE))):
        dest = out/model/str(seed)/target
        path = dest/method/"status.csv"
        if path.exists():
            row = pd.read_csv(path)
            if len(row)!=1 or tuple(row[KEY].iloc[0])!=(model,seed,target,method) or row.run_label.iat[0]!=cb.LABEL:
                raise ValueError(f"Invalid row: {path}")
            rows.append(row)
        elif method!=c.ORACLE:
            pending.append(dict(zip(KEY,(model,seed,target,method))))
        if method==c.PLAIN and (dest/"candidate_cost.csv").exists():
            costs.append(pd.read_csv(dest/"candidate_cost.csv"))
    save(pd.DataFrame(pending,columns=KEY),out/"pending.csv")
    if costs:
        save(pd.concat(costs,ignore_index=True),out/"candidate_cost.csv")
    source_costs = [json.loads(line) for path in out.glob("[AC]/*/source_cost.jsonl") for line in path.read_text().splitlines()]
    if source_costs:
        save(pd.DataFrame(source_costs),out/"source_cost.csv")
    if not rows:
        return
    table = pd.concat(rows,ignore_index=True)
    save(table,out/"per_seed.csv")
    failed = table.status.ne("ok") | table.warning.fillna("").ne("")
    if "eval_diverged" in table:
        failed |= table.eval_diverged.fillna(0).gt(0)
    save(table.loc[failed],out/"failures.csv")
    main = table.loc[table.method.isin(cb.METHODS)]
    if not main.empty:
        save(cb.statistics(main),out/"stats.csv")
    if table.method.eq(c.ORACLE).any():
        rates = table.pivot(index=c.KEY,columns="method",values="intact_pct").reindex(columns=[*cb.METHODS,c.ORACLE])
        ceiling = rates.max(axis=1).where(rates[c.ORACLE].notna())
        report = table.join(pd.DataFrame(dict(ceiling_pct=ceiling,plain_pct=rates[c.PLAIN])),on=c.KEY)
        report["gap_closed"] = (report.intact_pct-report.plain_pct)/(report.ceiling_pct-report.plain_pct).where(
            report.ceiling_pct-report.plain_pct>=5)
        save(report,out/"gap_closed.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--part",choices=cb.PARTS,required=True)
    parser.add_argument("--phase",choices=("freeze","run","collect"),required=True)
    parser.add_argument("--worker",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    if not 0<=args.worker<args.workers:
        parser.error("Invalid worker")
    freeze(args.out,args.part)
    if args.phase=="collect":
        return collect(args.out)
    if args.phase=="freeze":
        return
    if jax.default_backend()!="cpu":
        raise RuntimeError("Expected CPU backend")
    worker.LABEL.set(cb.LABEL)
    work = args.out/args.part/f"worker{args.worker}"
    work.mkdir(parents=True,exist_ok=True)
    hb, = runner.load_networks(runner.ARCHIVE,work,("hemibrain",))
    targets,checks = runner.prepare_targets(SimpleNamespace(archive=runner.ARCHIVE,out=work,model="A"),hb,d.TARGETS)
    setting = d.setting(cb.PARTS[args.part])
    hb = fit.configured(hb,setting)
    update = fit.make_update(hb)
    for seed in cb.SEEDS[args.worker::args.workers]:
        run_seed(args.out,setting,hb,targets,checks,seed,update,args.part.startswith("ORC"))


if __name__=="__main__":
    main()
