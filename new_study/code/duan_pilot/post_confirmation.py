"""B4 candidate diagnostics and X6 structural-prior search on saved CF sources."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shlex
import sys
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from . import (confirm_design as d, grid, grid_fit as fit, htta_report, pilot, runner,
               scoring, search_confirm_design as c, search_confirm_fit as adapt,
               search_confirm_runner as cf, swap, tta_baselines as b)
from .theory_check import LABEL

PARTS = {"CAND_A": "A", "CAND_C": "C", "XS_A": "A", "XS_C": "C"}
X6 = "Structural-prior-search"
METHOD_INDEX = 12  # Beyond the original RandomSearch/Oracle and amendment method indices.
GAINS = [f"gain_{k}" for k in range(6)]
BUDGET = c.BUDGETS[-1]
ERRORS = cf.ERRORS


def structural_candidates(gain, model, seed, target):
    rng = np.random.Generator(np.random.PCG64(
        [c.RANDOM_STATE, seed, d.MODELS.index(model), d.TARGETS.index(target), METHOD_INDEX]))
    return np.vstack([gain, np.clip(rng.uniform(gain-.75, gain+.75, (BUDGET-1, 6)), -1.5, 1.5)])


def score_candidates(starts, score):
    """Only adaptation loss and guards enter selection; stable ordering breaks ties."""
    if np.shape(starts) != (BUDGET, 6):
        raise ValueError("Expected 200 six-gain candidates")
    rows, selection = [], c.Selection()
    for i, gain in enumerate(starts):
        loss, flags = score(gain)
        loss = float(loss)
        finite, burst, collapsed = map(bool, flags)
        selection.consider(i, gain, loss, finite, burst, collapsed)
        rows.append(dict(candidate=i, loss=loss, finite=finite, burst=burst, collapsed=collapsed,
                         eligible=finite and np.isfinite(loss) and not burst and not collapsed,
                         **dict(zip(GAINS, gain))))
    return pd.DataFrame(rows), selection.result()


def verify_winner(recomputed, saved):
    gain, meta = recomputed
    expected, old = saved
    # Draw identity and selected index must be exact; tolerate only loss roundoff.
    if (meta["status"] != old["status"] or meta["selected"] != old["selected"]
            or not np.array_equal(gain, expected)):
        raise ValueError(f"HTTA-search winner mismatch: recomputed {meta['selected']} "
                         f"({meta['status']}), saved {old['selected']} ({old['status']})")
    if meta["status"] == "ok" and not np.isclose(meta["loss"], old["loss"], rtol=1e-6, atol=1e-8):
        raise ValueError(f"HTTA-search winner loss mismatch: {meta['loss']} vs {old['loss']}")
    return meta["loss"]-old["loss"] if meta["status"] == "ok" else np.nan


def candidate_groups(scores):
    ranked = scores.loc[scores.eligible].sort_values(["loss", "candidate"])
    n = len(ranked)
    if not n:
        return [], []
    top = ranked.candidate.iloc[:10].tolist()
    # Mid-rank of each of ten equally spaced loss-rank strata; if n<10 use each once.
    deciles = ranked.candidate.iloc[np.floor((np.arange(min(10,n))+.5)*n/min(10,n)).astype(int)].tolist()
    return top, deciles


def candidate_summary(rows, top, deciles):
    result = {}
    top_rows = rows.loc[rows.candidate.isin(top)]
    best = rows.intact_pct.max()
    for name, ids in (("top", top), ("decile", deciles)):
        selected = rows.loc[rows.candidate.isin(ids)].dropna(subset=["loss", "intact_pct"])
        defined = len(selected) >= 2 and selected.loss.nunique() > 1 and selected.intact_pct.nunique() > 1
        result.update({f"{name}_n": len(ids), f"{name}_scored": len(selected),
                       f"{name}_spearman": spearmanr(selected.loss, selected.intact_pct).statistic
                       if defined else np.nan})
    valid = top_rows.intact_pct.dropna()
    result["top_within_5pp"] = float((valid >= valid.max()-5).sum()/len(valid)) if len(valid) else np.nan
    result["top_within_5pp_of_all"] = float((valid >= best-5).sum()/len(valid)) if len(valid) else np.nan
    result["top_within_5pp_denominator"] = len(valid)
    distances = pdist(top_rows[GAINS].to_numpy(float)) if len(top_rows) >= 2 else np.empty(0)
    result["top_gain_distance_mean"] = distances.mean() if len(distances) else np.nan
    return result


def paired_statistics(table, complete_search, complete_structural):
    """Reuse the confirmation whole-seed bootstrap without exposing hypothesis labels."""
    if table.empty:
        return pd.DataFrame()
    aliases = {X6: c.SEARCH, c.SEARCH: c.PLAIN, c.STRUCTURAL: c.STRUCTURAL}
    frame = table.assign(method=table.method.map(aliases))
    stats = c.statistics(frame, complete=complete_search, complete_extra=complete_structural)
    stats = stats.loc[stats.comparator.isin([c.PLAIN, c.STRUCTURAL])].copy()
    stats["comparator"] = stats.comparator.replace({c.PLAIN: c.SEARCH})
    return stats.drop(columns=["hypothesis", "success"]).assign(method=X6, run_label=LABEL)


def save(frame, path):
    fit.save_csv(frame.assign(run_label=LABEL), path)


def freeze(out, part, confirmation):
    cf.protocol_marker(confirmation)
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(label=LABEL, part=part, setting=asdict(d.setting(PARTS[part])),
                confirmation=str(confirmation.resolve()), seeds=c.SEEDS, targets=d.TARGETS,
                adaptation=b.h.ADAPT.tolist(), evaluation=fit.CUES.tolist(),
                settle=grid.SETTLE, hold=b.h.LONG_STEPS, budget=BUDGET,
                original_method_index=b.METHODS.index(b.RANDOM)+1, model_indices=d.MODELS,
                structural_method_index=METHOD_INDEX, random_state=c.RANDOM_STATE,
                draws=c.DRAWS, structural_halfwidth=.75, bounds=[-1.5,1.5],
                candidate_groups="top 10 and midpoint of 10 evenly spaced loss-rank strata",
                winner_loss_rtol=1e-6, winner_loss_atol=1e-8,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                confirmation_marker=(confirmation/"amendment.json").read_text())
    path = out/f"{part}_design.json"
    text = json.dumps(spec, indent=2)
    if path.exists() and path.read_text() != text:
        raise ValueError("Incompatible exploratory design")
    if not path.exists():
        path.write_text(text)


def load_source(folder, model, seed):
    with np.load(folder/"source.npz", allow_pickle=False) as source, \
         np.load(folder/"own.npz", allow_pickle=False) as own:
        for data in (source, own):
            if (str(data["run_label"]), str(data["model"]), int(data["seed"])) != (c.LABEL, model, seed):
                raise ValueError("Source checkpoint identity mismatch")
        params = {k: jnp.asarray(source[k]) for k in ("b", "ltau", "lw0", "Z")}
        if any(not np.array_equal(params[k], own[k]) for k in params):
            raise ValueError("Source parameter mismatch")
        if not np.array_equal(own["cue_rad"], fit.CUES):
            raise ValueError("Source cue mismatch")
    return params


def fingerprint(dest, files, raw, check):
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    digest.update(np.asarray(raw).tobytes())
    digest.update(json.dumps(check, sort_keys=True).encode())
    value = digest.hexdigest()
    marker = dest/"inputs.sha256"
    if marker.exists() and marker.read_text() != value:
        raise ValueError(f"Input checkpoints or alignment changed: {dest}")
    if not marker.exists():
        marker.write_text(value)


def evaluation(gain, params, setting, net, raw, check, controls, condition):
    W = b.h.apply_gains(raw, net["tid"], jnp.asarray(gain))
    items, _ = fit.measure(setting, net, params, W, check)
    if len(items) != len(fit.CUES):
        raise ValueError("Incomplete evaluation")
    rows = pd.DataFrame([dict(condition=condition, start=i, cue_rad=fit.CUES[i],
                              eval_diverged=int(item["diverged"]), **scoring.score(item, controls[i]))
                         for i,item in enumerate(items)])
    bad = int(rows.eval_diverged.sum())
    status = pd.DataFrame([dict(condition=condition, status="ok", eval_diverged=bad)])
    return rows, htta_report.summarize(rows, status, include_gap=False).iloc[0].to_dict()


def evaluate_once(dest, gain, params, setting, net, raw, check, controls, condition):
    dest.mkdir(parents=True, exist_ok=True)
    done = dest/"status.csv"
    if done.exists():
        return pd.read_csv(done).iloc[0].to_dict()
    start = perf_counter()
    try:
        rows, status = evaluation(gain, params, setting, net, raw, check, controls, condition)
        save(rows, dest/"results.csv")
    except ERRORS as exc:
        status = dict(status="failed", reason=cf.error_text(exc), intact_pct=np.nan,
                      eligible=np.nan, eval_diverged=np.nan)
    status.update(evaluation_seconds=perf_counter()-start, evaluation_forward_evals=1,
                  backward_evals=0, **dict(zip(GAINS,gain)))
    save(pd.DataFrame([status]), done)
    return status


def fit_candidates(dest, starts, make_score, saved=None):
    """Commit loss ranking and verified winner before any held-out evaluation."""
    path = dest/"selection.npz"
    scores_path = dest/"search_scores.csv"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            gain, meta = data["gain"], json.loads(str(data["meta"]))
        if saved is not None:
            verify_winner((gain, meta), saved)
        scores = pd.read_csv(scores_path, float_precision="round_trip")
        if len(scores) != BUDGET:
            raise ValueError("Incomplete candidate checkpoint")
        if not np.array_equal(scores.candidate.to_numpy(), np.arange(BUDGET)):
            raise ValueError("Invalid candidate checkpoint indices")
        if not np.array_equal(scores[GAINS].to_numpy(), starts, equal_nan=True):
            raise ValueError("Candidate checkpoint draws mismatch")
        return scores, gain, meta
    start = perf_counter()
    counts = dict(forward_evals=0, backward_evals=0, preparation_forward_evals=0)
    def score(g):
        counts["forward_evals"] += 1
        return objective(g)
    try:
        objective = make_score(counts)
        scores, (gain, meta) = score_candidates(starts, score)
    except ERRORS as exc:
        if saved is not None:
            save(pd.DataFrame([dict(counts, fit_seconds=perf_counter()-start, status="failed",
                                    reason=cf.error_text(exc))]), dest/"verification_failure.csv")
            raise ValueError("Cannot reproduce saved HTTA-search candidate ranking") from exc
        # Same unadapted fallback if the HTTA objective cannot be constructed.
        scores = pd.DataFrame(dict(candidate=np.arange(BUDGET), loss=np.nan, eligible=False,
                                   finite=False, burst=False, collapsed=False, **dict(zip(GAINS, starts.T))))
        gain, meta = np.zeros(6), dict(status="fallback", selected=-1, loss=None,
                                      warning=cf.error_text(exc))
    meta.update(counts, fit_seconds=perf_counter()-start)
    save(scores, scores_path)
    if saved is not None:
        try:
            meta["winner_loss_delta"] = verify_winner((gain, meta), saved)
        except ValueError as exc:
            save(pd.DataFrame([dict(meta, status="failed", reason=str(exc))]), dest/"verification_failure.csv")
            raise
    fit.save_npz(path, run_label=LABEL, gain=gain, meta=json.dumps(meta))
    return scores, gain, meta


def run_case(dest, confirmation, setting, seed, net, raw, check, params, source_W, source_tid,
             controls, reference, reference_error, candidate_analysis):
    target = net["name"]
    identity = dict(model=setting.name, seed=seed, target=target)
    files = [confirmation/"source.npz", confirmation/"own.npz"]
    prior_error = ""
    if candidate_analysis:
        path = confirmation/target/c.SEARCH/"selection.npz"
        if not path.exists():
            status = confirmation/target/c.SEARCH/"status.csv"
            if status.exists() and pd.read_csv(status).status.iat[0] == "failed":
                save(pd.DataFrame([dict(identity, status="failed", reason="Confirmation search failed without selection")]),
                     dest/"status.csv")
            else:
                print("Deferred missing search selection", identity, flush=True)
            return
        saved = cf.load_selection(path, c.SEARCH, setting.name, seed, target)[200]
        files.append(path)
        fitted = path.with_name("fit.npz")
        if fitted.exists():
            with np.load(fitted, allow_pickle=False) as data:
                if (str(data["run_label"]), int(data["amendment"]), str(data["model"]),
                    int(data["seed"]), str(data["target"]), str(data["method"]), int(data["budget"])) != (
                    c.LABEL,c.AMENDMENT,setting.name,seed,target,c.SEARCH,BUDGET):
                    raise ValueError("Saved HTTA-search fit identity mismatch")
                if not np.array_equal(data["log_gain"],saved[0]):
                    raise ValueError("Saved HTTA-search fit differs from selection")
            files.append(fitted)
        starts = b.candidates(b.RANDOM, setting.name, seed, target)
    else:
        saved = None
        try:
            gain, _, _, _ = c.structural_map(source_W, source_tid, raw, net["tid"])
            starts = structural_candidates(gain, setting.name, seed, target)
        except ERRORS as exc:
            prior_error = cf.error_text(exc)
            starts = np.full((BUDGET, 6), np.nan)
    fingerprint(dest, files, raw, check)

    def make_score(counts):
        if prior_error or reference_error:
            raise ValueError(prior_error or reference_error)
        b.require_points(reference["moments"])
        arrays = b.h.inputs(net, raw)
        cues = jnp.asarray(b.h.cues(check))
        counts["preparation_forward_evals"] += 1
        m0 = float(b.unadapted_norm(params, arrays, cues, setting.model))
        if not np.isfinite(m0):
            raise FloatingPointError("Nonfinite unadapted EPG norm")
        return lambda gain: adapt.search_loss(jnp.asarray(gain), params, arrays, cues,
                                               reference["moments"], setting.model, m0)

    scores, gain, meta = fit_candidates(dest, starts, make_score, saved)
    if candidate_analysis:
        top, deciles = candidate_groups(scores)
        records, distances = [], []
        for i in sorted(set(top+deciles)):
            candidate = scores.loc[scores.candidate == i].iloc[0]
            g = starts[i]
            details = evaluate_once(dest/f"candidate_{i}", g, params, setting, net, raw, check,
                                    controls, f"candidate_{i}")
            records.append(dict(identity, **details, candidate=i, loss=candidate.loss,
                                top=i in top, decile=i in deciles))
        frame = pd.DataFrame(records, columns=None if records else [*identity,"candidate","loss","intact_pct",*GAINS])
        save(frame, dest/"candidates.csv")
        for j,i in enumerate(top):
            for k in top[j+1:]:
                distances.append(dict(identity, candidate_i=i, candidate_j=k,
                                      gain_distance=np.linalg.norm(starts[i]-starts[k])))
        save(pd.DataFrame(distances, columns=[*identity,"candidate_i","candidate_j","gain_distance"]), dest/"distances.csv")
        summary = candidate_summary(frame, top, deciles)
        summary.update(meta, evaluation_forward_evals=sum(r["evaluation_forward_evals"] for r in records),
                       evaluation_seconds=sum(r["evaluation_seconds"] for r in records),
                       evaluation_failures=sum(r["status"] != "ok" for r in records))
    else:
        details = evaluate_once(dest/"winner", gain, params, setting, net, raw, check, controls, X6)
        summary = dict(meta, **{k:v for k,v in details.items() if k != "status"})
        summary.update(method=X6, status=meta["status"] if details["status"] == "ok" else "failed")
        fit.save_npz(dest/"fit.npz", run_label=LABEL, model=setting.name, seed=seed, target=target,
                     method=X6, log_gain=gain, W=b.h.apply_gains(raw, net["tid"],jnp.asarray(gain)), **params)
    save(pd.DataFrame([dict(identity, **summary)]), dest/"status.csv")


def run_seed(out, confirmation, setting, hb, targets, checks, seed, candidate_analysis):
    folder = confirmation/setting.name/str(seed)
    dest = out/setting.name/str(seed)
    remaining = [t for t in d.TARGETS if not (dest/t/"status.csv").exists()]
    if not remaining:
        return
    if not all((folder/p).exists() for p in ("source.npz","own.npz")):
        print("Deferred missing source", setting.name, seed, flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    forward = 0
    params = load_source(folder, setting.name, seed)
    own_W = pilot.weights(params, hb)
    # Own profiles must be reconstructed for the unchanged v3 pairing; never used in selection.
    forward += 1
    try:
        controls, _ = fit.measure(setting, hb, params, own_W, full=True)
    except ERRORS as exc:
        for target in remaining:
            case = dest/target
            case.mkdir(exist_ok=True)
            save(pd.DataFrame([dict(model=setting.name, seed=seed, target=target,
                                    status="failed", reason=cf.error_text(exc))]), case/"status.csv")
        with (dest/"source_cost.jsonl").open("a") as log:
            log.write(json.dumps(dict(run_label=LABEL, model=setting.name, seed=seed,
                                      forward_evals=forward, backward_evals=0,
                                      seconds=perf_counter()-start, reference_error=cf.error_text(exc)))+"\n")
        return
    reference, reference_error = {}, ""
    try:
        reference = b.references(params, hb, own_W)
        forward += 2  # b.references runs a hold trace and the compiled source setpoints.
    except ERRORS as exc:
        reference_error = cf.error_text(exc)
        forward = None  # The failed composite call may have stopped before its second trace.
    with (dest/"source_cost.jsonl").open("a") as log:
        log.write(json.dumps(dict(run_label=LABEL, model=setting.name, seed=seed,
                                  forward_evals=forward, backward_evals=0,
                                  seconds=perf_counter()-start, reference_error=reference_error))+"\n")
    for target in remaining:
        case = dest/target
        case.mkdir(exist_ok=True)
        check = checks[target]
        identity = dict(model=setting.name, seed=seed, target=target)
        if check["status"] != "aligned":
            save(pd.DataFrame([dict(identity, status="failed", reason=check.get("reason","unaligned"))]),
                 case/"status.csv")
            continue
        net = fit.configured(targets[target], setting)
        mapped = swap.transfer(params, hb, net, check["target_to_source"])
        raw = pilot.weights(mapped, net)
        # A B4 winner mismatch is intentionally not swallowed; stop the worker visibly.
        try:
            run_case(case, folder, setting, seed, net, raw, check, mapped, own_W, hb["tid"],
                     controls, reference, reference_error, candidate_analysis)
        except ERRORS as exc:
            save(pd.DataFrame([dict(identity, status="failed", reason=cf.error_text(exc))]),
                 case/"error.csv")
            raise


def collect(out, confirmation, candidate_analysis):
    names = ("status", "candidates", "distances", "search_scores") if candidate_analysis else ("status","search_scores")
    frames = {}
    for name in names:
        paths = sorted(p for p in out.glob(f"[AC]/*/*/{name}.csv") if (p.parent/"status.csv").exists())
        if paths:
            tables = []
            for p in paths:
                frame = pd.read_csv(p)
                if name == "search_scores":
                    frame = frame.assign(model=p.parent.parent.parent.name, seed=int(p.parent.parent.name),
                                         target=p.parent.name)
                tables.append(frame)
            frames[name] = pd.concat(tables, ignore_index=True)
            save(frames[name], out/("summary.csv" if name == "status" else f"{name}.csv"))
    pending = [dict(model=m, seed=s, target=t) for m in "AC" for s in c.SEEDS for t in d.TARGETS
               if not (out/m/str(s)/t/"status.csv").exists()]
    save(pd.DataFrame(pending, columns=c.KEY), out/"pending.csv")
    costs = [json.loads(line) for p in out.glob("[AC]/*/source_cost.jsonl") for line in p.read_text().splitlines()]
    if costs:
        save(pd.DataFrame(costs), out/"source_cost.csv")
    status = frames.get("status", pd.DataFrame())
    errors = [pd.read_csv(p) for p in out.glob("[AC]/*/*/error.csv")]
    for path in out.glob("[AC]/*/*/verification_failure.csv"):
        errors.append(pd.read_csv(path).assign(model=path.parent.parent.parent.name,
                                              seed=int(path.parent.parent.name), target=path.parent.name))
    if not status.empty:
        failed = status.status.ne("ok")
        if "evaluation_failures" in status:
            failed |= status.evaluation_failures.fillna(0).gt(0)
        if "eval_diverged" in status:
            failed |= status.eval_diverged.fillna(0).gt(0)
        errors.append(status.loc[failed])
    if errors:
        save(pd.concat(errors,ignore_index=True), out/"failures.csv")
    if not candidate_analysis:
        rows = []
        if not status.empty:
            rows.append(status.reindex(columns=[*c.KEY,"status","intact_pct"]).assign(method=X6))
        complete = {}
        for method in (c.SEARCH, c.STRUCTURAL):
            method_rows = []
            for m in "AC":
                for s in c.SEEDS:
                    for t in d.TARGETS:
                        path = confirmation/m/str(s)/t/method/"status.csv"
                        if path.exists():
                            row = cf.validated(pd.read_csv(path), method)
                            if len(row) != 1 or tuple(row[[*c.KEY,"method","budget"]].iloc[0]) != (m,s,t,method,200):
                                raise ValueError(f"Invalid confirmation comparator {path}")
                            method_rows.append(row.reindex(columns=[*c.KEY,"method","status","intact_pct"]))
            complete[method] = not pending and len(method_rows) == 2*len(c.SEEDS)*len(d.TARGETS)
            rows.extend(method_rows)
        if rows:
            table = pd.concat(rows, ignore_index=True)
            table.loc[~table.status.isin(["ok","fallback"]),"intact_pct"] = np.nan
            save(table, out/"paired_cases.csv")
            stats = paired_statistics(table, complete[c.SEARCH], complete[c.STRUCTURAL])
            save(stats, out/"stats.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--phase", choices=("freeze","run","collect"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.confirmation.resolve()):
        parser.error("Use a separate exploratory output root")
    if not 0 <= args.worker < args.workers:
        parser.error("Invalid worker")
    candidate_analysis = args.part.startswith("CAND")
    out = args.out/("candidates" if candidate_analysis else "structural_search")
    freeze(out, args.part, args.confirmation)
    with (out/f"{args.part}_{args.phase}_{args.worker}_commands.txt").open("a") as log:
        log.write("cd "+shlex.quote(str(Path.cwd()))+" && "+shlex.join(sys.orig_argv)+"\n")
    if args.phase == "collect":
        collect(out, args.confirmation, candidate_analysis)
    elif args.phase == "run":
        if jax.default_backend() != "cpu":
            raise RuntimeError("Expected CPU backend")
        work = out/args.part/f"worker{args.worker}"
        work.mkdir(parents=True, exist_ok=True)
        hb, = runner.load_networks(runner.ARCHIVE, work, ("hemibrain",))
        model = PARTS[args.part]
        targets, checks = runner.prepare_targets(SimpleNamespace(archive=runner.ARCHIVE,out=work,model="A"),
                                                 hb, d.TARGETS)
        setting = d.setting(model)
        hb = fit.configured(hb, setting)
        for seed in c.SEEDS[args.worker::args.workers]:
            run_seed(out,args.confirmation,setting,hb,targets,checks,seed,candidate_analysis)


if __name__ == "__main__":
    main()
