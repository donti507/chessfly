"""Exploratory S1 v2; protocol frozen in S1_V2.md."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
from time import perf_counter

from . import screens_common as s

import jax
import numpy as np
import pandas as pd

from . import confirm_design as design, grid, grid_fit, search_confirm_design as search
from . import tta_baselines as baselines

TRAIN_SEEDS = tuple(range(10))
SCREEN_SEEDS = tuple(range(60, 70))
SHIFTS = 60
BUDGET = 25
FEATURES = (*s.FEATURES, "distance", "input_ratio")
METHODS = (s.HTTA, s.DUAN, s.RANDOM, s.S1, s.PLAIN, s.ORACLE)
SMOKE_SHIFTS = (0, 1, 4, 5, 30, 31)
PART = "S1V2_A"


def check_seed(seed, synthetic, smoke=False):
    allowed = (60,) if smoke else TRAIN_SEEDS if synthetic else SCREEN_SEEDS
    if seed not in allowed:
        raise ValueError(f"Invalid S1 v2 seed {seed}")


def candidates(seed, target, budget=BUDGET, *, synthetic=False, smoke=False):
    check_seed(seed, synthetic, smoke)
    if target not in s.TARGETS or not 1 <= budget <= BUDGET:
        raise ValueError("Invalid target or budget")
    return baselines.candidates(baselines.RANDOM, "A", seed, target)[:budget]


def random_scores(seed, target, budget):
    check_seed(seed, False)
    rng = np.random.Generator(np.random.PCG64(
        [search.RANDOM_STATE, seed, design.MODELS.index("A"), s.TARGETS.index(target), 991]))
    return rng.permutation(budget).astype(float)


def shifted_counts(C, tid, seed, shift, magnitude, *, smoke=False):
    check_seed(seed, True, smoke)
    if not 0 <= shift < SHIFTS:
        raise ValueError("Invalid shift")
    rng = np.random.Generator(np.random.PCG64(70_000 + 1000*seed + shift))
    if shift < 30:
        families = (s.FAMILIES[shift % 6],)
    else:
        families = tuple(rng.choice(s.FAMILIES, size=int(rng.integers(2, 4)), replace=False))
    result = C.copy()
    for family in families:
        result = s.synthetic_shift(result, tid, family, rng, magnitude[family])
    return result, families


def wiring_features(source, target):
    """Case-level anatomical wiring, before applying candidate log-gains."""
    return grid.distance(source, target)


def centre_labels(table, budget=BUDGET):
    """Mean over all candidates, including guard-rejected but scored candidates."""
    result = table.copy()
    result["centred_intact_pct"] = np.nan
    for _, group in result.groupby(["seed", "shift"], sort=False):
        if (len(group) != budget or set(group.candidate) != set(range(budget))
                or not np.isfinite(group.intact_pct).all()):
            continue
        result.loc[group.index, "centred_intact_pct"] = group.intact_pct - group.intact_pct.mean()
    return result


def train_predictor(table, *, held_out=False, leaky=False):
    columns = s.LEAKY if leaky else FEATURES
    eligible = s.guard_mask(table) & np.isfinite(table.centred_intact_pct)
    eligible &= np.isfinite(table[list(columns)]).all(axis=1)
    if held_out:
        eligible &= table.family.isin(s.FAMILIES[:4])
    train = table.loc[eligible]
    if train.empty:
        raise ValueError("No eligible synthetic training examples")
    model = s.new_predictor()
    # Keep estimator defaults, including random_state=None, while making
    # a restarted fit reproducible even when default early stopping is active.
    state = np.random.get_state()
    try:
        np.random.seed(search.RANDOM_STATE)
        model.fit(train[list(columns)].to_numpy(), train.centred_intact_pct.to_numpy())
    finally:
        np.random.set_state(state)
    return model, train.index.to_numpy()


def heldout_report(table):
    model, _ = train_predictor(table, held_out=True)
    test = table.loc[table.family.isin(s.FAMILIES[4:])].copy()
    test["prediction"] = s.predict(model, test, FEATURES)
    rows = []
    for (family, seed, shift), group in test.groupby(["family", "seed", "shift"]):
        valid = group.loc[s.guard_mask(group)]
        rows.append(dict(family=family, seed=seed, shift=shift,
                         spearman=s.rank_correlation(valid.prediction, valid.intact_pct)))
    detail = pd.DataFrame(rows, columns=["family", "seed", "shift", "spearman"])
    return detail, s.correlation_summary(detail, "family")


def synthetic_case(out, source, seed, shift, magnitude, budget=BUDGET, *, smoke=False):
    check_seed(seed, True, smoke)
    folder = out/"synthetic"/str(seed)/str(shift)
    done = folder/"scores.csv"
    if not s.begin_attempt(folder, done):
        return
    clock = perf_counter()
    setting, hb, params, own, reference, shape, _ = source
    C = np.asarray(hb["counts"], float).T
    changed, families = shifted_counts(C, hb["tid"], seed, shift, magnitude, smoke=smoke)
    net = dict(hb, counts=changed.T, C=changed/C[C > 0].mean())
    identity = dict(seed=seed, shift=shift, family=families[0] if len(families) == 1 else "composite",
                    family_order="+".join(families), magnitudes=json.dumps([magnitude[f] for f in families]),
                    shift_rng=70_000+1000*seed+shift, **wiring_features(hb, net))
    starts = candidates(seed, s.TARGETS[shift % len(s.TARGETS)], budget, synthetic=True, smoke=smoke)
    raw, arrays, cues, m0, _, _ = s._prepare_case(source, net, None)
    if not np.isfinite(m0):
        m0 = np.inf
    objectives = folder/"objectives.csv"
    if objectives.exists():
        table = pd.read_csv(objectives, float_precision="round_trip")
    else:
        table = s.candidate_table(starts, params, arrays, cues, changed, reference, shape,
                                  setting.model, m0).assign(**identity)
        s.save(table, objectives)
    controls, _ = grid_fit.measure(setting, hb, params, own)
    evaluated = s._evaluate_candidates(table, starts, setting, net, params, raw, None, controls)
    s.save(evaluated[["seed", "shift", "candidate", *s.LEAKY]], folder/"leaky_scores.csv")
    scored = centre_labels(evaluated.drop(columns=list(s.LEAKY)), budget)
    s.save(pd.DataFrame([dict(candidate_forward_evals=budget, evaluation_forward_evals=budget+1,
                              preparation_forward_evals=1, backward_evals=0,
                              seconds=perf_counter()-clock)]), folder/"case_cost.csv")
    s.save(scored, done)
    print("Synthetic", seed, shift, "+".join(families), "seconds", perf_counter()-clock, flush=True)


def synthetic_table(out, seeds=TRAIN_SEEDS, shifts=range(SHIFTS)):
    frames, missing = [], []
    for seed in seeds:
        for shift in shifts:
            path = out/"synthetic"/str(seed)/str(shift)/"scores.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
            else:
                missing.append((seed, shift))
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), missing


def fit_predictors(out, seeds=TRAIN_SEEDS, shifts=range(SHIFTS)):
    table, missing = synthetic_table(out, seeds, shifts)
    s.write_json(out/"synthetic_missing.json", missing)
    clock = perf_counter()
    allowed, idx = train_predictor(table)
    leak = pd.concat([pd.read_csv(out/"synthetic"/str(seed)/str(shift)/"leaky_scores.csv")
                      for seed in seeds for shift in shifts if (seed, shift) not in missing],
                     ignore_index=True)
    leak_table = table.merge(leak[["seed", "shift", "candidate", *s.LEAKY]],
                             on=["seed", "shift", "candidate"], validate="one_to_one")
    good = s.guard_mask(leak_table) & np.isfinite(leak_table[[*s.LEAKY, "centred_intact_pct"]]).all(axis=1)
    leaky, leak_idx = train_predictor(leak_table, leaky=True) if good.any() else (None, [])
    detail, summary = heldout_report(table)
    s.save(detail, out/"heldout_family_cases.csv")
    s.save(summary, out/"heldout_family_summary.csv")
    uncentred = table.loc[~np.isfinite(table.centred_intact_pct), ["seed", "shift"]].drop_duplicates()
    s.write_json(out/"predictor_training.json", dict(training_rows=len(idx), leaky_training_rows=len(leak_idx),
                 total_rows=len(table), missing=missing, uncentred=uncentred.to_dict("records"),
                 params=allowed.get_params(), seconds=perf_counter()-clock))
    print("Training rows", len(idx), "held-out family\n", summary.to_string(index=False), flush=True)
    return allowed, leaky


def real_case(out, source, seed, net, check, predictor, leaky, budget=BUDGET):
    check_seed(seed, False)
    setting, hb, params, own, reference, shape, undefined = source
    target = net["name"]
    net = grid_fit.configured(net, setting)
    folder = out/"real"/"A"/str(seed)/target
    done = folder/"methods.csv"
    if not s.begin_attempt(folder, done):
        return
    clock = perf_counter()
    raw, arrays, cues, m0, _, _ = s._prepare_case(source, net, check)
    if not np.isfinite(m0):
        m0 = np.inf
    starts = candidates(seed, target, budget)
    lock = folder/"selection_metadata.json"
    if lock.exists():
        table = pd.read_csv(folder/"candidate_scores.csv", float_precision="round_trip")
        if not np.array_equal(table[list(s.GAINS)].to_numpy(), starts):
            raise ValueError("Stored shared candidates differ")
        rows = pd.read_csv(folder/"selection.csv", float_precision="round_trip")
        selections = {}
        for _, row in rows.iterrows():
            meta = {k: v for k, v in row.items() if k not in (*s.GAINS, "method", "analysis", "run_label")}
            meta["selected"] = int(meta["selected"])
            selections[row.method] = (row[list(s.GAINS)].to_numpy(dtype=float), meta)
    else:
        table = s.candidate_table(starts, params, arrays, cues, np.asarray(net["counts"]).T,
                                  reference, shape, "A", m0).assign(**wiring_features(hb, net))
        table["random_score"] = random_scores(seed, target, budget)
        table["prediction"] = s.predict(predictor, table, FEATURES)
        selections = {m: s.select(table, starts, m) for m in METHODS[:4]}
        selections[s.PLAIN] = (np.zeros(6), dict(status="ok", selected=-1, warning=""))
        s.save(table, folder/"candidate_scores.csv")
        s.save(pd.DataFrame([dict(method=m, **dict(zip(s.GAINS, gain)), **meta)
                             for m, (gain, meta) in selections.items()]), folder/"selection.csv")
        s.write_json(lock, dict(source_shape_undefined=undefined, preparation_forward_evals=1,
                                fit_seconds=perf_counter()-clock))
    controls, _ = grid_fit.measure(setting, hb, params, own)
    evaluated = s._evaluate_candidates(table, starts, setting, net, params, raw, check, controls)
    guard = s.guard_mask(evaluated)
    oracle = evaluated.loc[guard & np.isfinite(evaluated.intact_pct)].sort_values(
        ["intact_pct", "candidate"], ascending=[False, True])
    zero = s.evaluate_gain(np.zeros(6), setting, net, params, raw, check, controls)
    if oracle.empty:
        selections[s.ORACLE] = (np.zeros(6), dict(status="fallback", selected=-1, warning="no scored eligible candidate"))
    else:
        idx = int(oracle.iloc[0].candidate)
        selections[s.ORACLE] = (starts[idx], dict(status="ok", selected=idx, warning="evaluation only"))
    rows, ranks = [], []
    for method, (gain, meta) in selections.items():
        idx = meta["selected"]
        outcome = zero if idx < 0 else evaluated.loc[evaluated.candidate.eq(idx)].iloc[0].to_dict()
        rows.append(dict(model="A", seed=seed, target=target, method=method, **dict(zip(s.GAINS, gain)),
                         **meta, intact_pct=outcome["intact_pct"], eligible_cues=outcome["eligible_cues"],
                         eval_diverged=outcome["eval_diverged"]))
        if method in s.SCORE:
            valid = evaluated.loc[guard]
            ranks.append(dict(model="A", seed=seed, target=target, method=method,
                              spearman=s.rank_correlation(valid[s.SCORE[method]], valid.intact_pct)))
    if leaky is not None:
        evaluated["LEAKY_UPPER_BOUND"] = s.predict(leaky, evaluated, s.LEAKY)
        valid = evaluated.loc[guard]
        ranks.append(dict(model="A", seed=seed, target=target, method="LEAKY UPPER BOUND",
                          spearman=s.rank_correlation(valid.LEAKY_UPPER_BOUND, valid.intact_pct)))
        s.save(evaluated[["candidate", *s.LEAKY, "LEAKY_UPPER_BOUND", "intact_pct"]],
               folder/"leaky_evaluation_only.csv")
    s.save(evaluated.drop(columns=[*s.LEAKY, "LEAKY_UPPER_BOUND"], errors="ignore"),
           folder/"candidate_evaluation.csv")
    s.save(pd.DataFrame(ranks), folder/"spearman.csv")
    s.save(pd.DataFrame([dict(candidate_forward_evals=budget, evaluation_forward_evals=budget+2,
                              preparation_forward_evals=1, backward_evals=0,
                              seconds=perf_counter()-clock)]), folder/"case_cost.csv")
    s.save(pd.DataFrame(rows), done)
    print("Real", seed, target, "seconds", perf_counter()-clock, flush=True)


def statistics(table, seeds=SCREEN_SEEDS, targets=s.TARGETS):
    return pd.DataFrame([s.paired_bootstrap(table, s.S1, comparator, ("A",), seeds, targets)
                         for comparator in (s.HTTA, s.DUAN)])


def qualifies(report):
    h, d = (report.loc[report.comparator.eq(c)].iloc[0] for c in (s.HTTA, s.DUAN))
    return bool(h.complete and d.complete and h.estimate >= 3 and h.lower_95 > 0 and d.estimate >= 0)


def pending(out, synthetic):
    result = []
    for seed in TRAIN_SEEDS if synthetic else SCREEN_SEEDS:
        source = out/"A"/str(seed)
        if not (source/"source.npz").exists():
            if not (source/"source_failed.json").exists() and not s._exhausted(source):
                result.append(f"source/A/{seed}")
            continue
        folders = ((out/"synthetic"/str(seed)/str(i), "scores.csv") for i in range(SHIFTS)) if synthetic else (
            (out/"real"/"A"/str(seed)/target, "methods.csv") for target in s.TARGETS)
        for folder, name in folders:
            if not (folder/name).exists() and not s._exhausted(folder):
                result.append(str(folder.relative_to(out)))
    return result


def collect(out):
    files = sorted((out/"real").glob("A/*/*/methods.csv"))
    if not files:
        print("No completed real cases", flush=True)
        return
    table = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    report = statistics(table)
    details = pd.concat([pd.read_csv(p.with_name("spearman.csv")) for p in files], ignore_index=True)
    s.save(table, out/"per_case.csv")
    s.save(report, out/"statistics.csv")
    s.save(details, out/"spearman_cases.csv")
    s.save(s.correlation_summary(details, "method"), out/"spearman_summary.csv")
    _, missing = synthetic_table(out)
    remaining = pending(out, True)+pending(out, False)
    complete = not missing and bool(report.complete.all())
    s.write_json(out/"winner.json", dict(qualifies=qualifies(report) if complete and not remaining else None,
                 decision="pending" if remaining else "final" if complete else "incomplete",
                 pending_cells=remaining, synthetic_missing=missing))
    print(report.to_string(index=False), flush=True)


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"s1_v2_design.json"
    spec = dict(label=s.LABEL, source_seeds=TRAIN_SEEDS, screen_seeds=SCREEN_SEEDS,
                targets=s.TARGETS, budget=BUDGET, shifts_per_seed=SHIFTS,
                random_state=search.RANDOM_STATE,
                code_sha256={n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                             for n in ("S1_V2.md", "s1_v2.py", "screens_common.py", "kaggle_grids.py")})
    canonical = json.dumps(spec, indent=2)
    if path.exists() and path.read_text() != canonical:
        raise ValueError("Incompatible frozen S1 v2 design")
    if not path.exists():
        s.write_json(path, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=(PART,), required=True)
    parser.add_argument("--phase", choices=("freeze", "fit", "train", "run", "collect"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU only")
    out = args.out
    freeze(out)
    if args.phase == "freeze":
        return
    if args.phase == "collect":
        collect(out)
        return
    predictor_file = out/"predictors.pkl"
    if args.phase == "train":
        if pending(out, True):
            raise RuntimeError("Synthetic infrastructure cells pending; resume identical inputs before training")
        if not predictor_file.exists():
            predictors = fit_predictors(out)
            tmp = predictor_file.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                pickle.dump(predictors, stream)
            tmp.replace(predictor_file)
        return
    hb, targets, checks, magnitude = s.prepare_wiring(out/"wiring"/str(args.worker))
    setting = design.setting("A")
    update = grid_fit.make_update(grid_fit.configured(hb, setting))
    synthetic = args.phase == "fit"
    seeds = TRAIN_SEEDS if synthetic else SCREEN_SEEDS
    if not synthetic:
        with predictor_file.open("rb") as stream:
            predictor, leaky = pickle.load(stream)
    for seed in seeds[args.worker::args.workers]:
        source = s.source_for(out, hb, "A", seed, update, seeds)
        if source is None:
            continue
        if synthetic:
            for shift in range(SHIFTS):
                synthetic_case(out, source, seed, shift, magnitude)
        else:
            for target in s.TARGETS:
                real_case(out, source, seed, targets[target], checks[target], predictor, leaky)


if __name__ == "__main__":
    main()
