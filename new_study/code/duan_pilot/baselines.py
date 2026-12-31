"""Exploratory CPU analysis of saved Duan outputs. Never fits or advances a state."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata, spearmanr

from . import pilot, swap
from .input_scale import aggregate, input_scale, relative_distance
from .runner import ARCHIVE, TARGETS, load_networks

KEYS = ["model", "target", "seed"]
# Positive class is intact. Orient only the two distance measures toward similarity.
DIRECTIONS = dict(weight_distance=-1, delta_radius=1, total_input_ratio=1,
                  signed_wiring_distance=-1)


def jacobian(W, state, bias, alpha, activation):
    """Derivative of the uncued discrete-time update, including leak."""
    u = W @ state + bias
    if activation == "sigmoid":
        y = expit(u)
        slope = y * (1 - y)
    elif activation == "relu":
        # JAX relu has zero derivative at zero. minimum splits ties at the cap.
        slope = ((u > 0) & (u < pilot.RELU_CAP)).astype(float)
        slope[u == pilot.RELU_CAP] = .5
    else:
        raise ValueError(activation)
    return np.diag(1 - alpha) + (alpha * slope)[:, None] * W


def radii(net, params, states):
    W = np.asarray(pilot.weights(params, net), dtype=float)
    tid = np.asarray(net["tid"])
    b = params["b"][tid]
    alpha = pilot.DT / np.exp(params["ltau"][tid])
    activation = pilot.MODELS[net["model"]][0]
    values = []
    for state in states:
        J = jacobian(W, state, b, alpha, activation)
        if not np.isfinite(J).all():
            raise ValueError("Non-finite Jacobian")
        values.append(np.max(np.abs(np.linalg.eigvals(J))))
    return aggregate(W, net["types"], pilot.TYPES), np.array(values)


def fitted_features(snapshot, nets, targets, model, seed, settle):
    """Linearize target wiring at the matched own bump, never a post-swap state."""
    with np.load(snapshot, allow_pickle=False) as data:
        if (str(data["model"]), int(data["seed"]), int(data["settle"])) != (model, seed, settle):
            raise ValueError(f"Snapshot metadata mismatch: {snapshot}")
        params = {k: data[k] for k in ("b", "ltau", "lw0", pilot.MODELS[model][1])}
        hb = dict(nets["hemibrain"], model=model)
        states = data["states"].astype(float)
        if states.ndim != 2 or states.shape[1] != hb["N"] or not len(states):
            raise ValueError(f"Invalid source states: {snapshot}")
        own, rho = radii(hb, params, states)
        features = {}
        for name in targets:
            net = dict(nets[name], model=model)
            pairs = data["pairs_" + name]
            if (pairs.dtype.kind not in "iu" or pairs.shape != (net["N"],)
                    or np.any(pairs < 0) or np.any(pairs >= hb["N"])
                    or not np.array_equal(hb["types"][pairs], net["types"])):
                raise ValueError(f"Invalid {name} mapping")
            mapped = swap.transfer(params, hb, net, pairs)
            target, other = radii(net, mapped, states[:, pairs])
            features[name] = dict(weight_distance=relative_distance(own, target),
                                  delta_radius=np.mean(other - rho),
                                  mean_radius_hemi=rho.mean(), mean_radius_target=other.mean())
        return features


def load_results(paths):
    parts = []
    for path in paths:
        df = pd.read_csv(path)
        # Early FAFB results predate the explicit target field.
        df = df.loc[df.condition.str.fullmatch(r"swap_(fafb|mcns|banc)_no_refit")].copy()
        if df.empty:
            continue
        target = df.condition.str.split("_").str[1]
        if "target" in df and not df.target.eq(target).all():
            raise ValueError(f"Inconsistent target labels in {path}")
        df["target"] = target
        df["folder"] = str(path.parent)
        parts.append(df)
    if not parts:
        raise ValueError("No swap outcomes in supplied results")
    starts = pd.concat(parts, ignore_index=True)
    required = KEYS + ["start", "settle_steps", "excluded_control", "classification"]
    if (starts[required].isna().any().any() or starts.duplicated(KEYS + ["start"]).any()
            or not starts.model.isin(pilot.MODELS).all()
            or not pd.api.types.is_bool_dtype(starts.excluded_control)
            or not starts.classification.isin(["intact", "collapse", "runaway", "deformed"]).all()
            or not starts.settle_steps.eq(50).all()):
        raise ValueError("Expected unique, complete, settle-50 A–D swap rows")
    starts["intact"] = starts.classification.eq("intact")
    return starts


def predictors(starts, nets, scale):
    total = scale.loc[scale.pre_type.eq("ALL")].set_index("fly").mean_ratio_to_hemibrain
    signed = {k: aggregate(np.asarray(n["C"]) * np.asarray(n["sgn"])[None, :],
                           n["types"], pilot.TYPES) for k, n in nets.items()}
    rows = []
    for (model, seed, folder), group in starts.groupby(["model", "seed", "folder"]):
        names = group.target.unique()
        path = Path(folder) / f"baseline_{model}_{seed}.npz"
        fitted = fitted_features(path, nets, names, model, seed, 50) if path.exists() else {}
        for name in names:
            row = dict(model=model, seed=seed, target=name, total_input_ratio=total[name],
                       signed_wiring_distance=relative_distance(signed["hemibrain"], signed[name]),
                       weight_distance=np.nan, delta_radius=np.nan,
                       fitted_status="available" if fitted else "missing_snapshot")
            row.update(fitted.get(name, {}))
            rows.append(row)
    return pd.DataFrame(rows)


def auc(labels, scores):
    pos = np.asarray(labels, dtype=bool)
    n = pos.sum()
    if not n or n == len(pos):
        return np.nan
    return (rankdata(scores)[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n))


def report(starts, features):
    valid = starts.loc[~starts.excluded_control]
    counts = valid.groupby(KEYS).intact.agg(["size", "sum"]).reset_index()
    units = features.merge(counts, on=KEYS, how="left", validate="one_to_one")
    units = units.rename(columns={"size": "eligible", "sum": "intact"})
    units[["eligible", "intact"]] = units[["eligible", "intact"]].fillna(0).astype(int)
    units["intact_pct"] = 100 * units.intact / units.eligible.replace(0, np.nan)
    scored = valid.merge(features, on=KEYS, validate="many_to_one")
    rows = []
    for model, group in units.groupby("model"):
        for target in ["all", *sorted(group.target.unique())]:
            u = group if target == "all" else group.loc[group.target.eq(target)]
            s = scored.loc[scored.model.eq(model) & scored.target.isin(u.target)]
            for metric, direction in DIRECTIONS.items():
                pairs = u.dropna(subset=[metric, "intact_pct"])
                trials = s.dropna(subset=[metric])
                rho = np.nan
                if pairs[metric].nunique() > 1 and pairs.intact_pct.nunique() > 1:
                    rho = spearmanr(pairs[metric], pairs.intact_pct).statistic
                rows.append(dict(model=model, target=target, predictor=metric,
                                 n_seed_targets=len(pairs), n_unique=pairs[metric].nunique(),
                                 spearman_rho=rho, n_starts=len(trials), n_intact=int(trials.intact.sum()),
                                 auc_direction=direction,
                                 auc_intact=auc(trials.intact, direction * trials[metric])))
    return units, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", nargs="+", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = ("hemibrain", *TARGETS)
    with TemporaryDirectory() as tmp:
        nets = dict(zip(names, load_networks(args.archive, Path(tmp), names)))
    scale = input_scale(nets, pilot.TYPES)
    scale.to_csv(args.out / "input_scale.csv", index=False)
    print(scale.loc[scale.pre_type.eq("ALL")].to_string(index=False))
    if args.results:
        starts = load_results(args.results)
        features = predictors(starts, nets, scale)
        units, stats = report(starts, features)
        if features.fitted_status.ne("available").any():
            print("exploratory: missing fitted snapshots. Fitted distances and radii left blank.")
        for name, frame in (("baselines", units), ("prediction", stats)):
            frame.insert(0, "analysis", "exploratory")
            frame.to_csv(args.out / f"{name}.csv", index=False)
        print(stats.loc[stats.target.eq("all")].to_string(index=False))


if __name__ == "__main__":
    main()
