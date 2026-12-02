"""Preregistration v2 §4: predict post-refit 200-step test error.

Run after deposit with refit_gains_L0.npz from refit_save_gains.py.
The default null permutes unordered version-pair scores as written in §4.
The full run requires an explicit --baseline-inference choice because §4
specifies a positive-association null and Holm for two comparisons without
specifying a baseline-comparison null. See the options below.

Start with the 64 frozen ring headings and apply the §6 unperturbed bump-loss
exclusion before averaging absolute drift. The CSV records the denominator.
Pooled and held-out correlations use network–target units. Permutations use
unordered version pairs after taking the seed median within each direction.

--smoke checks one source network and one target and writes no results.
"""

import argparse
from itertools import combinations, permutations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.stats import rankdata, spearmanr

from confirm_h1_h3 import (
    FLIES, NETWORK_DIR, OUTPUT_DIR, SMOKE_NETWORK, SMOKE_TARGET, clean_rings,
    drift_predictions, load_maps, source_fly, target_in_source_order,
)
from drift_check1 import load_wirings
from drift_check1b import LONG_STEPS, simulate_relative
from wiring_maps import map_distance, maps as angular_maps, positions, type_shares

PREDICTOR = "predicted_mean_abs200"
BASELINES = ("wiring_distance", "delta_w_frobenius")
METRICS = (PREDICTOR, *BASELINES)


def v2_distances(versions):
    """The unthinned, oriented v2 wiring-map distance on archived subnetworks."""
    features = {}
    for version in versions:
        folder = NETWORK_DIR / version
        neurons = pd.read_csv(folder / "subnetwork_neurons.csv")
        adjacency = load_npz(folder / "subnetwork_adjacency.npz").toarray()
        groups, angles = positions(neurons, adjacency)
        features[version] = (
            [angular_maps(adjacency, groups, angles, reflect) for reflect in (False, True)],
            type_shares(adjacency, groups),
        )
    reference, reference_shares = features["mcns"][0][0], features["mcns"][1]
    oriented = {
        version: (min(candidates, key=lambda value: map_distance(
            reference, value, reference_shares, shares
        )), shares)
        for version, (candidates, shares) in features.items()
    }
    return {
        frozenset((a, b)): map_distance(oriented[a][0], oriented[b][0],
                                        oriented[a][1], oriented[b][1])
        for a, b in combinations(versions, 2)
    }


def read_refits(path):
    columns = ["network", "source", "target", "level", "target_n", "status", "protocol", "test200"]
    with np.load(path, allow_pickle=False) as archive:
        metadata = pd.DataFrame({name: archive[name] for name in columns})
        gains = archive["gain"]
    if len(gains) != len(metadata) or metadata.duplicated(["network", "target"]).any():
        raise ValueError("Invalid or duplicate refit rows")
    if not (metadata["level"] == 0).all():
        raise ValueError("H2 requires a level-zero refit archive")
    if not metadata["network"].str.split("|").str[0].equals(metadata["source"]):
        raise ValueError("Refit source identifiers disagree with the network keys")
    metadata["gain"] = list(gains)
    return metadata.set_index(["network", "target"], verify_integrity=True)


def control_intact(ring):
    empty = np.empty((0, *ring.weights.shape), dtype=ring.weights.dtype)
    _, _, results = simulate_relative(
        ring.states, ring.theta, ring.weights, empty, ring.bias,
        ring.epg, ring.readout, ring.offset,
    )
    return ~results[LONG_STEPS][3]


def predict_refit(ring, target_weights, target_gain, indices, intact):
    effective = target_weights * np.exp(target_gain)[:, None]
    mapped = effective[np.ix_(indices, indices)]
    drift, _ = drift_predictions(ring, mapped[None])
    valid = intact & np.isfinite(drift[0])
    mean_drift = np.abs(drift[0, valid]).mean() if valid.any() else np.nan
    frobenius = np.linalg.norm(mapped.astype(np.float64) - ring.weights)
    return mean_drift, frobenius, int(valid.sum())


def build_results(refits, smoke):
    wirings = load_wirings()
    counts = {name: len(row[0]) for name, row in wirings.items()}
    maps = load_maps(NETWORK_DIR)
    versions = ("mcns", SMOKE_TARGET) if smoke else tuple(wirings)
    distances = v2_distances(versions)
    rows = []
    for ring in clean_rings(wirings, OUTPUT_DIR / "stage4d_params.npz", smoke):
        intact = control_intact(ring)
        for target in (SMOKE_TARGET,) if smoke else wirings:
            if target == ring.source:
                continue
            indices = target_in_source_order(maps, counts, ring.source, target)
            if indices is None:
                continue
            row = {
                "network": ring.network, "source": ring.source, "source_fly": source_fly(ring.source),
                "target": target, "status": "missing_refit", "protocol": "", "test200": np.nan,
                PREDICTOR: np.nan, "delta_w_frobenius": np.nan, "n_prediction_headings": 0,
                "wiring_distance": distances[frozenset((ring.source, target))],
                "control_lost_headings": int((~intact).sum()),
            }
            key = ring.network, target
            if key not in refits.index:
                rows.append(row)
                continue
            refit = refits.loc[key]
            row.update(status=refit["status"], protocol=refit["protocol"], test200=refit["test200"])
            if refit["status"] == "ok" and np.isfinite(refit["test200"]):
                n = counts[target]
                gain = refit["gain"][:n]
                if int(refit["target_n"]) != n or len(gain) != n:
                    raise ValueError(f"Refit gain shape does not match target: {key}")
                if not np.all(np.isfinite(gain)):
                    row["status"] = "diverged"
                else:
                    for attempt in (1, 2):
                        try:
                            drift, norm, n_headings = predict_refit(
                                ring, wirings[target][0], gain, indices, intact
                            )
                            row.update({
                                PREDICTOR: drift, "delta_w_frobenius": norm,
                                "n_prediction_headings": n_headings,
                            })
                            if not np.isfinite(drift) or not np.isfinite(norm):
                                row["status"] = "undefined_prediction"
                            break
                        except (ArithmeticError, np.linalg.LinAlgError, RuntimeError) as error:
                            print(f"{key}, attempt {attempt}: {error}", flush=True)
                            if attempt == 2:
                                row["status"] = "crashed"
            rows.append(row)
        print(f"Processed H2 network {ring.network}", flush=True)
    return pd.DataFrame(rows)


def integer_ranks(values):
    ranks = np.rint(2 * rankdata(values)).astype(np.int64)
    ranks -= ranks.min()
    step = int(np.gcd.reduce(ranks))
    return ranks // step if step else ranks


def exact_pair_association(predictor, outcome):
    """Right-tail Spearman probability for all permutations of pair scores.

    Count assignments of integer ranks by subset and dot product. Tied ranks
    retain their multiplicity. Every prefix count fits in uint64 for at most
    21 pairs (20!); accumulate the final tail with Python integers.
    """
    x, y = integer_ranks(predictor), integer_ranks(outcome)
    n = len(x)
    if n < 2 or not x.any() or not y.any():
        return np.nan, 0
    if n > 21:
        raise ValueError("Exact rank counting supports at most 21 unordered version pairs")
    observed = int(x @ y)
    x, y = sorted(x.tolist()), sorted(y.tolist())
    bits = [1 << i for i in range(n)]
    previous = {0: (0, np.ones(1, dtype=np.uint64))}
    for k in range(1, n):
        current = {}
        ascending = y[:k]
        descending = ascending[::-1]
        for indices in combinations(range(n), k):
            mask = sum(bits[i] for i in indices)
            low = sum(x[i] * w for i, w in zip(indices, descending))
            high = sum(x[i] * w for i, w in zip(indices, ascending))
            counts = np.zeros(high - low + 1, dtype=np.uint64)
            for i in indices:
                origin, before = previous[mask ^ bits[i]]
                start = origin + x[i] * y[k - 1] - low
                counts[start:start + len(before)] += before
            current[mask] = low, counts
        previous = current
    mask = (1 << n) - 1
    exceedances = 0
    for i, bit in enumerate(bits):
        origin, counts = previous[mask ^ bit]
        first = max(0, observed - origin - x[i] * y[-1])
        exceedances += int(counts[first:].sum(dtype=np.uint64))
    total = factorial(n)
    return exceedances / total, total


def exact_label_association(pairs, predictor, outcome):
    """Sensitivity null that preserves shared endpoints among version pairs."""
    vertices = sorted(set().union(*pairs))
    pair_ids = {pair: j for j, pair in enumerate(pairs)}
    x, y = integer_ranks(predictor), integer_ranks(outcome)
    if not x.any() or not y.any():
        return np.nan, 0
    observed = x @ y
    hits, total = 0, 0
    for order in permutations(vertices):
        rename = dict(zip(vertices, order))
        indices = [pair_ids.get(frozenset(rename[v] for v in pair)) for pair in pairs]
        if None not in indices:
            hits += x[indices] @ y >= observed
            total += 1
    return hits / total, total


def exact_paired_delta(predictor, baseline, outcome):
    """One-sided paired swaps of rank scores within unordered pair units.

    The observed statistic is Spearman rho(predictor, outcome) minus
    Spearman rho(baseline, outcome). Under the comparison null the two
    predictors' rank scores are exchangeable within a pair.
    """
    x, z, y = map(rankdata, (predictor, baseline, outcome))
    yc = y - y.mean()
    yn = np.linalg.norm(yc)
    if not yn or not np.ptp(x) or not np.ptp(z):
        return np.nan
    observed = ((x - x.mean()) @ yc / np.linalg.norm(x - x.mean())
                - (z - z.mean()) @ yc / np.linalg.norm(z - z.mean())) / yn
    n = len(x)
    total = 1 << n
    hits = 0
    shifts = np.arange(n, dtype=np.uint32)
    for start in range(0, total, 16384):
        flags = ((np.arange(start, min(total, start + 16384), dtype=np.uint32)[:, None]
                  >> shifts) & 1).astype(bool)
        a = np.where(flags, z, x)
        b = np.where(flags, x, z)
        a -= a.mean(axis=1, keepdims=True)
        b -= b.mean(axis=1, keepdims=True)
        an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        ra = np.divide(a @ yc, an * yn, out=np.zeros(len(a)), where=an > 0)
        rb = np.divide(b @ yc, bn * yn, out=np.zeros(len(b)), where=bn > 0)
        hits += int(((ra - rb) >= observed - 1e-12).sum())
    return hits / total


def holm(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return np.full_like(values, np.nan)
    order = np.argsort(values)
    corrected = np.empty_like(values)
    corrected[order] = np.minimum(1, np.maximum.accumulate(
        values[order] * np.arange(len(values), 0, -1)
    ))
    return corrected


def correlations(data):
    return {metric: spearmanr(data[metric], data["test200"]).statistic
            if data[metric].nunique() > 1 and data["test200"].nunique() > 1 else np.nan
            for metric in METRICS}


def report(results, permutation, baseline_inference):
    columns = [*METRICS, "test200"]
    usable = results.loc[(results["status"] == "ok") & np.isfinite(results[columns]).all(axis=1)]
    if not len(usable):
        raise ValueError("No complete H2 units")
    pooled = correlations(usable)
    folds = []
    for fly in FLIES:
        data = usable.loc[usable["source_fly"] == fly]
        folds.append({"held_out_fly": fly, "n_units": len(data), **correlations(data)})
    print(f"H2 pooled Spearman rho over {len(usable)} source-network × target units: {pooled}")
    print("Leave-one-source-fly-out correlations (the frozen predictor has no fitted parameters):")
    print(pd.DataFrame(folds).to_string(index=False))

    # Collapse seeds within each direction, then average the two directions.
    directed = usable.groupby(["source", "target"], as_index=False)[columns].median()
    directed["pair"] = [tuple(sorted((a, b))) for a, b in zip(directed.source, directed.target)]
    pairs = directed.groupby("pair")[columns].mean()
    pair_rho = correlations(pairs)
    x, y = pairs[PREDICTOR].to_numpy(), pairs["test200"].to_numpy()
    if permutation == "pair-blocks":
        p_positive, assignments = exact_pair_association(x, y)
    else:
        p_positive, assignments = exact_label_association(
            [frozenset(pair) for pair in pairs.index], x, y
        )
    print(f"Unordered pairs: {len(pairs)}. Pair-level correlations: {pair_rho}")
    print(f"Exact one-sided positive-association p = {p_positive:.8g} ({assignments} assignments)")

    if baseline_inference == "paired-delta":
        p = [exact_paired_delta(x, pairs[name].to_numpy(), y) for name in BASELINES]
    else:
        # In this reading the baseline effects are descriptive and the same
        # preregistered positive-association test underlies both comparisons.
        p = [p_positive] * len(BASELINES)
    adjusted = holm(p)
    comparisons = pd.DataFrame({
        "baseline": BASELINES,
        "pair_delta_rho": [pair_rho[PREDICTOR] - pair_rho[name] for name in BASELINES],
        "p": p, "p_holm": adjusted,
    })
    print(f"Baseline comparison method: {baseline_inference}")
    print(comparisons.to_string(index=False))
    wins = sum(fold[PREDICTOR] > fold["wiring_distance"] for fold in folds)
    success = (pooled[PREDICTOR] >= 0.50 and np.all(adjusted < 0.05) and wins >= 3)
    print(f"Held-out fly wins over distance: {wins}/4")
    print(f"H2 criterion met: {bool(success)}")
    print("Unit status counts:")
    print(results["status"].value_counts().to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gains", type=Path, default=OUTPUT_DIR / "refit_gains_L0.npz")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "confirm_h2.csv")
    parser.add_argument(
        "--permutation", choices=("pair-blocks", "version-labels"), default="pair-blocks",
        help="Use the §4 pair-block null (default) or the shared-endpoint sensitivity null",
    )
    parser.add_argument(
        "--baseline-inference", choices=("paired-delta", "shared-association"),
        help="Paired one-sided delta-rho tests, or Holm on the shared positive-association p",
    )
    args = parser.parse_args()
    if not args.smoke and args.baseline_inference is None:
        parser.error("Choose --baseline-inference to resolve the comparison null in §4")
    results = build_results(read_refits(args.gains), args.smoke)
    if args.smoke:
        if len(results) != 1 or results["status"].iat[0] != "ok":
            raise RuntimeError("The one-network, one-target H2 smoke produced no finite prediction")
        print(f"Smoke passed: {SMOKE_NETWORK} → {SMOKE_TARGET}.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)
    report(results, args.permutation, args.baseline_inference)


if __name__ == "__main__":
    main()
