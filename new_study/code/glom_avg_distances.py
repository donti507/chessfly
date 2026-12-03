"""EXPLORATORY glomerulus averaging at the Fix A target depth and threshold.

Use local instances where available. raw/glom_instance_labels.csv preserves
Male CNS v1.0 body-instance annotations and labels transferred through the
published BANC v888 cross-dataset matches. Transfers require the same cell
subtype and agreement among matches to that body. Use hemibrain, then male
CNS, as the annotated reference. The three FAFB variants share assignments.

Sources for the lookup:
https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/body-annotations-male-cns-v1.0-minconf-0.5.feather
https://storage.googleapis.com/lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888/banc_888_meta.feather
https://github.com/flyconnectome/flywire_annotations/blob/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/Supplemental_file5_hemibrain_meta.csv

Average each directed group block over possible neuron pairs, excluding
self-pairs and counting missing connections as zeros. Use the resulting
block means and group circular centroids for the Fix A maps and pathway
weights. PEN subtypes and Delta7 labeled glomerulus sets remain distinct.
ER groups use type and hemisphere where available because Fix A uses ER
only for type shares. PEG remains at neuron resolution. Missing bridge
labels use 16 fixed wiring-inferred angle bins per subtype, shared by body
ID across same-animal versions. A labels-only sensitivity leaves unresolved
neurons as singletons. Infer individual angles separately at each thinning
before taking group centroids, as in the paired raw Fix A calculation.
"""

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from fixA_depth_matched_distances import D, PAIRS, VERSIONS, features, orient, thin
from wiring_maps import maps, type_shares


STUDY = Path(__file__).resolve().parents[1]
BASE = {
    "mcns_neuprint": "mcns", "mcns_v09": "mcns", "fafb_unfiltered": "fafb",
    "fafb_buhmann": "fafb", "banc_v626": "banc",
}
LABEL_DATASET = {**BASE, "banc_v626": "banc_v626"}
BRIDGE = re.compile(r"^(EPGt|EPG|PEN_a|PEN_b|Delta7)")
INSTANCE_GLOM = re.compile(r"(?:^|_)((?:[LR][1-9])+)(?:_|$)")
GLOM_TOKEN = re.compile(r"[LR][1-9]")
ANGLE_BINS = 16
THRESHOLD = 5
METHODS = ("raw", "averaged", "labels_only")


def load_inputs():
    versions = {}
    for name in VERSIONS:
        folder = STUDY / "networks" / name
        neurons = pd.read_csv(folder / "subnetwork_neurons.csv", dtype={"bodyId": str})
        adj = load_npz(folder / "subnetwork_adjacency.npz").toarray()
        versions[name] = neurons, adj
    return versions


def glomerulus(value):
    match = INSTANCE_GLOM.search(str(value))
    return "+".join(sorted(set(GLOM_TOKEN.findall(match[1])))) if match else None


def angular_bins(raw):
    """Use the reference version's inferred bins for recurring within-fly IDs."""
    angles = {name: pd.Series(features(n, np.where(a >= THRESHOLD, a, 0))["ang"], index=n.bodyId)
              for name, (n, a) in raw.items()}
    bins_by_version = {}
    for name, (neurons, _) in raw.items():
        current, reference = angles[name], angles[BASE.get(name, name)]
        if name in BASE:
            anchors = neurons.loc[neurons.type.str.startswith("EPG"), "bodyId"]
            anchors = anchors[anchors.isin(reference.index)]
            x, y = current.loc[anchors].to_numpy(), reference.loc[anchors].to_numpy()
            phase = [np.mean(np.exp(1j * (y - sign * x))) for sign in (1, -1)]
            choice = int(abs(phase[1]) > abs(phase[0]))
            aligned = (1, -1)[choice] * current + np.angle(phase[choice])
            current = reference.reindex(current.index).combine_first(aligned).reindex(current.index)
        bins_by_version[name] = np.floor(((current + np.pi) % (2 * np.pi)) * ANGLE_BINS / (2 * np.pi))
    return bins_by_version


def assignments(raw):
    lookup = pd.read_csv(STUDY / "raw" / "glom_instance_labels.csv", dtype={"bodyId": str})
    lookup = lookup.set_index(["dataset", "bodyId"], verify_integrity=True)
    bins = angular_bins(raw)
    methods, counts = {}, {}
    for name, (neurons, _) in raw.items():
        supplements = lookup.loc[LABEL_DATASET.get(name, name)] if name != "hemibrain" else None
        combined, observed = [], []
        coverage = dict(direct=0, transferred=0, inferred=0)
        for row in neurons.itertuples(index=False):
            kind = row.type
            label = getattr(row, "glomerulus", None) or getattr(row, "instance", None)
            if BRIDGE.match(kind):
                glom = glomerulus(label)
                if glom:
                    coverage["direct"] += 1
                elif supplements is not None and row.bodyId in supplements.index:
                    extra = supplements.loc[row.bodyId]
                    glom = glomerulus(extra["instance"])
                    coverage["direct" if extra["evidence"] == "direct_instance" else "transferred"] += 1
                if glom:
                    pooled = labeled = (kind, "PB", glom)
                else:
                    labeled = (kind, "neuron", row.bodyId)
                    pooled = (kind, "inferred_angle", str(bins[name].loc[row.bodyId]))
                    coverage["inferred"] += 1
            elif kind.startswith("ER"):
                side = getattr(row, "side", "")
                if not side and isinstance(label, str):
                    side = {"L": "left", "R": "right"}.get(label.rsplit("_", 1)[-1], "")
                pooled = labeled = (kind, "ER", str(side))
            else:
                pooled = labeled = (kind, "neuron", row.bodyId)
            combined.append(pooled)
            observed.append(labeled)
        methods[name] = (partition(combined), partition(observed))
        counts[name] = coverage
        print(f"EXPLORATORY {name}: bridge labels {coverage['direct']} direct, "
              f"{coverage['transferred']} transferred, {coverage['inferred']} inferred", flush=True)
    return methods, counts


def partition(keys):
    ids, _ = pd.factorize(pd.MultiIndex.from_tuples(keys))
    n = np.bincount(ids)
    membership = np.eye(len(n))[ids]
    possible = np.outer(n, n) - np.diag(n)
    first = np.unique(ids, return_index=True)[1]
    return membership, possible, first


def averaged_features(raw, grouping):
    membership, possible, first = grouping
    adjacency = raw["A"]
    totals = membership.T @ adjacency @ membership
    # The archived subnetworks have no autapses. Ignore them if present.
    totals[np.diag_indices_from(totals)] -= membership.T @ np.diag(adjacency)
    mean = np.divide(totals, possible, out=np.zeros_like(totals), where=possible > 0)
    g = raw["g"][first]
    angle = raw["ang"]
    direction = np.zeros(len(angle), dtype=complex)
    good = np.isfinite(angle)
    direction[good] = np.exp(1j * angle[good])
    centroid = np.angle(membership.T @ direction)
    centroid[membership.T @ good.astype(float) == 0] = np.nan
    return dict(A=mean, g=g, ang=centroid, shares=type_shares(mean, g))


def oriented_maps(feats):
    reference = feats["mcns"]
    reference["maps"] = maps(reference["A"], reference["g"], reference["ang"])
    for name in VERSIONS:
        if name != "mcns":
            feats[name]["maps"] = orient(feats[name], reference)
    return feats


def maps_for(raw, groupings, matrices):
    plain = {name: features(n, matrices[name]) for name, (n, _) in raw.items()}
    modes = {key: {} for key in METHODS[1:]}
    for name, f in plain.items():
        for method, grouping in zip(METHODS[1:], groupings[name]):
            modes[method][name] = averaged_features(f, grouping)
    return {key: oriented_maps(value) for key, value in {"raw": plain, **modes}.items()}


def thinned_maps(raw, groupings, depth, rng):
    matrices = {name: thin(A, min(1.0, depth / A.sum()), THRESHOLD, rng)
                for name, (_, A) in raw.items()}
    return maps_for(raw, groupings, matrices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    raw = load_inputs()
    groupings, coverage = assignments(raw)
    pair_keys = {frozenset((a, b)) for _, a, b in PAIRS}
    pairs = [*PAIRS, *(("other", a, b) for a, b in combinations(VERSIONS, 2) if frozenset((a, b)) not in pair_keys)]
    depth = min(A.sum() for _, A in raw.values())
    rng = np.random.default_rng(0)
    distances = {method: [] for method in METHODS}
    floors = {method: [] for method in METHODS}
    for _ in range(args.reps):
        first = thinned_maps(raw, groupings, depth, rng)
        second = thinned_maps(raw, groupings, depth, rng)
        for method in METHODS:
            f, g = first[method], second[method]
            distances[method].append([D(f, f, a, b) for _, a, b in pairs])
            floors[method].append([D(f, g, name, name) for name in VERSIONS])
    unthinned = maps_for(raw, groupings, {v: np.where(A >= THRESHOLD, A, 0) for v, (_, A) in raw.items()})
    as_stored = oriented_maps({v: features(n, A) for v, (n, A) in raw.items()})
    table = pd.DataFrame(pairs, columns=["comparison", "a", "b"])
    table.insert(0, "analysis", "EXPLORATORY")
    table["depth"] = int(depth)
    table["threshold"] = THRESHOLD
    table["n_thinnings"] = args.reps
    table["as_stored_raw_dist"] = [D(as_stored, as_stored, a, b) for _, a, b in pairs]
    for method in METHODS:
        values = np.asarray(distances[method])
        table[f"{method}_dist_mean"] = values.mean(axis=0)
        lo, hi = np.quantile(values, [0.025, 0.975], axis=0)
        table[f"{method}_dist_lo"], table[f"{method}_dist_hi"] = lo, hi
        floor = dict(zip(VERSIONS, np.mean(floors[method], axis=0)))
        table[f"{method}_floor_mean"] = .5 * (table.a.map(floor) + table.b.map(floor))
        table[f"{method}_excess_mean"] = table[f"{method}_dist_mean"] - table[f"{method}_floor_mean"]
        f = unthinned[method]
        table[f"unthinned_t5_{method}_dist"] = [D(f, f, a, b) for _, a, b in pairs]
    for side in ("a", "b"):
        for status in ("direct", "transferred", "inferred"):
            table[f"{side}_bridge_{status}"] = table[side].map({name: row[status] for name, row in coverage.items()})
    table.to_csv(STUDY / "results_v3" / "glom_avg_distances.csv", index=False)
    flywire = table.loc[table["comparison"].eq("synapse detector") | (table.a.eq("fafb") & table.b.eq("fafb_unfiltered"))]
    columns = ["comparison", "a", "b", "as_stored_raw_dist", "raw_dist_mean", "averaged_dist_mean",
               "labels_only_dist_mean", "averaged_floor_mean", "unthinned_t5_raw_dist", "unthinned_t5_averaged_dist"]
    print("\nEXPLORATORY FlyWire detector and filtering distances")
    print(flywire[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
