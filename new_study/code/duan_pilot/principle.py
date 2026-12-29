"""PRINCIPLE v1, fixed before results. Pure design and wiring operations."""
import numpy as np

from . import confirm_design as d, grid, scoring

LABEL = "PRINCIPLE v1, fixed before results"
PARTS = {"P1": d.MODELS, "P2": ("A", "C", "Ceq")}
FLIES = ("fafb", "mcns", "banc")
BINS = (8, 16)
COARSE = ("original", "coarse_8", "coarse_16")
BASELINES = ("no_refit", d.HTTA)


def fold(held):
    if held not in FLIES:
        raise ValueError(held)
    return ("hemibrain",) + tuple(name for name in FLIES if name != held)


def shared_loss(params, cues, *, nets):
    from . import pilot
    return sum(pilot.loss(params, net, cues) for net in nets) / len(nets)


def groups(net, bins):
    if bins not in BINS:
        raise ValueError(bins)
    # map_input keeps the inferred EPG anchors and calls positions.anchored_angles.
    angles = scoring.map_input(net)["ang"]
    if not np.isfinite(angles).all():
        raise ValueError("Non-finite compass position")
    sector = np.floor((angles % (2*np.pi)) * bins / (2*np.pi)).astype(int) % bins
    sector[net["types"] == "ER"] = 0
    return bins * np.asarray(net["tid"]) + sector


def coarse(weights, labels):
    W = np.asarray(weights)
    if W.shape != (len(labels), len(labels)) or not np.isfinite(W).all():
        raise ValueError("Expected finite square weights matching the neuron labels")
    _, idx = np.unique(labels, return_inverse=True)
    block = (idx[:, None] * (idx.max()+1) + idx).ravel()
    total = np.bincount(block, weights=W.ravel())
    size = np.bincount(block)
    return (total / size)[block].reshape(W.shape).astype(W.dtype)


def distances(hb, targets, checks):
    for name in d.TARGETS:
        check = checks[name]
        row = dict(target=name, type_distance=np.nan, neuron_distance=np.nan,
                   pairs=0, distinct_sources=0, status="ok", reason="")
        try:
            if check["status"] != "aligned":
                raise ValueError(check.get("reason", "Unaligned"))
            target = targets[name]
            row["type_distance"] = grid.distance(hb, target)["distance"]
            pairs = np.asarray(check["target_to_source"])
            row.update(pairs=len(pairs), distinct_sources=len(np.unique(pairs)))
            matched = np.asarray(hb["C"], float)[np.ix_(pairs, pairs)]
            denom = np.linalg.norm(matched)
            if not denom or not np.isfinite(row["type_distance"]):
                raise ValueError("Undefined wiring distance")
            row["neuron_distance"] = np.linalg.norm(np.asarray(target["C"])-matched) / denom
        except (ValueError, FloatingPointError, IndexError) as exc:
            row.update(status="undefined", reason=str(exc))
        yield row
