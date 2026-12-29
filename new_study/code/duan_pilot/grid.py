"""Fixed exploratory design. No outcomes, optimization or I/O."""
from dataclasses import dataclass
from itertools import product

import numpy as np

LABEL = "exploratory"
TARGETS = ("fafb", "mcns", "banc", "fafb_buhmann", "fafb_unfiltered",
           "banc_v626", "mcns_v09", "mcns_neuprint")
MODES = ("no_refit", "inputnorm", "typenorm")
SEEDS = tuple(range(10))
SELECTION_SEEDS = (0, 1, 2)
HEADINGS = 32
SETTLE = 50
LR = (.01, .03, .1)
BIAS = (0., .5)


@dataclass(frozen=True)
class Setting:
    model: str
    name: str
    steps: int = 1500
    lr: float = .03
    bias: float = -2.
    cap: float = 10.
    temperature: float | None = None
    relative_floor: bool = False


BASE = tuple(Setting(m, m) for m in "ABCD")
DIAL = (tuple(Setting("C", f"C_cap_{c}", cap=float(c)) for c in (1, 2, 5, 10))
        + tuple(Setting("C", f"C_softplus_{t}", temperature=t) for t in (.1, .5, 1.)))
EFFORT = tuple(Setting(m, f"{m}_lr_{lr}_bias_{bias}", 3000, lr, bias, relative_floor=True)
               for m, lr, bias in product("CD", LR, BIAS))


def choose(model, exclusions):
    """Only complete fits qualify. Grid order resolves exact count ties."""
    candidates = [s for s in EFFORT if s.model == model and exclusions.get(s.name) is not None]
    return min(candidates, key=lambda s: exclusions[s.name], default=None)


def block_totals(W, tid):
    membership = np.eye(6)[np.asarray(tid)]
    return membership.T @ np.asarray(W, dtype=float) @ membership


def wiring(net):
    # Unsigned anatomical input, not a function of the selected model or seed.
    C = np.asarray(net["C"], dtype=float)
    counts = np.bincount(np.asarray(net["tid"]), minlength=6)
    if np.any(counts == 0) or not np.isfinite(C).all():
        raise ValueError("Incomplete or non-finite wiring")
    return block_totals(C, net["tid"]) / counts[:, None], C.sum() / len(C)


def distance(source, target):
    H, mean_h = wiring(source)
    T, mean_t = wiring(target)
    return dict(distance=float(np.linalg.norm(T-H) / np.linalg.norm(H)),
                input_ratio=float(mean_t / mean_h))


def block_inputs(W, tid):
    """Absolute input from each presynaptic type per postsynaptic cell."""
    counts = np.bincount(np.asarray(tid), minlength=6)[:, None]
    totals = block_totals(np.abs(W), tid)
    return np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)


def normalize(own, target, own_tid, target_tid, mode):
    """Scale fitted, signed post-by-pre weights. Never synthesize missing edges."""
    if mode == "no_refit":
        return target
    H, T = np.asarray(own, dtype=float), np.asarray(target, dtype=float)
    if mode == "inputnorm":
        source = np.asarray(np.abs(H).sum() / len(H))
        dest = np.asarray(np.abs(T).sum() / len(T))
    elif mode == "typenorm":
        source, dest = block_inputs(H, own_tid), block_inputs(T, target_tid)
    else:
        raise ValueError(mode)
    impossible = (dest == 0) & (source != 0)
    if impossible.any():
        raise ValueError(f"Zero target total for nonzero source at {np.argwhere(impossible).tolist()}")
    factors = np.divide(source, dest, out=np.ones_like(dest), where=dest != 0)
    if mode == "typenorm":
        factors = factors[np.ix_(np.asarray(target_tid), np.asarray(target_tid))]
    result = (T * factors).astype(np.result_type(np.asarray(target).dtype, np.float32))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite scaled weights")
    return result
