"""Fixed protocol and backend-independent candidate selection."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

LABEL = "HTTA-search confirmation, design fixed before results"
PARTS = {"CF_A": "A", "CF_C": "C", "CF_A_extra": "A", "CF_C_extra": "C"}
AMENDMENT = 1
SEEDS = tuple(range(20, 30))
PLAIN, CORAL, STABLE, SEARCH, ORACLE = (
    "no_refit", "CORAL-type", "HTTA-6-meanstd-stable", "HTTA-search", "Oracle-5")
BASE_METHODS = (PLAIN, CORAL, STABLE, SEARCH, ORACLE)
MATCHED, MULTI, HYBRID, STRUCTURAL = (
    "HTTA-Adam-matched", "HTTA-Adam-multistart", "HTTA-search+Adam", "Structural-map")
EXTRA_METHODS = (MATCHED, MULTI, HYBRID, STRUCTURAL)
METHODS = BASE_METHODS + EXTRA_METHODS
TYPES = ("EPG", "Delta7", "PEG", "PEN_a", "PEN_b", "ER")


def part_methods(part):
    return EXTRA_METHODS if part.endswith("_extra") else BASE_METHODS


def multistart(seed, model_index, target_index):
    rng = np.random.default_rng([RANDOM_STATE, seed, model_index, target_index,
                                 METHODS.index(MULTI)])
    return np.vstack([np.zeros(6), rng.uniform(-1.5, 1.5, (2, 6))])


def initial_u(gain, hybrid=False):
    limit = 1.49 if hybrid else np.nextafter(1.5, 0.)
    return np.arctanh(np.clip(np.asarray(gain, dtype=float), -limit, limit)/1.5)


def type_blocks(W, tid):
    """W is signed post-by-pre; average incoming sums over postsynaptic cells."""
    W, tid = np.asarray(W, dtype=float), np.asarray(tid)
    if W.shape != (len(tid), len(tid)) or not np.isfinite(W).all():
        raise ValueError("Invalid effective weights")
    membership = np.eye(6)[tid]
    counts = membership.sum(0)
    if np.any(counts == 0):
        raise ValueError("Missing cell type")
    return (membership.T @ W @ membership) / counts[:, None]


def structural_map(W, source_tid, transferred, target_tid):
    source = type_blocks(W, source_tid)
    target = type_blocks(transferred, target_tid)
    denom = np.sum(source*source, axis=1)
    masked = denom < 1e-12
    a = np.divide(np.sum(source*target, axis=1), denom,
                  out=np.full(6, np.nan), where=~masked)
    if not np.isfinite(denom).all() or not np.isfinite(a[~masked]).all():
        raise FloatingPointError("Nonfinite block row fit")
    nonpositive = (~masked) & (a <= 0)
    eligible = (~masked) & (a > 0) & np.isfinite(a)
    gain = np.zeros(6)
    gain[eligible] = np.clip(-np.log(a[eligible]), -1.5, 1.5)
    return gain, a, masked, nonpositive

BUDGETS = (25, 50, 100, 200)
RANDOM_STATE = 11019
DRAWS = 2000
KEY = ["model", "seed", "target"]

@dataclass
class Selection:
    best: float = np.inf
    index: int = -1
    gain: object = None
    burst: list = field(default_factory=list)
    collapse: list = field(default_factory=list)
    invalid: list = field(default_factory=list)

    def consider(self, index, gain, loss, finite, burst, collapsed):
        if burst:
            self.burst.append(index)
        if collapsed:
            self.collapse.append(index)
        if not finite or not np.isfinite(loss):
            self.invalid.append(index)
        elif not burst and not collapsed and loss < self.best:
            self.best, self.index, self.gain = float(loss), index, np.asarray(gain).copy()

    def result(self):
        warnings = [f"{name}: {','.join(map(str, indices))}" for name, indices in
                    (("burst", self.burst), ("collapse", self.collapse),
                     ("nonfinite", self.invalid)) if indices]
        fallback = self.gain is None
        if fallback:
            warnings.append("no eligible candidate; unadapted transfer")
        return (np.zeros(6) if fallback else self.gain.copy(),
                dict(status="fallback" if fallback else "ok", selected=self.index,
                     loss=None if fallback else self.best, warning=" | ".join(warnings),
                     burst_rejections=len(self.burst), collapse_rejections=len(self.collapse),
                     invalid_candidates=len(self.invalid), nonfinite=int(bool(self.invalid))))


def prefixes(starts, score):
    if len(starts) != BUDGETS[-1]:
        raise ValueError("Expected fixed 200-candidate list")
    results, selection = {}, Selection()
    for i, gain in enumerate(starts):
        loss, flags = score(gain)
        selection.consider(i, gain, float(loss), *map(bool, flags))
        if i+1 in BUDGETS:
            g, meta = selection.result()
            results[i+1] = g, dict(meta, forward_evals=i+1, backward_evals=0)
    return results


def statistics(table, complete=False, complete_extra=False):
    """Joint whole-seed resampling; each model receives equal weight."""
    samples = np.random.default_rng(RANDOM_STATE).integers(0, len(SEEDS), (DRAWS, len(SEEDS)))
    rates = table.pivot(index=KEY, columns="method", values="intact_pct").reindex(columns=METHODS)
    rows = []
    for comparator, hypothesis in ((PLAIN, "H1"), (STABLE, "H2"), (CORAL, "secondary"), (MULTI, "H3"),
                                   (MATCHED, "secondary"), (HYBRID, "secondary"),
                                   (STRUCTURAL, "secondary")):
        delta = rates[SEARCH] - rates[comparator]
        for target in [None, *sorted(table.target.unique())]:
            subset = delta if target is None else delta[delta.index.get_level_values("target") == target]
            for model in ["pooled", *sorted(table.model.unique())]:
                models = ("A", "C") if model == "pooled" else (model,)
                means, boot, counts = [], [], []
                for m in models:
                    within = subset[subset.index.get_level_values("model") == m]
                    by_seed = within.groupby(level="seed").mean().reindex(SEEDS).to_numpy(float)
                    valid = np.isfinite(by_seed)
                    counts.append(int(valid.sum()))
                    means.append(by_seed[valid].mean() if valid.any() else np.nan)
                    draws = by_seed[samples]
                    n = np.isfinite(draws).sum(axis=1)
                    boot.append(np.divide(np.nansum(draws, axis=1), n,
                                          out=np.full(DRAWS, np.nan), where=n > 0))
                defined = np.isfinite(boot).all(axis=0)
                if model == "pooled" and not (complete_extra if comparator in EXTRA_METHODS else complete):
                    defined[:] = False
                    means = [np.nan] * len(models)
                values = np.asarray(boot)[:, defined].mean(axis=0)
                lo, hi = np.percentile(values, [2.5, 97.5]) if len(values) else (np.nan, np.nan)
                pooled = target is None and model == "pooled"
                primary = pooled and hypothesis in ("H1", "H2")
                rows.append(dict(hypothesis=hypothesis if pooled else "secondary",
                                 comparator=comparator, model=model, target=target or "all",
                                 difference_pp=np.mean(means), lower_95=lo, upper_95=hi,
                                 success=(bool(lo > 0) if primary and np.isfinite(lo) else None),
                                 defined_seeds="/".join(map(str, counts)),
                                 matched=int(subset[subset.index.get_level_values("model").isin(models)].count()),
                                 draws=DRAWS, undefined=DRAWS-len(values)))
    return pd.DataFrame(rows)


def reports(table, complete=False, complete_extra=False):
    rates = table.pivot(index=KEY, columns="method", values="intact_pct").reindex(columns=METHODS)
    frame = table.join(pd.DataFrame({"ceiling_pct": rates.max(axis=1),
                                     "plain_pct": rates[PLAIN],
                                     "original_ceiling_pct": rates[list(BASE_METHODS)].max(axis=1)}), on=KEY)
    denom = frame.ceiling_pct-frame.plain_pct
    frame["gap_closed"] = (frame.intact_pct-frame.plain_pct)/denom.where(denom >= 5)
    original_denom = frame.original_ceiling_pct-frame.plain_pct
    frame["original_gap_closed"] = (frame.intact_pct-frame.plain_pct)/original_denom.where(original_denom >= 5)
    frame["gap_status"] = np.select([denom.isna(), denom.lt(5), frame.intact_pct.isna()],
                                   ["missing_bound", "below_5pp", "missing_fit"], "defined")
    frame["fallback"] = frame.status.eq("fallback")
    frame["failed"] = ~frame.status.isin(["ok", "fallback"])
    failures = frame.loc[frame.status.ne("ok") | frame.warning.fillna("").ne("") |
                         frame.eval_diverged.gt(0)]
    summary = frame.groupby(["model", "method"], as_index=False).agg(
        mean_intact_pct=("intact_pct", "mean"), fits=("method", "size"),
        scored=("intact_pct", "count"), fallback=("fallback", "sum"),
        failed=("failed", "sum"), mean_gap_closed=("gap_closed", "mean"),
        gap_defined=("gap_closed", "count"), burst_rejections=("burst_rejections", "sum"),
        collapse_rejections=("collapse_rejections", "sum"),
        invalid_candidates=("invalid_candidates", "sum"), eval_diverged=("eval_diverged", "sum"),
        fit_seconds=("fit_seconds","sum"), forward_evals=("forward_evals","sum"),
        backward_evals=("backward_evals","sum"), reused_forward_evals=("reused_forward_evals","sum"),
        reused_backward_evals=("reused_backward_evals","sum"), reused_fit_seconds=("reused_fit_seconds","sum"))
    return dict(per_seed=frame, failures=failures, summary=summary, stats=statistics(frame, complete, complete_extra))
