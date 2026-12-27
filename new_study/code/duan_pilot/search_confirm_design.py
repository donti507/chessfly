"""Fixed protocol and backend-independent candidate selection."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

LABEL = "HTTA-search confirmation, design fixed before results"
PARTS = {"CF_A": "A", "CF_C": "C"}
SEEDS = tuple(range(20, 30))
PLAIN, CORAL, STABLE, SEARCH, ORACLE = (
    "no_refit", "CORAL-type", "HTTA-6-meanstd-stable", "HTTA-search", "Oracle-5")
METHODS = (PLAIN, CORAL, STABLE, SEARCH, ORACLE)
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
            results[i+1] = selection.result()
    return results


def statistics(table, complete=False):
    """Joint whole-seed resampling; each model receives equal weight."""
    samples = np.random.default_rng(RANDOM_STATE).integers(0, len(SEEDS), (DRAWS, len(SEEDS)))
    rates = table.pivot(index=KEY, columns="method", values="intact_pct")
    rows = []
    for comparator, hypothesis in ((PLAIN, "H1"), (STABLE, "H2"), (CORAL, "secondary")):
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
                if model == "pooled" and not complete:
                    defined[:] = False
                    means = [np.nan] * len(models)
                values = np.asarray(boot)[:, defined].mean(axis=0)
                lo, hi = np.percentile(values, [2.5, 97.5]) if len(values) else (np.nan, np.nan)
                primary = target is None and model == "pooled" and hypothesis != "secondary"
                rows.append(dict(hypothesis=hypothesis if primary else "secondary",
                                 comparator=comparator, model=model, target=target or "all",
                                 difference_pp=np.mean(means), lower_95=lo, upper_95=hi,
                                 success=(bool(lo > 0) if primary and np.isfinite(lo) else None),
                                 defined_seeds="/".join(map(str, counts)),
                                 matched=int(subset[subset.index.get_level_values("model").isin(models)].count()),
                                 draws=DRAWS, undefined=DRAWS-len(values)))
    return pd.DataFrame(rows)


def reports(table, complete=False):
    rates = table.pivot(index=KEY, columns="method", values="intact_pct")
    frame = table.join(pd.DataFrame({"ceiling_pct": rates.max(axis=1),
                                     "plain_pct": rates[PLAIN]}), on=KEY)
    denom = frame.ceiling_pct-frame.plain_pct
    frame["gap_closed"] = (frame.intact_pct-frame.plain_pct)/denom.where(denom >= 5)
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
        invalid_candidates=("invalid_candidates", "sum"), eval_diverged=("eval_diverged", "sum"))
    return dict(per_seed=frame, failures=failures, summary=summary, stats=statistics(frame, complete))
