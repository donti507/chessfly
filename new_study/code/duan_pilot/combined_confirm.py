"""Shared candidate evaluation and frozen combined-objective selection."""
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import (duan_baseline as duan, search_confirm_design as c,
               confirm_design as d, tta_baselines as b, grid, pilot)

LABEL = "Combined-objective confirmation, design fixed before results"
SEEDS = tuple(range(30,40))
RANK, MEAN, TOP = "Combined-rank", "Combined-top5-mean", "HTTA-top10-Duan"
METHODS = (c.PLAIN,c.SEARCH,duan.SEARCH,RANK,MEAN,TOP)
GAINS = [f"gain_{i}" for i in range(6)]
PARTS = {"CB_A":"A","CB_C":"C","ORC_A":"A","ORC_C":"C"}
CONTRASTS = [(RANK,duan.SEARCH,"H4"),(RANK,c.SEARCH,"H5"),(RANK,c.PLAIN,None),
             *((m,k,None) for m in (MEAN,TOP) for k in (c.SEARCH,duan.SEARCH))]


@partial(jax.jit, static_argnames=("model",))
def both_losses(gain, params, arrays, cues, reference, C, model, m0):
    W = b.h.apply_gains(arrays["fixed_W"], arrays["tid"], gain)
    net = b.h.network(dict(arrays,fixed_W=W),model)
    states = pilot.run(params,net,cues,t_hold=grid.SETTLE+b.h.LONG_STEPS,trace="states")
    stats = b.h.activity_stats(states,net["tid"],True,reference[1]<b.h.MIN_SETPOINT)
    htta = b.h.relative_loss(stats,reference,True)
    stability,anchor,entropy,l1,l2 = duan.loss_terms(
        states[pilot.T_CUE-1:],gain,net["tid"],net["epg"],net["ang"],C)
    return htta, stability+anchor+entropy+duan.REG_WEIGHT*(l1+l2), b.guard(states,net["epg"],m0)


def rank_table(table):
    table = table.copy()
    guard = table.finite & ~table.burst & ~table.collapsed
    table["htta_eligible"] = guard & np.isfinite(table.htta_loss)
    table["duan_eligible"] = guard & np.isfinite(table.duan_loss)
    table["eligible"] = table.htta_eligible & table.duan_eligible
    for name in ("htta","duan"):
        ordered = table.loc[table.eligible].sort_values([name+"_loss","candidate"])
        table[name+"_rank"] = np.nan
        table.loc[ordered.index,name+"_rank"] = np.arange(1,len(ordered)+1)
    table["rank_sum"] = table.htta_rank + table.duan_rank
    return table


def score_table(starts, score, counts, htta_available=True, duan_available=True):
    rows = []
    for i,gain in enumerate(starts):
        counts["forward_evals"] += 1
        error = ""
        try:
            htta,other,flags = score(jnp.asarray(gain))
            finite,burst,collapse = map(bool,flags)
            htta,other = float(htta),float(other)
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            htta,other = np.nan,np.nan
            finite,burst,collapse = False,False,False
            error = f"{type(exc).__name__}: {exc}"
        rows.append(dict(candidate=i,htta_loss=htta if htta_available else np.nan,
                         duan_loss=other if duan_available else np.nan,attempted=True,error=error,
                         finite=finite,burst=burst,collapsed=collapse,**dict(zip(GAINS,gain))))
    return rank_table(pd.DataFrame(rows))


def select(table, mean_guard):
    """No held-out metrics accepted; guard callback uses adaptation trace only."""
    ranked = table.loc[table.eligible].sort_values(["rank_sum","htta_rank","candidate"])
    result = {c.PLAIN:(np.zeros(6),dict(status="ok",selected=-1,warning=""))}
    for method,loss in ((c.SEARCH,"htta_loss"),(duan.SEARCH,"duan_loss")):
        s = c.Selection()
        for row in table.sort_values("candidate").itertuples(index=False):
            s.consider(row.candidate,[getattr(row,k) for k in GAINS],getattr(row,loss),
                       row.finite,row.burst,row.collapsed)
        result[method] = s.result()

    def pick(rows):
        if rows.empty:
            return np.zeros(6),dict(status="fallback",selected=-1,warning="no jointly eligible candidate")
        row = rows.iloc[0]
        return row[GAINS].to_numpy(float),dict(status="ok",selected=int(row.candidate),warning="")

    result[RANK] = pick(ranked)
    result[TOP] = pick(ranked.sort_values("htta_rank").head(10).sort_values(["duan_loss","candidate"]))
    gain,meta = result[RANK]
    if ranked.empty:
        result[MEAN] = gain,dict(meta)
    else:
        top = ranked.head(5)
        average = top[GAINS].to_numpy(float).mean(axis=0)
        finite,burst,collapse = map(bool,mean_guard(average))
        details = dict(mean_candidates=top.candidate.astype(int).tolist(),
                       mean_finite=finite,mean_burst=burst,mean_collapsed=collapse)
        if finite and not burst and not collapse:
            result[MEAN] = average,dict(status="ok",selected=-1,warning="",**details)
        else:
            result[MEAN] = gain,dict(meta,status="fallback",warning="mean failed guard; used Combined-rank",**details)
    return result


def expected(methods=METHODS):
    return {(model,s,t,m) for model in "AC" for s in SEEDS for t in d.TARGETS for m in methods}


def statistics(table):
    rows = []
    keys = set(table[[*c.KEY,"method"]].itertuples(index=False,name=None))
    complete = expected() <= keys
    frame = table.copy()
    frame.loc[~frame.status.isin(["ok","fallback"]),"intact_pct"] = np.nan
    rates = frame.pivot(index=c.KEY,columns="method",values="intact_pct").reindex(columns=METHODS)
    samples = np.random.default_rng(c.RANDOM_STATE).integers(0,len(SEEDS),(c.DRAWS,len(SEEDS)))
    for method,comparator,hyp in CONTRASTS:
        delta = rates[method]-rates[comparator]
        for model in ("pooled","A","C"):
            models = tuple("AC") if model=="pooled" else (model,)
            means,boots,missing,counts = [],[],[],[]
            for m in models:
                sub = delta[delta.index.get_level_values("model")==m]
                values = sub.groupby(level="seed").mean().reindex(SEEDS).to_numpy(float)
                valid = np.isfinite(values)
                counts.append(int(valid.sum()))
                missing.append(",".join(str(s) for s,v in zip(SEEDS,valid) if not v))
                means.append(values[valid].mean() if valid.any() else np.nan)
                draws = values[samples]
                n = np.isfinite(draws).sum(axis=1)
                boots.append(np.divide(np.nansum(draws,axis=1),n,out=np.full(c.DRAWS,np.nan),where=n>0))
            defined = np.isfinite(boots).all(axis=0)
            if model=="pooled" and not complete:
                defined[:] = False
                means = [np.nan]*len(models)
            dist = np.asarray(boots)[:,defined].mean(axis=0)
            lo,hi = np.percentile(dist,[2.5,97.5]) if len(dist) else (np.nan,np.nan)
            primary = hyp if model=="pooled" else None
            rows.append(dict(method=method,comparator=comparator,model=model,hypothesis=primary or "secondary",
                             difference_pp=np.mean(means),lower_95=lo,upper_95=hi,
                             success=bool(lo>0) if primary and np.isfinite(lo) else None,
                             defined_seeds="/".join(map(str,counts)),missing_seeds="/".join(missing),
                             matched=int(delta[delta.index.get_level_values("model").isin(models)].count()),
                             draws=c.DRAWS,undefined=c.DRAWS-len(dist),complete=complete))
    return pd.DataFrame(rows)
