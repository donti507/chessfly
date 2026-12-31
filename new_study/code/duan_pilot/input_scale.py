"""Exploratory normalized wiring inputs. No fitted parameters required."""
import numpy as np
import pandas as pd


def aggregate(matrix, types, order):
    """Mean total input per receiver, rows post and columns pre."""
    membership = np.asarray(types)[:, None] == np.asarray(order)[None, :]
    if not membership.any(axis=0).all() or not membership.any(axis=1).all():
        raise ValueError("Incompatible type sets")
    return (membership.T.astype(float) @ matrix @ membership) / membership.sum(0)[:, None]


def relative_distance(source, target):
    scale = np.linalg.norm(source)
    return np.linalg.norm(target - source) / scale if scale else np.nan


def input_scale(nets, order):
    rows = []
    for fly, net in nets.items():
        C = np.asarray(net["C"], dtype=float)
        types = net["types"]
        if set(types) != set(order) or not np.isfinite(C).all():
            raise ValueError(f"{fly}: missing type or invalid normalized counts")
        for post in order:
            receivers = C[types == post]
            for pre in order:
                x = receivers[:, types == pre].sum(axis=1)
                rows.append(dict(fly=fly, pre_type=pre, post_type=post,
                                 n_post=len(x), mean_input=x.mean(), median_input=np.median(x)))
        x = C.sum(axis=1)
        rows.append(dict(fly=fly, pre_type="ALL", post_type="ALL",
                         n_post=len(x), mean_input=x.mean(), median_input=np.median(x)))
    frame = pd.DataFrame(rows)
    keys = ["pre_type", "post_type"]
    hb = frame.loc[frame.fly.eq("hemibrain")].set_index(keys)
    for stat in ("mean", "median"):
        name = stat + "_input"
        base = hb[name].reindex(frame.set_index(keys).index).to_numpy()
        frame[stat + "_ratio_to_hemibrain"] = frame[name] / np.where(base == 0, np.nan, base)
    frame.insert(0, "analysis", "exploratory")
    return frame
