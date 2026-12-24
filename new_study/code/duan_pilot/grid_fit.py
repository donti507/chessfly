"""Exploratory CPU fits. This module has no swap evaluation or selection inputs."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

from dataclasses import asdict
from functools import partial
from pathlib import Path
import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import grid, pilot, scoring
from x1_bumploss_types import LONG_STEPS

CUES = np.linspace(-np.pi, np.pi, grid.HEADINGS, endpoint=False)


def save_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.assign(analysis=frame.get("run_label", grid.LABEL)).to_csv(tmp, index=False)
    tmp.replace(path)


def save_npz(path, **values):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, analysis=values.get("run_label", grid.LABEL), **values)
    tmp.replace(path)


def configured(hb, setting):
    return dict(hb, model=setting.model, cap=setting.cap, temperature=setting.temperature,
                relative_floor=setting.relative_floor, bias_init=setting.bias)


def make_update(net, *, objective=None):
    # Compile once per setting per worker, then reuse for all seeds.
    if objective is None:
        def objective(p, cues):
            return pilot.loss(p, net, cues)
    vg = jax.value_and_grad(objective)

    @jax.jit
    def update(p, state, cues, lr, step):
        loss, grad = vg(p, cues)
        ok = pilot.finite_tree((loss, grad))
        grad = jax.tree.map(lambda x: jnp.clip(x, -1, 1), grad)
        p, state = pilot.adam(p, grad, state, lr, step)
        return p, state, ok
    return update


def train(setting, net, seed, update, folder):
    checkpoint = folder / "progress.npz"
    p = pilot.init_params(jax.random.PRNGKey(seed), net)
    state = tuple(jax.tree.map(jnp.zeros_like, p) for _ in range(2))
    start = 0
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as data:
            start = int(data["step"])
            def restore(prefix):
                return {k: jnp.asarray(data[prefix+k]) for k in p}
            state = restore("m_"), restore("v_")
            p = restore("p_")
    cues = np.random.default_rng(seed).uniform(-np.pi, np.pi, (setting.steps, 16))
    for t in range(start+1, setting.steps+1):
        p, state, ok = update(p, state, jnp.asarray(cues[t-1]),
                              setting.lr * .1 ** (t / setting.steps), t)
        if not bool(ok):
            raise pilot.TrainingFailure(f"non-finite loss or gradient at step {t}")
        if t % 250 == 0:
            flat = {prefix+k: value for prefix, tree in zip(("p_", "m_", "v_"), (p, *state))
                    for k, value in tree.items()}
            save_npz(checkpoint, step=t, **flat)
    if not bool(pilot.finite_tree((p, pilot.weights(p, net), pilot.DT / jnp.exp(p["ltau"])))):
        raise pilot.TrainingFailure("non-finite final parameters")
    return p


@partial(jax.jit, static_argnames=("model", "soft", "full"))
def trace(W, tid, epg, angles, params, cues, cap, temperature, *, model, soft, full):
    net = dict(fixed_W=W, model=model, tid=tid, epg=epg, ang=angles, N=W.shape[0],
               cap=cap, temperature=temperature if soft else None)
    return pilot.run(params, net, cues, t_hold=grid.SETTLE + LONG_STEPS,
                     trace="states" if full else True)


def measure(setting, net, params, W, check=None, full=False):
    mirror = check is not None and check["mirrored"]
    cues = CUES if check is None else (CUES-check["rotation_rad"]) * (-1 if mirror else 1)
    result = trace(W, net["tid"], net["epg"], net["ang"], params, jnp.asarray(cues),
                   setting.cap, setting.temperature, model=setting.model,
                   soft=setting.temperature is not None, full=full)
    index = pilot.T_CUE - 1
    settled = None
    if full:
        x = np.asarray(result)[index:]
        settled = x[grid.SETTLE]
        states, finite = x[:, :, np.asarray(net["epg"])], np.isfinite(x).all(axis=2)
    else:
        states, finite = (np.asarray(v)[index:] for v in result)
    items = scoring.measure(states, net["angles"], finite, mirror, settle=grid.SETTLE)
    return items, settled


def fit_one(setting, net, seed, update, folder):
    folder.mkdir(exist_ok=True, parents=True)
    done = folder / "fit.csv"
    if done.exists():
        return
    row = dict(model=setting.model, setting=setting.name, seed=seed, starts=0,
               excluded=None, status="training_failed", reason="")
    try:
        p = train(setting, net, seed, update, folder)
    except pilot.TrainingFailure as exc:
        row["reason"] = str(exc)
    else:
        controls, states = measure(setting, net, p, pilot.weights(p, net), full=True)
        scores = [scoring.score(c, c) for c in controls]
        rows = [dict(seed=seed, start=i, **metrics) for i, metrics in enumerate(scores)]
        save_csv(pd.DataFrame(rows), folder / "own.csv")
        save_npz(folder / "snapshot.npz", params_json=json.dumps(asdict(setting)),
                 seed=seed, model=setting.model, settle=grid.SETTLE, states=states,
                 cue_rad=CUES, **p)
        row.update(starts=len(scores), excluded=sum(r["excluded_control"] for r in scores),
                   status="completed")
    save_csv(pd.DataFrame([row]), done)
    (folder / "progress.npz").unlink(missing_ok=True)
    print(grid.LABEL, setting.name, seed, row["status"], row["excluded"], flush=True)


def restore_fit(folder):
    with np.load(Path(folder) / "snapshot.npz", allow_pickle=False) as data:
        return {k: jnp.asarray(data[k]) for k in ("b", "ltau", "lw0", "Z", "g") if k in data}
