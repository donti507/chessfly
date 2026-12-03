"""Train the 10 Addendum B fits and evaluate their own-wiring gate.

From new_study/, run `python code/integration_addendum_b.py`. The command
loads an existing checkpoint for each fit automatically. Keep the
addB_checkpoints directory to resume on the same or a new worker. Each .pt
file stores the latest training state and the best validation checkpoint.
The learning-curve CSV is updated from durable checkpoints. The gate CSV is
written once all ten fit outcomes are available.
"""

import argparse
import hashlib
import multiprocessing as mp
import os
import subprocess
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from integration_pilot import (
    CLIP_NORM, LEARNING_RATE, STUDY_DIR, TRAIN_HORIZON, angle,
    cosine_learning_rate, evaluate, init_params, load_network, make_trials,
    run, wrapped_error,
)


WIRINGS = ("mcns", "hemibrain", "fafb", "fafb_buhmann", "banc")
SEEDS = (0, 1)
FITS = tuple((wiring, seed) for wiring in WIRINGS for seed in SEEDS)
# Preserve both original pilot streams, then add a separate stream per wiring.
SAMPLER_ORDER = ("mcns", "fafb", "hemibrain", "fafb_buhmann", "banc")
GAIN_MIN = 0.90
FLATNESS_MAX = 0.05
REQUIRED_QUALIFYING = 8


@dataclass(frozen=True)
class Schedule:
    updates: int = 60000
    checkpoint_every: int = 2000
    curve_every: int = 1000
    validate_every: int = 250
    flatness_window: int = 10000
    batch_size: int = 128
    train_trials: int = 1000
    validation_trials: int = 500
    test_trials: int = 2000


PROTOCOL = Schedule()


def atomic_write(path, write, mode):
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def exclusive_run(directory):
    # The OS releases this lock if the coordinator dies. The file can remain.
    with (directory / "coordinator.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another Addendum B coordinator is using {directory}") from error
        yield


def network_fingerprint(directory, wiring):
    digest = hashlib.sha256()
    for name in ("subnetwork_adjacency.npz", "subnetwork_neurons.csv", "subnetwork_nt.csv"):
        digest.update((directory / wiring / name).read_bytes())
    return digest.hexdigest()


def checkpoint_path(directory, wiring, seed):
    return directory / f"{wiring}_s{seed}.pt"


def load_checkpoint(path, identity):
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["identity"] != identity:
        raise ValueError(f"{path} belongs to different inputs or training settings")
    return checkpoint


def identity_for(directory, wiring, seed, schedule):
    return dict(wiring=wiring, seed=seed, input_hash=network_fingerprint(directory, wiring),
                schedule=asdict(schedule))


def fit_gate(wiring, seed, state, model, schedule, device, side_column):
    best_error = state["best_error"]
    previous = state["flatness_start_error"]
    improvement = np.nan
    error, gain = np.nan, np.nan
    if state["best_params"] is not None:
        test = make_trials(schedule.test_trials, TRAIN_HORIZON, 1001, device)
        params = {name: tensor.to(device) for name, tensor in state["best_params"].items()}
        error, gain = evaluate(test, model, params)
        if np.isfinite(previous):
            improvement = (previous - best_error) / previous if previous > 0 else 0.0
    flat = bool(np.isfinite(improvement) and improvement < FLATNESS_MAX)
    qualifies = bool(np.isfinite(gain) and gain >= GAIN_MIN and flat)
    return dict(
        wiring=wiring, seed=seed, updates=schedule.updates, pen_side_column=side_column,
        best_update=state["best_update"], best_validation_ou_error_deg=best_error,
        held_out_ou_error80_deg=float(error), integration_gain=float(gain),
        flatness_start_update=schedule.updates - schedule.flatness_window,
        flatness_start_best_error_deg=previous, running_best_relative_improvement=float(improvement),
        flat="yes" if flat else "no", qualifies="yes" if qualifies else "no",
    )


def train_fit(wiring, seed, networks, checkpoint_dir, device_name, schedule=PROTOCOL):
    torch.set_num_threads(1)
    device = torch.device(device_name)
    identity = identity_for(networks, wiring, seed, schedule)
    path = checkpoint_path(checkpoint_dir, wiring, seed)
    state = load_checkpoint(path, identity)
    if state and state["gate"] is not None:
        return
    model, _, side_column = load_network(networks, wiring, device)
    weights, _, _, epg, _, _ = model
    train = make_trials(schedule.train_trials, TRAIN_HORIZON, 11000 + 100 * seed, device)
    targets = train.target()
    targets_xy = torch.stack((targets.cos(), targets.sin()), dim=-1)
    val = make_trials(schedule.validation_trials, TRAIN_HORIZON, 999, device)
    val_target = val.target()
    rng = torch.Generator().manual_seed(1000 * SAMPLER_ORDER.index(wiring) + seed)
    params = init_params(weights.shape[0], int(epg.sum().item()), seed, device)
    optimizer = torch.optim.Adam(params.values(), lr=LEARNING_RATE)
    if state is None:
        state = dict(identity=identity, update=0, best_params=None, best_update=None, best_error=float("inf"),
                     flatness_start_error=float("inf"), curve=[], gate=None)
    else:
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(state["params"][name])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
    print(f"Addendum B {wiring} seed {seed}: begin at update {state['update'] + 1} on {device}", flush=True)

    def persist(update):
        state.update(update=update, params={name: param.detach().cpu() for name, param in params.items()},
                     optimizer=optimizer.state_dict(), rng=rng.get_state())
        atomic_write(path, lambda handle: torch.save(state, handle), "wb")

    flatness_start = schedule.updates - schedule.flatness_window
    for update in range(state["update"] + 1, schedule.updates + 1):
        lr = cosine_learning_rate(update, schedule.updates)
        optimizer.param_groups[0]["lr"] = lr
        indices = torch.randint(schedule.train_trials, (schedule.batch_size,), generator=rng).to(device)
        prediction = run(train[indices], model, params)
        loss = (prediction - targets_xy[indices]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), max_norm=CLIP_NORM)
        optimizer.step()
        if update % schedule.validate_every == 0 or update in (flatness_start, schedule.updates):
            with torch.no_grad():
                error = wrapped_error(angle(run(val, model, params)), val_target).item()
            if np.isfinite(error) and error < state["best_error"]:
                state.update(best_error=error, best_update=update,
                             best_params={name: param.detach().cpu().clone() for name, param in params.items()})
        if update == flatness_start:
            state["flatness_start_error"] = state["best_error"]
        if update % schedule.curve_every == 0 or update in (flatness_start, schedule.updates):
            error, gain = evaluate(val, model, params)
            state["curve"].append(dict(
                wiring=wiring, seed=seed, update=update, split="validation", horizon_steps=TRAIN_HORIZON,
                ou_error_deg=float(error), integration_gain=float(gain), learning_rate=lr,
                running_best_ou_error_deg=state["best_error"], best_update=state["best_update"],
            ))
        if update % schedule.checkpoint_every == 0 or update == schedule.updates:
            persist(update)
            print(f"Addendum B {wiring} seed {seed}: saved update {update}/{schedule.updates}, "
                  f"best validation error {state['best_error']:.3f}°", flush=True)
    state["gate"] = fit_gate(wiring, seed, state, model, schedule, device, side_column)
    persist(schedule.updates)
    print(f"Addendum B {wiring} seed {seed}: gain {state['gate']['integration_gain']:.4f}, "
          f"flat {state['gate']['flat']}, qualifies {state['gate']['qualifies']}", flush=True)


def cpu_count():
    # GNU nproc honors OpenMP limits. Count the available cores separately
    # from the single-thread setting used inside each training worker.
    count_env = {key: value for key, value in os.environ.items()
                 if key not in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT")}
    try:
        return int(subprocess.check_output(["nproc"], env=count_env, text=True).strip())
    except (OSError, ValueError, subprocess.CalledProcessError):
        return os.cpu_count() or 1


def read_states(checkpoint_dir, identities):
    return {key: load_checkpoint(checkpoint_path(checkpoint_dir, *key), identity)
            for key, identity in identities.items()}


def publish_curve(states, output_dir):
    rows = [row for state in states.values() if state is not None for row in state["curve"]]
    if rows:
        table = pd.DataFrame(rows)
        atomic_write(output_dir / "addB_learning_curve.csv", lambda handle: table.to_csv(handle, index=False), "w")


def publish_gate(states, output_dir):
    if set(states) != set(FITS) or any(state is None or state["gate"] is None for state in states.values()):
        raise RuntimeError("The Addendum B gate requires all ten completed fits")
    table = pd.DataFrame([states[key]["gate"] for key in FITS])
    qualified = table.qualifies.eq("yes")
    count = int(qualified.sum())
    all_wirings = table.loc[qualified, "wiring"].nunique() == len(WIRINGS)
    table["n_qualifying_fits"] = count
    table["gate_pass"] = "yes" if count >= REQUIRED_QUALIFYING and all_wirings else "no"
    atomic_write(output_dir / "addB_gate.csv", lambda handle: table.to_csv(handle, index=False), "w")
    print(table[["wiring", "seed", "held_out_ou_error80_deg", "integration_gain",
                 "running_best_relative_improvement", "flat", "qualifies", "gate_pass"]].to_string(index=False), flush=True)
    print(f"Addendum B gate: {table.gate_pass.iat[0]} ({count}/10 qualify; qualifying fit on every wiring: {all_wirings})",
          flush=True)


def run_pending(identities, networks, checkpoint_dir, output_dir, device, workers, schedule=PROTOCOL):
    for attempt in range(2):
        states = read_states(checkpoint_dir, identities)
        unfinished = [key for key, state in states.items() if state is None or state["gate"] is None]
        publish_curve(states, output_dir)
        if not unfinished:
            return states
        try:
            with ProcessPoolExecutor(max_workers=min(workers, len(unfinished)), mp_context=mp.get_context("spawn")) as pool:
                pending = {pool.submit(train_fit, *key, networks, checkpoint_dir, device, schedule)
                           for key in unfinished}
                while pending:
                    finished, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                    for job in finished:
                        job.result()
                    publish_curve(read_states(checkpoint_dir, identities), output_dir)
            return read_states(checkpoint_dir, identities)
        except BrokenProcessPool:
            if attempt:
                raise
            print("A training worker stopped. Resuming unfinished fits from durable checkpoints.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=STUDY_DIR / "networks", help="Network data directory.")
    parser.add_argument("--out-dir", type=Path, default=STUDY_DIR / "results_v3", help="CSV output directory.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Defaults to addB_checkpoints inside the output directory.")
    parser.add_argument("--device", default="auto", help="Auto uses CUDA when available, otherwise CPU.")
    args = parser.parse_args()
    cores = cpu_count()
    workers = min(max(1, cores - 1), len(FITS))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir = args.checkpoint_dir or (args.out_dir / "addB_checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    identities = {key: identity_for(args.dir, *key, PROTOCOL) for key in FITS}
    print(f"Addendum B: nproc={cores}, {workers} worker processes, device={device}", flush=True)
    with exclusive_run(checkpoint_dir):
        states = run_pending(identities, args.dir, checkpoint_dir, args.out_dir, device, workers)
        publish_gate(states, args.out_dir)


if __name__ == "__main__":
    main()
