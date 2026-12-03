"""PILOT (exploratory, not confirmatory): angular velocity integration on own wiring.

From new_study/, run `unzip -oq networks/hd_networks_all.zip` if data are missing.
Run `python code/integration_pilot.py --smoke` for one wiring and 200 updates.
Run `python code/integration_pilot.py` for both wirings and both seeds.
Run `python code/integration_pilot.py --updates 20000 --out pilot2` for Pilot 2.
Run `python code/integration_pilot.py --updates 40000 --out pilot3` for Pilot 3.
Pilot 3 decays the learning rate to 10% and reports held-out metrics from
the checkpoint with the lowest 80-step validation OU error. Flatness uses
the relative improvement in that running minimum over the last 8,000 updates.
Earlier pilots use the last update for the gate and a 4,000-update window.

The local mcns and published FlyWire v783 side annotations identify soma side,
used here as a proxy for the side of the protocerebral-bridge PEN glomerulus.
When available, explicit bridge-side or glomerulus annotations take precedence.
"""

import argparse
import csv
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


STUDY_DIR = Path(__file__).resolve().parents[1]
WIRINGS = ("mcns", "fafb")
SEEDS = (0, 1)
CUE_STEPS = 5
TRAIN_HORIZON = 80
TEST_HORIZONS = (80, 200)
CONSTANT_SPEEDS = (-0.05, -0.02, 0.02, 0.05)
OU_SD = 0.05
OU_TAU = 10
MICRO_STEPS = 2
ALPHA = 0.5
LEARNING_RATE = 1e-3
CLIP_NORM = 1.0
CURVE_INTERVAL = 1000
FLAT_WINDOW = 4000
PILOT3_FLAT_WINDOW = 8000
PILOT3_MIN_LR_FRACTION = 0.1
FLAT_THRESHOLD = 0.05
GAIN_THRESHOLD = 0.9
SIDE_VALUES = {"left": 1, "l": 1, "right": -1, "r": -1}
GLOMERULUS = re.compile(r"(?<![A-Z])([LR])\s*[1-9](?![0-9])", re.IGNORECASE)

# Exact root_id matches to the archived fafb PEN rows, which lack side fields.
# FlyWire v783 annotations, Supplemental_file1_neuron_annotations.tsv, `side`:
# https://github.com/flyconnectome/flywire_annotations/blob/a83b2776d60d5764cef36b927f5f9679c16c47a2/supplemental_files/Supplemental_file1_neuron_annotations.tsv
FAFB_PEN_BY_SIDE = {
    "left": (
        720575940605639858, 720575940608918830, 720575940615177099,
        720575940617828731, 720575940621074835, 720575940622265894,
        720575940622772137, 720575940622913260, 720575940624453680,
        720575940624879678, 720575940625021796, 720575940625407107,
        720575940626194428, 720575940626469909, 720575940628866809,
        720575940631372369, 720575940636242778, 720575940638055869,
        720575940638832512, 720575940642855328, 720575940643558692,
    ),
    "right": (
        720575940603823462, 720575940606123954, 720575940610249426,
        720575940610502851, 720575940612763158, 720575940612920466,
        720575940616459333, 720575940619476126, 720575940623388237,
        720575940624594726, 720575940625415813, 720575940626306321,
        720575940626407820, 720575940627653114, 720575940628557178,
        720575940630666404, 720575940632736703, 720575940633538724,
        720575940637644659, 720575940638847104, 720575940658472065,
    ),
}


def parse_side(value):
    value = str(value).strip().lower()
    if value in SIDE_VALUES:
        return SIDE_VALUES[value]
    sides = {match.lower() for match in GLOMERULUS.findall(value)}
    return SIDE_VALUES[sides.pop()] if len(sides) == 1 else 0


def pen_sides(name, meta, pen):
    columns = {re.sub(r"\W+", "_", col.strip().lower()): col for col in meta.columns}
    candidates = ["pb_side", "bridge_side", "pb_hemisphere", "pb_glomerulus", "glomerulus"]
    candidates.extend(key for key in columns if "glomerul" in key and key not in candidates)
    candidates.extend(("side", "hemisphere", "soma_side", "instance", "type"))
    for key in candidates:
        if key in columns:
            column = columns[key]
            labels = meta.loc[pen, column].map(parse_side).to_numpy()
            if set(labels) == {-1, 1}:
                return labels, column

    # Both detector versions use the same FlyWire v783 root IDs.
    if name in ("fafb", "fafb_buhmann"):
        by_id = {root: SIDE_VALUES[side] for side, roots in FAFB_PEN_BY_SIDE.items() for root in roots}
        labels = meta.loc[pen, "bodyId"].map(by_id)
        if not labels.isna().any() and set(labels) == {-1, 1}:
            return labels.to_numpy(), "FlyWire v783 side (joined by root_id/bodyId)"
    raise ValueError(f"PILOT {name}: cannot assign every PEN to a side using {list(meta.columns)}")


def load_network(directory, name, device):
    path = directory / name
    counts = sp.load_npz(path / "subnetwork_adjacency.npz").toarray().astype(np.float64)
    meta = pd.read_csv(path / "subnetwork_neurons.csv")
    sign = pd.read_csv(path / "subnetwork_nt.csv").sort_values("index")["sign"].to_numpy(dtype=np.float64)
    signed = counts * sign[:, None]
    signed *= 0.9 / np.abs(np.linalg.eigvals(signed)).max()
    group = meta["type"].str.extract(r"^(EPG|PEN|PEG|Delta7|ER)")[0]
    er, pen, epg = (group.eq(label).to_numpy() for label in ("ER", "PEN", "EPG"))
    labels, source = pen_sides(name, meta, pen)
    side = np.zeros(len(meta), dtype=np.int8)
    side[pen] = labels
    print(f"PILOT {name}: PEN side column={source}; left={(side == 1).sum()}, right={(side == -1).sum()}")
    tensors = (signed, er, pen, epg, side == 1, side == -1)
    model = tuple(torch.as_tensor(item, dtype=torch.float32, device=device) for item in tensors)
    return model, side, source


@dataclass
class Trials:
    heading: torch.Tensor
    velocity: torch.Tensor

    def target(self):
        cue = self.heading[:, None].expand(-1, CUE_STEPS)
        motion = self.heading[:, None] + torch.cumsum(self.velocity, dim=1)
        return torch.cat((cue, motion), dim=1)

    def __getitem__(self, selection):
        return Trials(self.heading[selection], self.velocity[selection])


def make_trials(n, horizon, seed, device, speed=None):
    rng = np.random.default_rng(seed)
    heading = rng.uniform(-np.pi, np.pi, n)
    if speed is None:
        # Exact discrete OU transition, starting in its stationary distribution.
        decay = np.exp(-1 / OU_TAU)
        innovation_sd = OU_SD * np.sqrt(1 - decay**2)
        velocity = np.empty((n, horizon))
        velocity[:, 0] = rng.normal(0, OU_SD, n)
        innovations = rng.normal(0, innovation_sd, (horizon - 1, n))
        for step, innovation in enumerate(innovations, start=1):
            velocity[:, step] = decay * velocity[:, step - 1] + innovation
    else:
        velocity = np.full((n, horizon), speed)
    return Trials(*(torch.as_tensor(item, dtype=torch.float32, device=device) for item in (heading, velocity)))


def init_params(n, n_epg, seed, device):
    rng = torch.Generator().manual_seed(seed)
    cue = (torch.rand(3, n, generator=rng) * 2 - 1) * 0.577
    cue_bias = (torch.rand(n, generator=rng) * 2 - 1) * 0.577
    torch.rand(n, generator=rng)  # Keep Stage 4d's bias/readout draw order after replacing its velocity weights.
    pen_bias = torch.rand(n, generator=rng) * 2 - 1
    readout = (torch.rand(n, 2, generator=rng) * 2 - 1) / np.sqrt(n_epg)
    params = dict(g_neuron=torch.zeros(n), Wc=cue, bc=cue_bias, bv=pen_bias,
                  R=readout, r=torch.zeros(2), log_velocity_gain=torch.zeros(2))
    return {key: value.to(device).requires_grad_() for key, value in params.items()}


def run(trials, model, params):
    W0, er, pen, epg, left, right = model
    W = W0 * params["g_neuron"].exp()[:, None]
    cue = torch.stack((trials.heading.cos(), trials.heading.sin(), torch.ones_like(trials.heading)), dim=1)
    base = params["bc"] * er + params["bv"] * pen
    u_cue = (cue @ params["Wc"]) * er + base
    left_gain, right_gain = params["log_velocity_gain"].exp()
    velocity_weights = left_gain * left - right_gain * right
    h = W.new_zeros((len(trials.heading), W.shape[0]))
    outputs = []
    for step in range(CUE_STEPS + trials.velocity.shape[1]):
        u = u_cue if step < CUE_STEPS else base + trials.velocity[:, step - CUE_STEPS, None] * velocity_weights
        for _ in range(MICRO_STEPS):
            h = (1 - ALPHA) * h + ALPHA * (h.relu() @ W + u)
        outputs.append((h.relu() * epg) @ params["R"] + params["r"])
    return torch.stack(outputs, dim=1)


def angle(outputs):
    return torch.atan2(outputs[..., 1], outputs[..., 0])


def wrapped_error(decoded, target):
    difference = torch.remainder(decoded[:, CUE_STEPS:] - target[:, CUE_STEPS:] + np.pi, 2 * np.pi) - np.pi
    return torch.rad2deg(difference.abs()).mean()


def cosine_learning_rate(update, updates):
    fraction = (update - 1) / max(1, updates - 1)
    cosine = (1 + math.cos(math.pi * fraction)) / 2
    return LEARNING_RATE * (PILOT3_MIN_LR_FRACTION + (1 - PILOT3_MIN_LR_FRACTION) * cosine)


def train_network(name, seed, model, updates, eval_every, batch, n_train, val, log_curve, pilot3=False):
    W, _, _, epg, _, _ = model
    train = make_trials(n_train, TRAIN_HORIZON, 11000 + 100 * seed, W.device)
    target = train.target()
    targets_xy = torch.stack((target.cos(), target.sin()), dim=-1)
    val_target = val.target()
    params = init_params(W.shape[0], int(epg.sum().item()), seed, W.device)
    optimizer = torch.optim.Adam(params.values(), lr=LEARNING_RATE)
    rng = torch.Generator().manual_seed(1000 * WIRINGS.index(name) + seed)
    best_error = float("inf")
    flatness_errors = {}
    flat_start = updates - (PILOT3_FLAT_WINDOW if pilot3 else FLAT_WINDOW)
    current_lr = LEARNING_RATE
    for update in range(1, updates + 1):
        if pilot3:
            current_lr = cosine_learning_rate(update, updates)
            optimizer.param_groups[0]["lr"] = current_lr
        indices = torch.randint(n_train, (batch,), generator=rng).to(W.device)
        prediction = run(train[indices], model, params)
        loss = (prediction - targets_xy[indices]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), max_norm=CLIP_NORM)
        optimizer.step()
        if update % eval_every == 0 or update == updates or (pilot3 and update == flat_start):
            with torch.no_grad():
                decoded = angle(run(val, model, params))
                error = wrapped_error(decoded, val_target).item()
                if error < best_error:
                    best_error = error
                    best_update = update
                    best_params = {key: value.detach().clone() for key, value in params.items()}
            print(f"PILOT {name} seed {seed}: update {update:4d}/{updates} | val {error:.2f} deg")
        if update % CURVE_INTERVAL == 0 or update in (updates, flat_start):
            curve_error, gain = evaluate(val, model, params)
            flatness_errors[update] = best_error if pilot3 else curve_error
            row = dict(analysis="EXPLORATORY PILOT 3" if pilot3 else "EXPLORATORY PILOT",
                       wiring=name, seed=seed, update=update, split="validation", horizon_steps=TRAIN_HORIZON,
                       ou_error_deg=curve_error, integration_gain=gain)
            details = ""
            if pilot3:
                row.update(learning_rate=current_lr, running_best_ou_error_deg=best_error)
                details = f" | best OU error {best_error:.3f}° | lr {current_lr:.6g}"
            log_curve(row)
            print(f"{row['analysis']} {name} seed {seed}: update {update}/{updates} | "
                  f"80-step OU val error {curve_error:.3f}° | gain {gain:.4f}{details}", flush=True)
    if not np.isfinite(best_error):
        raise RuntimeError(f"PILOT {name} seed {seed}: no finite validation checkpoint")
    previous_error = flatness_errors.get(flat_start)
    final_error = flatness_errors[updates]
    improvement = None
    if previous_error is not None and np.isfinite(previous_error) and np.isfinite(final_error):
        improvement = (previous_error - final_error) / previous_error if previous_error > 0 else (
            0.0 if final_error == 0 else -np.inf
        )
    report_params = best_params if pilot3 else {key: value.detach() for key, value in params.items()}
    return best_params, best_error, best_update, report_params, improvement


@torch.no_grad()
def evaluate(trials, model, params):
    total_error = 0.0
    sum_true = sum_decoded = sum_true_sq = sum_cross = 0.0
    for start in range(0, len(trials.heading), 128):
        batch = trials[start:start + 128]
        decoded = angle(run(batch, model, params))
        total_error += wrapped_error(decoded, batch.target()).item() * len(batch.heading)
        # Unwrap from the last cue sample so rotations across ±pi remain continuous.
        unwrapped = np.unwrap(decoded[:, CUE_STEPS - 1:].cpu().numpy().astype(np.float64), axis=1)
        decoded_rotation = (unwrapped[:, 1:] - unwrapped[:, :1]).ravel()
        true_rotation = np.cumsum(batch.velocity.cpu().numpy(), axis=1, dtype=np.float64).ravel()
        sum_true += true_rotation.sum()
        sum_decoded += decoded_rotation.sum()
        sum_true_sq += np.dot(true_rotation, true_rotation)
        sum_cross += np.dot(true_rotation, decoded_rotation)
    n = trials.velocity.numel()
    # Pooled least-squares slope with an intercept, across trials and post-cue times.
    gain = (sum_cross - sum_true * sum_decoded / n) / (sum_true_sq - sum_true**2 / n)
    return total_error / len(trials.heading), gain


def save_outputs(output_stem, smoke, rows, fits, pilot3=False):
    csv_path = output_stem.with_suffix(".csv")
    params_path = output_stem.with_name(f"{output_stem.name}_params.npz")
    table = pd.DataFrame(rows)
    table.to_csv(csv_path, index=False)
    max_neurons = max(len(fit[2]) for fit in fits)
    neuron_axes = {"g_neuron": 0, "Wc": 1, "bc": 0, "bv": 0, "R": 0, "pen_side": 0}
    arrays = {}
    for key in fits[0][3]:
        values = []
        for _, _, side, params in fits:
            value = params[key]
            if key in neuron_axes:
                pad = [(0, 0)] * value.ndim
                pad[neuron_axes[key]] = (0, max_neurons - len(side))
                value = np.pad(value, pad)
            values.append(value)
        arrays[key] = np.stack(values)
    summary = table.loc[table["sequence"].eq("ou") & table["horizon_steps"].eq(TRAIN_HORIZON)]
    checkpoint_metadata = {}
    if pilot3:
        checkpoint_metadata = dict(best_val_update=summary["best_val_update"].to_numpy(),
                                   best_val_error_deg=summary["best_val_error_deg"].to_numpy())
    np.savez_compressed(
        params_path, **arrays, **checkpoint_metadata,
        analysis="EXPLORATORY PILOT 3" if pilot3 else "PILOT", smoke=smoke,
        wiring=[fit[0] for fit in fits], seed=[fit[1] for fit in fits],
        n_neurons=[len(fit[2]) for fit in fits], velocity_gain_order=["left", "right"],
    )
    print("\nPILOT held-out results (exploratory, not confirmatory)")
    columns = ["wiring", "seed", "sequence", "constant_velocity_rad_per_step", "horizon_steps",
               "mean_wrapped_error_deg", "integration_gain"]
    print(table[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"PILOT saved {csv_path} and {params_path}")
    columns = ["wiring", "seed", "final_ou_error80_deg", "final_ou_integration_gain",
               improvement_column(pilot3), "flat_curve", "meets_pass_rule"]
    if pilot3:
        columns.insert(2, "best_val_update")
    label = "EXPLORATORY PILOT 3" if pilot3 else "EXPLORATORY PILOT"
    print(f"\n{label} final 80-step OU test and validation-curve gate")
    print(summary[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    passing = int(summary["meets_pass_rule"].sum())
    print(f"{label} all fits gain ≥ {GAIN_THRESHOLD:g} and flat curve: "
          f"{'yes' if passing == len(summary) else 'no'} ({passing}/{len(summary)})")


def improvement_column(pilot3):
    return "last_8000_running_best_val_ou_improvement" if pilot3 else "last_4000_val_ou_improvement"


def run_fits(wirings, seeds, device, args, settings, log_curve):
    updates, eval_every, batch, n_train, n_val, n_test = settings
    pilot3 = args.out == "pilot3"
    val = make_trials(n_val, TRAIN_HORIZON, 999, device)
    tests = {}
    for i, horizon in enumerate(TEST_HORIZONS):
        tests[horizon, None] = make_trials(n_test, horizon, 1001 + 2 * i, device)
        for speed in CONSTANT_SPEEDS:
            tests[horizon, speed] = make_trials(n_test, horizon, 2001 + 2 * i, device, speed)

    rows, fits = [], []
    for name in wirings:
        model, side, side_source = load_network(args.dir, name, device)
        for seed in seeds:
            start = time.perf_counter()
            params, val_error, best_update, report_params, improvement = train_network(
                name, seed, model, updates, eval_every, batch, n_train, val, log_curve, pilot3=pilot3,
            )
            results = {key: evaluate(trials, model, params) for key, trials in tests.items()}
            ou80 = TRAIN_HORIZON, None
            final_error, final_gain = results[ou80] if pilot3 else evaluate(tests[ou80], model, report_params)
            flat = improvement < FLAT_THRESHOLD if improvement is not None else None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            print(f"PILOT {name} seed {seed}: {elapsed:.1f} s train + test; best validation update {best_update}")
            if pilot3:
                change = f"{improvement:.1%}" if improvement is not None else "unavailable"
                print(f"EXPLORATORY PILOT 3 {name} seed {seed}: best checkpoint held-out OU error "
                      f"{final_error:.3f}° | gain {final_gain:.4f} | running-best improvement {change} | flat {flat}")
            for (horizon, speed), (error, gain) in results.items():
                rows.append(dict(
                    analysis="EXPLORATORY PILOT 3" if pilot3 else "EXPLORATORY PILOT",
                    smoke=args.smoke, wiring=name, seed=seed, updates=updates,
                    pen_side_column=side_source, sequence="ou" if speed is None else "constant",
                    constant_velocity_rad_per_step=speed, horizon_steps=horizon,
                    mean_wrapped_error_deg=error, integration_gain=gain,
                    best_val_error_deg=val_error, best_val_update=best_update, runtime_seconds=elapsed,
                    final_ou_error80_deg=final_error, final_ou_integration_gain=final_gain,
                    **{improvement_column(pilot3): improvement}, flat_curve=flat,
                    meets_pass_rule=bool(flat and np.isfinite(final_gain) and final_gain >= GAIN_THRESHOLD),
                ))
            saved = {key: value.cpu().numpy() for key, value in params.items()}
            fits.append((name, seed, side, dict(saved, pen_side=side)))
    return rows, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="Run only fafb seed 0, with 200 updates by default.")
    parser.add_argument("--updates", type=int, help="Optimizer updates per fit (40000 for pilot3, 8000 otherwise, 200 in smoke mode).")
    parser.add_argument("--out", default="pilot", help="Output tag. pilot3 uses cosine decay and reports the best checkpoint.")
    parser.add_argument("--dir", type=Path, default=STUDY_DIR / "networks", help="Network data directory.")
    parser.add_argument("--out-dir", type=Path, default=STUDY_DIR / "results_v3", help="Output directory.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pilot3 = args.out == "pilot3"
    default_updates, *settings = (
        (200, 50, 32, 200, 100, 100) if args.smoke else (40000 if pilot3 else 8000, 250, 128, 1000, 500, 2000)
    )
    updates = default_updates if args.updates is None else args.updates
    if updates < 1:
        parser.error("--updates must be positive")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.out):
        parser.error("--out must be a tag consisting of letters, digits, underscores, or hyphens")
    wirings, seeds = (("fafb",), (0,)) if args.smoke else (WIRINGS, SEEDS)
    print(f"PILOT (exploratory, not confirmatory): {device}, smoke={args.smoke}, {updates} updates per fit")
    if pilot3:
        print(f"EXPLORATORY PILOT 3 cosine learning rate {LEARNING_RATE:g} to "
              f"{LEARNING_RATE * PILOT3_MIN_LR_FRACTION:g}, gradient clipping {CLIP_NORM:g}")
    suffix = "_smoke" if args.smoke else ""
    output_stem = args.out_dir / f"integration_{args.out}{suffix}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = output_stem.with_name(f"{output_stem.name}_learning_curve.csv")
    with curve_path.open("w", newline="") as handle:
        columns = ["analysis", "wiring", "seed", "update", "split", "horizon_steps", "ou_error_deg", "integration_gain"]
        if pilot3:
            columns.extend(("learning_rate", "running_best_ou_error_deg"))
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()

        def log_curve(row):
            writer.writerow(row)
            handle.flush()

        rows, fits = run_fits(wirings, seeds, device, args, (updates, *settings), log_curve)
    save_outputs(output_stem, args.smoke, rows, fits, pilot3=pilot3)
    print(f"EXPLORATORY PILOT saved learning curve to {curve_path}")


if __name__ == "__main__":
    main()
