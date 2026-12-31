"""CPU-only P0: local identifiability on development seeds, no transfer evaluation."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from time import perf_counter

# Permit the documented direct script invocation from the repository root.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from duan_pilot import confirm_design, grid, grid_fit, htta, observability as obs, pilot, runner

SEEDS = (0, 1, 2)
MODELS = ('A', 'C')
CELLS = ('R-low', 'R-high')
DRAWS = 10
FIELDS = ['seed', 'model', 'cell', 'draw', 'R_struct', 'type_distance', 'cond_J',
          'solver_success', 'max_recovery_error', 'seconds', 'error']
ROOT = Path(__file__).resolve().parents[2]


def training_timeout(signum, frame):
    raise TimeoutError('CPU source training reached the 600-second per-seed limit')


def source(hb, model, seed, cache):
    """Use exactly the existing source setting; cache only completed CPU fits."""
    if model not in MODELS or seed not in SEEDS:
        raise ValueError('P0 permits only A/C and development seeds 0, 1, 2')
    setting = confirm_design.setting(model)
    net = grid_fit.configured(hb, setting)
    folder = Path(cache) / model / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'snapshot.npz'
    identity = json.dumps(asdict(setting), sort_keys=True)
    start = perf_counter()
    failed = folder / 'source_failed.txt'
    if failed.exists():
        raise RuntimeError(f'Previous source training failed: {failed.read_text()}')
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data['setting']) != identity or int(data['seed']) != seed:
                raise ValueError('Cached source does not match P0 training settings')
        params = grid_fit.restore_fit(folder)
        print(f'{model} seed {seed}: cached source, {perf_counter()-start:.3f} s', flush=True)
    else:
        # A partial fit is never treated as a completed source.
        (folder / 'progress.npz').unlink(missing_ok=True)
        previous = signal.signal(signal.SIGALRM, training_timeout)
        signal.alarm(600)
        try:
            params = grid_fit.train(setting, net, seed, grid_fit.make_update(net), folder)
            elapsed = perf_counter() - start
            if elapsed >= 600:
                raise TimeoutError('CPU source training exceeded the 600-second per-seed limit')
            grid_fit.save_npz(path, setting=identity, seed=seed, **params)
        except (RuntimeError, ValueError, TimeoutError, OSError, FloatingPointError) as exc:
            failed.write_text(f'{type(exc).__name__}: {exc}; elapsed {perf_counter()-start:.3f} s')
            raise
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
            print(f'{model} seed {seed}: CPU training elapsed {perf_counter()-start:.3f} s', flush=True)
    return params, net


def jacobian_check(l, params, arrays, headings, model, h=1e-4):
    """Compare Richardson FD to exact J; count near-switch preactivations for C."""
    with jax.enable_x64():
        l = jnp.asarray(l, dtype=jnp.float64)
        J_h = obs.stats_jacobian(l, params, arrays, headings, model, h)
        J_half = obs.stats_jacobian(l, params, arrays, headings, model, h/2)
        J = (4*J_half - J_h) / 3
        J_ad = obs.exact_stats_jacobian(l, params, arrays, headings, model)
        denominator = np.linalg.norm(J_ad)
        error = np.linalg.norm(J - J_ad) / denominator if denominator else np.nan
        near = 0.
        if model == 'C':
            W = htta.apply_gains(arrays['fixed_W'], arrays['tid'], l)
            net = htta.network(dict(arrays, fixed_W=W), model)
            states = np.asarray(pilot.run(params, net, headings, t_hold=grid.SETTLE + 200, trace='states'))
            prev = np.concatenate((np.zeros_like(states[:1]), states[:-1]))
            z = prev @ np.asarray(W).T + np.asarray(params['b'])[np.asarray(arrays['tid'])]
            cue = 3. * np.maximum(0., np.cos(np.asarray(arrays['ang'])[None] - np.asarray(headings)[:, None]))
            z[:pilot.T_CUE, :, np.asarray(arrays['epg'])] += cue[None]
            near = float(np.mean((np.abs(z) <= 10*h) | (np.abs(z-pilot.RELU_CAP) <= 10*h)))
        return float(error), near


def run(cache, out):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = ['Amendment 1 — Richardson P0c, exact JAX Jacobians; original failure preserved']
    checks = []
    os.environ['OBS_P0_CACHE'] = str(cache)
    # Both interpreter modes must pass before starting the case grid.
    test = Path(__file__).with_name('test_observability.py')
    tests_ok = True
    for flags in ([], ['-O']):
        command = [sys.executable, *flags, '-m', 'pytest', '-q', '-rP', str(test)]
        print('COMMAND:', ' '.join(command), flush=True)
        t = perf_counter()
        result = subprocess.run(command, check=False)
        summary.append(f"Unit tests {'python -O' if flags else 'python'}: exit {result.returncode}, {perf_counter()-t:.3f} s")
        tests_ok &= result.returncode == 0
    try:
        if not tests_ok:
            raise RuntimeError('P0d failed; stopping before source case grid')
        hb, = runner.load_networks(runner.ARCHIVE, cache / 'network', ('hemibrain',))
        headings = jnp.asarray(htta.cues())
        # Check the two model Jacobian gates before expensive local fits.
        for model in MODELS:
            params, net = source(hb, model, 0, cache)
            arrays = htta.inputs(net, np.asarray(pilot.weights(params, net), float))
            for draw in range(DRAWS):
                rng = np.random.Generator(np.random.PCG64(40_000 + draw))
                l = rng.uniform(-.3, .3, 6)
                error, near = jacobian_check(l, params, arrays, headings, model)
                eligible = model == 'A' or near == 0
                checks.append((model, draw, error, near, eligible))
                print(f'Jacobian {model} {draw}: relative error={error:.9g}, near-switch fraction={near:.9g}, eligible={eligible}', flush=True)
            valid = [r for r in checks if r[0] == model and r[4]]
            threshold = 1e-4 if model == 'A' else 1e-3
            if not valid or not all(np.isfinite(r[2]) and r[2] < threshold for r in valid):
                raise RuntimeError(f'P0c failed or not evaluable for {model}; stopping')
        for model in MODELS:
            for seed in SEEDS:
                params, net = source(hb, model, seed, cache)
                W = np.asarray(pilot.weights(params, net), dtype=float)
                tid = np.asarray(net['tid'])
                arrays = htta.inputs(net, W)
                with jax.enable_x64():
                    reference, finite = htta.setpoints(params, arrays, headings, model)
                if not bool(finite):
                    raise RuntimeError(f'{model} seed {seed}: nonfinite source moments')
                for cell in CELLS:
                    for draw in range(DRAWS):
                        t = perf_counter()
                        rng = np.random.Generator(np.random.PCG64(40_000 + 100*seed + draw))
                        T, log_d, info = obs.synthetic_shift(W, tid, cell, rng, None, None)
                        structural = obs.structural_residual(T, W, tid)
                        distance = grid.distance(net, dict(net, C=np.asarray(net['C'], float)*info['multiplier']))['distance']
                        row = dict(seed=seed, model=model, cell=cell, draw=draw, R_struct=structural,
                                   type_distance=distance, cond_J=np.nan, solver_success=False,
                                   max_recovery_error=np.nan, error='')
                        try:
                            l, cond, ok = obs.local_recovery(params, dict(arrays, fixed_W=T), headings, reference, model)
                            row.update(cond_J=cond, solver_success=ok, max_recovery_error=float(np.max(np.abs(l + log_d))))
                        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                            row['error'] = f'{type(exc).__name__}: {exc}'
                        row['seconds'] = perf_counter() - t
                        rows.append(row)
                        pd.DataFrame(rows, columns=FIELDS).to_csv(out/'p0.csv', index=False)
                        print(row, flush=True)
                        if not structural < 1e-10:
                            raise RuntimeError('P0a failed; stopping')
    except (RuntimeError, ValueError, TimeoutError, OSError, FloatingPointError) as exc:
        summary.append(f'Stopped: {type(exc).__name__}: {exc}')
    table = pd.DataFrame(rows, columns=FIELDS)
    table.to_csv(out/'p0.csv', index=False)
    complete = len(table) == 120
    identifiable = table[table.cond_J < 1e4]
    limits = table[table.cond_J >= 1e4]
    recovered = int((identifiable.max_recovery_error < 1e-3).sum())
    p0a = complete and bool((table.R_struct < 1e-10).all())
    p0b = complete and len(identifiable) > 0 and recovered / len(identifiable) >= .95 and len(identifiable) + len(limits) == len(table)
    p0c = all(len([r for r in checks if r[0] == m]) == 10 and
              any(r[0] == m and r[4] for r in checks) and
              all(np.isfinite(r[2]) and r[2] < (1e-4 if m == 'A' else 1e-3)
                  for r in checks if r[0] == m and r[4]) for m in MODELS)
    for name, passed, detail in [
        ('P0a', p0a, f'{len(table)}/120 cases; max R_struct={table.R_struct.max()}; {"complete" if complete else "not fully evaluated"}'),
        ('P0b', p0b, f'{recovered}/{len(identifiable)} identifiable recovered; {len(limits)} identifiability limits; {len(table)-len(identifiable)-len(limits)} undefined condition; {"complete" if complete else "not fully evaluated"}'),
        ('P0c', p0c, f'{len(checks)}/20 source Jacobians; {sum(r[4] for r in checks)} eligible'),
        ('P0d', tests_ok, 'both interpreter modes'),
    ]:
        summary.append(f'{name}: {"PASS" if passed else "FAIL"} — {detail}')
    for row in checks:
        summary.append(f'Jacobian model={row[0]} draw={row[1]} error={row[2]:.9g} near_switch={row[3]:.9g} eligible={row[4]}')
    summary.append(f'Total CPU wall runtime: {perf_counter()-start:.3f} s')
    report = '\n'.join(summary) + '\n'
    (out/'p0_summary.txt').write_text(report)
    print(report, end='')
    return all((p0a, p0b, p0c, tests_ok))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path(os.environ.get('OBS_P0_CACHE', tempfile.gettempdir() + '/chessfly-observability-p0')))
    parser.add_argument('--out', type=Path, default=ROOT/'results'/'observability_p0')
    args = parser.parse_args()
    if not run(args.cache.resolve(), args.out.resolve()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
