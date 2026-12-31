"""CPU-only P0: local identifiability on development seeds, no transfer evaluation."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import signal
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
          'solver_success', 'max_recovery_error', 'seconds', 'error', 'p0b_status']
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
    summary = ['Amendment 2 FINAL — P0a A/C, P0b A only; historical negative C result preserved']
    expected = len(SEEDS) * len(CELLS) * DRAWS
    try:
        hb, = runner.load_networks(runner.ARCHIVE, cache / 'network', ('hemibrain',))
        headings = jnp.asarray(htta.cues())
        # For each seed, check both structural grids before the A-only recovery grid.
        for seed in SEEDS:
            a_source = None
            for model in MODELS:
                params, net = source(hb, model, seed, cache)
                W = np.asarray(pilot.weights(params, net), dtype=float)
                tid = np.asarray(net['tid'])
                if model == 'A':
                    a_source = params, net, W, tid
                for cell in CELLS:
                    for draw in range(DRAWS):
                        t = perf_counter()
                        rng = np.random.Generator(np.random.PCG64(40_000 + 100*seed + draw))
                        T, _, info = obs.synthetic_shift(W, tid, cell, rng, None, None)
                        structural = obs.structural_residual(T, W, tid)
                        distance = grid.distance(net, dict(net, C=np.asarray(net['C'], float)*info['multiplier']))['distance']
                        row = dict(seed=seed, model=model, cell=cell, draw=draw, R_struct=structural,
                                   type_distance=distance, cond_J=np.nan, solver_success=np.nan,
                                   max_recovery_error=np.nan, error='', seconds=perf_counter()-t,
                                   p0b_status='pending' if model == 'A' else 'not_applicable')
                        rows.append(row)
                        pd.DataFrame(rows, columns=FIELDS).to_csv(out/'p0.csv', index=False)
                        print(f'P0a {model} seed={seed} {cell} draw={draw}: R_struct={structural:.9g}', flush=True)
                        if not structural < 1e-10:
                            raise RuntimeError(f'P0a failed for {model}; stopping')
            params, net, W, tid = a_source
            arrays = htta.inputs(net, W)
            with jax.enable_x64():
                reference, finite = htta.setpoints(params, arrays, headings, 'A')
            if not bool(finite):
                raise RuntimeError(f'A seed {seed}: nonfinite source moments')
            for row in rows:
                if row['model'] != 'A' or row['seed'] != seed:
                    continue
                t = perf_counter()
                rng = np.random.Generator(np.random.PCG64(40_000 + 100*seed + row['draw']))
                T, log_d, _ = obs.synthetic_shift(W, tid, row['cell'], rng, None, None)
                try:
                    l, cond, ok = obs.local_recovery(params, dict(arrays, fixed_W=T), headings, reference, 'A')
                    row.update(cond_J=cond, solver_success=ok, max_recovery_error=float(np.max(np.abs(l + log_d))),
                               p0b_status='evaluated')
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    row.update(error=f'{type(exc).__name__}: {exc}', p0b_status='undefined')
                row['seconds'] += perf_counter() - t
                pd.DataFrame(rows, columns=FIELDS).to_csv(out/'p0.csv', index=False)
                print(f'P0b {row}', flush=True)
                if np.isnan(row['cond_J']):
                    raise RuntimeError('P0b has an undefined condition number; stopping')
                # Even if every remaining case were identifiable and successful, more
                # than 5% of the full 60 cases failing makes the frozen 95% rule impossible.
                bad = sum(r['model'] == 'A' and r['cond_J'] < 1e4 and
                          not r['max_recovery_error'] < 1e-3 for r in rows)
                if (expected - bad) / expected < .95:
                    raise RuntimeError(f'P0b cannot pass: {bad} identifiable failures exceed the maximum permitted across {expected} cases; stopping')
    except (RuntimeError, ValueError, TimeoutError, OSError, FloatingPointError) as exc:
        summary.append(f'Stopped: {type(exc).__name__}: {exc}')
    table = pd.DataFrame(rows, columns=FIELDS)
    table.to_csv(out/'p0.csv', index=False)
    passed = []
    for model in MODELS:
        subset = table[table.model == model]
        ok = len(subset) == expected and bool((subset.R_struct < 1e-10).all())
        passed.append(ok)
        status = 'complete' if len(subset) == expected else 'not fully evaluated'
        summary.append(f'P0a {model}: {"PASS" if ok else "FAIL"} — {len(subset)}/{expected} cases; max R_struct={subset.R_struct.max()}; {status}')
    a = table[table.model == 'A']
    identifiable = a[a.cond_J < 1e4]
    limits = a[a.cond_J >= 1e4]
    recovered = int((identifiable.max_recovery_error < 1e-3).sum())
    evaluated = len(identifiable) + len(limits)
    p0b = evaluated == expected and len(identifiable) > 0 and recovered / len(identifiable) >= .95
    passed.append(p0b)
    summary.append(f'P0b A: {"PASS" if p0b else "FAIL"} — {recovered}/{len(identifiable)} identifiable recovered; {len(limits)} identifiability limits; {evaluated}/{expected} defined conditions; {"complete" if evaluated == expected else "not fully evaluated"}')
    summary.append('P0b C: not applicable (Amendment 2; no derivatives, condition numbers or local recovery for C)')
    summary.append('P0c A: PASS (Amendment 1, historical; not rerun); P0c C: FAIL (historical negative result; not rerun)')
    summary.append('P0d: PASS (Amendment 1, historical; not rerun)')
    summary.append(f'Total CPU wall runtime: {perf_counter()-start:.3f} s')
    report = '\n'.join(summary) + '\n'
    (out/'p0_summary.txt').write_text(report)
    print(report, end='')
    return all(passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path(os.environ.get('OBS_P0_CACHE', tempfile.gettempdir() + '/chessfly-observability-p0')))
    parser.add_argument('--out', type=Path, default=ROOT/'results'/'observability_p0')
    args = parser.parse_args()
    if not run(args.cache.resolve(), args.out.resolve()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
