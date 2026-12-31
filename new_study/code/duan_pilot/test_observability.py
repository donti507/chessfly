"""Frozen P0 CPU unit checks; no experiment seeds or outcome data."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'

from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from . import grid, htta, observability as obs, observability_p0 as p0, pilot, runner, stats


def rng(draw=0):
    return np.random.Generator(np.random.PCG64(40_000 + draw))


def toy(model):
    random = rng()
    tid = np.repeat(np.arange(6), 8)
    W = random.normal(.015, .02, (48, 48))
    W[:, np.isin(tid, (1, 5))] *= -1
    arrays = dict(fixed_W=W, tid=tid, epg=np.flatnonzero(tid == 0),
                  ang=np.linspace(-np.pi, np.pi, 8, endpoint=False))
    params = dict(b=np.linspace(-1.5, -.8, 6) if model == 'A' else np.linspace(.8, 1.4, 6),
                  ltau=np.zeros(6))
    return params, arrays


@pytest.fixture(scope='module')
def real_source():
    cache = Path(os.environ.get('OBS_P0_CACHE', tempfile.gettempdir() + '/chessfly-observability-p0'))
    hb, = runner.load_networks(runner.ARCHIVE, cache/'network', ('hemibrain',))
    params, net = p0.source(hb, 'A', 0, cache)
    return np.asarray(pilot.weights(params, net), float), np.asarray(net['tid']), net


def test_exact_repair_toy():
    random = rng()
    tid = np.repeat(np.arange(4), 12)
    W = random.normal(0, .1, (48, 48))
    d = random.uniform(-1, 1, 4)
    T = W * np.exp(d[tid, None])
    assert obs.structural_residual(T, W, tid) < 1e-10
    assert_allclose(obs.structural_gains(T, W, tid), -d, atol=1e-10, rtol=0)
    assert np.isnan(obs.nonrepairable_share(W, W, tid))


def test_exact_repair_real(real_source):
    W, tid, _ = real_source
    for draw in range(10):
        d = rng(draw).uniform(-1, 1, 6)
        T = W * np.exp(d[tid, None])
        assert obs.structural_residual(T, W, tid) < 1e-10
        assert_allclose(obs.structural_gains(T, W, tid), -d, atol=1e-10, rtol=0)


def test_n_low_preserves_type_distance(real_source):
    W, tid, net = real_source
    T, _, info = obs.synthetic_shift(W, tid, 'N-low', rng(), .5, None)
    target = dict(net, C=np.asarray(net['C'], float)*info['multiplier'])
    distance = grid.distance(net, target)['distance']
    residual = obs.structural_residual(T, W, tid)
    print(f'N-low anatomical distance={distance:.9g}, R_struct={residual:.9g}')
    assert distance < 1e-8
    assert residual > 0


def test_cells_behave_as_designed(real_source):
    W, tid, net = real_source
    distance, residual = {}, {}
    for cell in ('R-low', 'R-high', 'N-low'):
        distance[cell], residual[cell] = [], []
        for draw in range(10):
            T, _, info = obs.synthetic_shift(W, tid, cell, rng(draw), .5, None)
            target = dict(net, C=np.asarray(net['C'], float)*info['multiplier'])
            distance[cell].append(grid.distance(net, target)['distance'])
            residual[cell].append(obs.structural_residual(T, W, tid))
    print('Median anatomical distances:', {k: float(np.median(v)) for k, v in distance.items()})
    print('Median structural residuals:', {k: float(np.median(v)) for k, v in residual.items()})
    assert np.median(distance['R-high']) > np.median(distance['R-low'])
    assert np.median(residual['N-low']) > 10 * max(residual['R-high'])


@pytest.mark.parametrize('model,threshold', [('A', 1e-4), ('C', 1e-3)])
def test_jacobian(model, threshold):
    params, arrays = toy(model)
    error, near = p0.jacobian_check(np.zeros(6), params, arrays, htta.cues(), model)
    print(f'{model}: relative Jacobian error={error:.9g}, fraction near switch={near:.9g}')
    if model == 'C':
        assert near == 0, 'No eligible capped-ReLU Jacobian point'
    assert error < threshold


def test_local_recovery_toy():
    params, arrays = toy('A')
    with jax.enable_x64():
        reference, finite = htta.setpoints(params, arrays, htta.cues(), 'A')
    assert finite
    T, d, _ = obs.synthetic_shift(arrays['fixed_W'], arrays['tid'], 'R-low', rng(), None, None)
    l, cond, ok = obs.local_recovery(params, dict(arrays, fixed_W=T), htta.cues(), reference, 'A')
    print(f'Toy recovery max error={np.max(np.abs(l+d)):.9g}, cond(J)={cond:.9g}, success={ok}')
    assert ok
    assert np.max(np.abs(l + d)) < 1e-3


def test_cue_grid_control():
    params, arrays = toy('A')
    T, _, _ = obs.synthetic_shift(arrays['fixed_W'], arrays['tid'], 'N-low', rng(), .5, None)
    l = []
    for headings in (htta.cues(), htta.cues()[0] + np.arange(64) * (2*np.pi/64)):
        with jax.enable_x64():
            reference, finite = htta.setpoints(params, arrays, headings, 'A')
        assert finite
        recovered, _, ok = obs.local_recovery(params, dict(arrays, fixed_W=T), headings, reference, 'A')
        assert ok
        l.append(recovered)
    diff = np.max(np.abs(l[0]-l[1]))
    print(f'16 vs 64 grid cues: max log-gain difference={diff:.9g}')
    assert diff < 1e-3


def test_determinism():
    _, arrays = toy('A')
    for cell in ('R-low', 'R-high', 'N-low', 'N-high'):
        W = arrays['fixed_W']
        tid = arrays['tid']
        T, _, _ = obs.synthetic_shift(W, tid, cell, rng(), .5, .5)
        again, _, _ = obs.synthetic_shift(W, tid, cell, rng(), .5, .5)
        assert_array_equal(T, again)


def test_no_oracle_reference():
    assert 'oracle' not in Path(obs.__file__).read_text().lower()


def test_bootstrap_missing_seed():
    # Two models have identical known contrasts; C lacks its second dev seed.
    gaps = np.array([[.5, .5], [.5, np.nan], [.5, .5]])
    differences = np.array([[2., 2.], [2., np.nan], [2., 2.]])
    random = np.random.Generator(np.random.PCG64(11019))
    indices = np.vstack((np.arange(3), random.integers(3, size=(2000, 3))))
    primary, secondary = stats.estimate(gaps, differences, indices)
    assert_allclose(primary, .5)
    assert_allclose(secondary, 2.)
    assert_allclose(np.percentile(secondary[1:], [2.5, 97.5]), [2., 2.])


def test_observability_index(monkeypatch):
    J = np.diag([1., 1., 1., 1., 1., 1e-4])
    params, arrays = toy('A')
    l = np.zeros(6)
    headings = htta.cues()
    # Verify the projection and that it obtains J from the exact derivative path.
    args = (l, params, arrays, headings, 'A')
    calls = []
    def exact(*received):
        calls.append(received)
        return J
    monkeypatch.setattr(obs, 'exact_stats_jacobian', exact)
    assert_allclose(obs.observability_index(*args, np.array([3., 0, 0, 0, 0, 4.])), .8)
    assert np.isnan(obs.observability_index(*args, np.zeros(6)))
    assert len(calls) == 2
    assert all(all(a is b for a, b in zip(call, args)) for call in calls)
