"""Static inputs, abstract JAX shapes and mocks only. No rollouts or training."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import htta as h, htta_report as report, htta_runner as worker, grid_fit, kaggle_grids
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd


class TestHTTA(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(h.PARTS, {"H1": ("A", "C"), "H2": ("B", "D")})
        self.assertEqual((len(h.ADAPT), len(h.METHODS), h.LR, h.STEPS), (16, 6, .03, 200))
        diff = np.abs(np.angle(np.exp(1j*(h.ADAPT[:, None]-grid_fit.CUES))))
        np.testing.assert_allclose(diff.min(1), np.pi/32)
        np.testing.assert_allclose(np.diff(h.ADAPT), np.pi/8)
        np.testing.assert_allclose(h.cues(dict(mirrored=True, rotation_rad=.2)), .2-h.ADAPT)

    def test_post_gain_and_pair(self):
        W = jnp.array([[2., -3.], [1., -5.]])
        ids = jnp.array([2, 1])
        np.testing.assert_allclose(h.apply_gains(W, ids, jnp.zeros(6)), W)
        post = jnp.zeros(6).at[2].set(jnp.log(2.))
        pair = jnp.zeros((6, 6)).at[1, 2].set(jnp.log(3.))
        np.testing.assert_allclose(h.apply_gains(W, ids, post), [[4,-6],[1,-5]])
        np.testing.assert_allclose(h.apply_gains(W, ids, pair), [[2,-3],[3,-5]])

    def test_hold_only_and_loss(self):
        states = np.full((270, 16, 7), 99., dtype=np.float32)
        states[70:] = 1
        states[70:, :, 6] = 3
        states[70:, 8:, 1] = 5
        stats = h.activity_stats(jnp.asarray(states), jnp.array([0,1,2,3,4,5,0]))
        np.testing.assert_allclose(stats[:, :2], [[2,3],[1,2]], rtol=1e-5)
        reference = jnp.array([[2., 4.], [1., 2.]])
        observed = jnp.array([[3., 2.], [2., 2.]])
        self.assertAlmostEqual(float(h.relative_loss(observed, reference, False)), .5)
        self.assertAlmostEqual(float(h.relative_loss(observed, reference, True)), 1.)

    def test_adaptation_cannot_use_readout_or_task_loss(self):
        # Trace abstract shapes only, including the real scan body and gradient.
        # No numerical recurrent update is executed.
        arrays = dict(tid=jnp.arange(6), epg=jnp.array([0]), ang=jnp.zeros(1),
                      fixed_W=jnp.eye(6))
        params = dict(b=jnp.zeros(6), ltau=jnp.zeros(6))
        headings = jnp.asarray(h.ADAPT)
        fail = AssertionError("supervised readout in adaptation")
        with (patch.object(h.pilot, "loss", side_effect=fail),
              patch.object(h.pilot.jnp, "angle", side_effect=fail),
              patch.object(worker.scoring.x1, "read_heading", side_effect=fail)):
            for size, meanstd in h.VARIANTS.values():
                shape = (6,) if size == 6 else (6, 6)
                def abstract_step(g):
                    return h.adapt_step.__wrapped__(g, (g, g), 1, params, arrays, headings,
                                                    jnp.ones((2,6)), "A", meanstd)
                output = jax.eval_shape(abstract_step, jax.ShapeDtypeStruct(shape, jnp.float32))
                self.assertEqual(output[0].shape, shape)

    def test_gap_threshold_and_unbounded_values(self):
        for oracle in (0., 44.99):
            gap, reason = report.gap_closed(52., 40., oracle)
            self.assertTrue(np.isnan(gap))
            self.assertEqual(reason, "below_5pp")
        self.assertEqual(report.gap_closed(50., 40., 45.), (2., "defined"))
        self.assertEqual(report.gap_closed(30., 40., 60.), (-.5, "defined"))
        self.assertEqual(report.gap_closed(0., np.nan, 40.)[1], "missing_bound")

    def test_failure_and_gap_reporting(self):
        status = pd.DataFrame(dict(condition=h.METHODS, status="ok"))
        rows = pd.DataFrame([dict(condition=method, excluded_control=i==2,
                                  classification="intact" if i==0 else "collapse",
                                  control_lost200=False, drift_deg=2. if i==0 else np.nan,
                                  paired_drift_deg=0. if i==0 else np.nan)
                             for method in h.METHODS for i in range(3)])
        table = report.summarize(rows, status)
        self.assertTrue(table.intact_pct.eq(50).all())
        self.assertTrue(table.median_abs_drift_deg.eq(2).all())
        failed = report.summarize(pd.DataFrame(), status.assign(status="nonfinite"))
        pooled = report.pool(pd.concat([table, failed]).assign(model="A", target="fafb"))
        item = pooled[pooled.condition.eq("HTTA-6-mean")].iloc[0]
        self.assertEqual((item.gap_below_5pp, item.gap_missing, item.nonfinite_runs), (1,1,1))

    def test_bad_reference_and_nonfinite_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Path(tmp), "HTTA-6-mean", "C", {}, {}, None
            with self.assertRaises(ValueError):
                worker.optimize(*args, np.zeros((2, 6)))
            with self.assertRaises(FloatingPointError):
                worker.optimize(*args, np.full((2, 6), np.nan))
            with patch.object(h, "adapt_step", return_value=(None,None,np.nan,False)):
                with self.assertRaisesRegex(FloatingPointError, "step 1"):
                    worker.optimize(*args, np.ones((2, 6)))

    def test_worker_split(self):
        with (patch.object(kaggle_grids.os, "sched_getaffinity", return_value=set(range(4))),
              patch.object(kaggle_grids.subprocess, "Popen") as start):
            start.return_value.wait.return_value = 0
            kaggle_grids.launch_htta("H1", ".", "unused")
            calls = [c.args[0] for c in start.call_args_list]
            self.assertEqual([x[x.index("--phase")+1] for x in calls],
                             ["freeze"]+["run"]*4+["collect"])

    def test_seed_outputs_and_resume_with_mocked_models(self):
        params = dict(lw0=np.array(0.), ltau=np.zeros(6), b=np.zeros(6), Z=np.zeros((6,6)))
        net = dict(model="A", N=6, types=np.array(h.pilot.TYPES), tid=np.arange(6),
                   C=np.eye(6), sgn=np.ones(6), epg=np.array([0]), ang=np.zeros(1))
        checks = {"fafb": dict(status="aligned", target_to_source=list(range(6)),
                               rotation_rad=0., mirrored=False)}
        reference = np.array([[0, 1e-6, 1, 1, 1, 1], [1, 0, 5e-7, 1, 1, 1]])
        fake = dict(diverged=False, lost200=False, profile=np.eye(16)[0],
                    change=0., native_change=0., epg_norm_ratio=1., cue_off_norm=1.,
                    min_epg_norm_ratio=1., max_epg_norm_ratio=1., start_norm=1.)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(h.grid, "TARGETS", ("fafb",)),
              patch.object(h.grid, "SEEDS", (0,)),
              patch.dict(h.PARTS, {"H1": ("A",)}),
              patch.object(h.pilot, "run", side_effect=AssertionError("unexpected simulation")),
              patch.object(grid_fit, "train", return_value=params) as train,
              patch.object(grid_fit, "measure", return_value=([fake]*32, np.zeros((32,6)))),
              patch.object(h, "setpoints", return_value=(reference, True)),
              patch.object(worker, "optimize", return_value=(jnp.zeros(6), 0.)) as opt):
            root = Path(tmp)
            for _ in range(2):
                worker.run_seed(root, h.grid.BASE[0], net, {"fafb": net}, checks, 0, None)
            train.assert_called_once()
            self.assertEqual(opt.call_count, 4)
            worker.collect(root, "H1")
            data = pd.read_csv(root / "results.csv")
            self.assertEqual(len(data), 6 * 32)
            self.assertEqual(set(data.run_label), {h.LABEL})
            self.assertEqual(set(data.condition), set(h.METHODS))
            points = pd.read_csv(root/"setpoints.csv")
            self.assertEqual(len(points), 6)
            self.assertEqual(points.mean_excluded.sum(), 1)
            self.assertEqual(points.std_excluded.sum(), 2)
            self.assertTrue(points.excluded_mean_types.eq(1).all())
            self.assertTrue(points.excluded_std_types.eq(2).all())
            fits = pd.read_csv(root/"per_seed.csv").set_index("condition")
            self.assertEqual(fits.loc["HTTA-6-meanstd", "excluded_std_types"], 2)
            self.assertTrue(np.isnan(fits.loc["HTTA-6-mean", "excluded_std_types"]))
            summary = pd.read_csv(root/"summary.csv")
            self.assertEqual(summary.gap_below_5pp.sum(), 3)
            row = summary.set_index("condition").loc["HTTA-6-meanstd"]
            self.assertEqual(json.loads(row.excluded_mean_types_by_seed), {"0": 1})
            self.assertEqual(json.loads(row.excluded_std_types_by_seed), {"0": 2})
            for name in h.METHODS:
                with np.load(root / "A"/"0"/"fafb"/name/"fit.npz", allow_pickle=False) as fit:
                    self.assertEqual(str(fit["run_label"]), h.LABEL)

    def test_resume_adam_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker.snapshot(root/"progress.npz", step=150, gain=np.ones(6), m=np.ones(6), v=np.ones(6))
            def step(gain, state, t, *args):
                return gain, state, float(t), True
            with patch.object(h, "adapt_step", side_effect=step) as update:
                gains, loss = worker.optimize(root, "HTTA-6-mean", "A", {}, {}, None, np.ones((2,6)))
                self.assertEqual(update.call_count, 50)
                self.assertEqual(update.call_args_list[0].args[2], 151)
                self.assertEqual(loss, 200.)
                np.testing.assert_array_equal(gains, np.ones(6))

    def test_independent_setpoint_masks_and_boundary(self):
        ref = jnp.array([[0., 1e-6, 1.], [2., 5e-7, 0.]])
        obs = jnp.array([[9., 2e-6, 1.], [4., 9., 9.]])
        self.assertAlmostEqual(float(h.relative_loss(obs, ref, False)), 1.)
        value, grad = jax.value_and_grad(h.relative_loss)(obs, ref, True)
        self.assertAlmostEqual(float(value), 1.5)
        self.assertTrue(np.isfinite(grad).all())
        np.testing.assert_array_equal(np.asarray(grad)[np.asarray(ref) < 1e-6], 0.)

    def test_all_excluded_is_undefined(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(h, "adapt_step") as step:
            folder = Path(tmp)
            worker.run_method(folder, h.grid.BASE[0], "HTTA-6-meanstd", None,
                              dict(tid=None, epg=None, ang=None), {}, None, None,
                              dict(mirrored=False, rotation_rad=0.), np.full((2,6), 5e-7), None)
            self.assertEqual(pd.read_csv(folder/"status.csv").status.iat[0], "undefined")
            step.assert_not_called()
