"""Small synthetic fixtures, mocks and abstract shape traces only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import tta_runner as r, tta_baselines as b, tta_report as report, kaggle_grids as kg
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd


class TestBaselines(unittest.TestCase):
    def test_design_and_cells(self):
        self.assertEqual(len(b.METHODS), 11)
        self.assertEqual(b.PARTS, {"BL1": ("A", "B"), "BL2": ("C", "Ceq")})
        self.assertEqual((len(b.h.ADAPT), len(r.fit.CUES), b.h.LR, b.h.STEPS), (16, 32, .03, 200))
        self.assertEqual((b.grid.SETTLE, b.h.LONG_STEPS), (50, 200))
        cells = json.loads(Path(__file__).with_name("tta_baselines.ipynb").read_text())["cells"]
        self.assertEqual(len(cells), 2)
        with patch.object(kg, "_launch") as launch:
            for part, cell in zip(b.PARTS, cells):
                compile("".join(cell["source"]), part, "exec")
                kg.launch_baselines(part, Path("."), Path("/tmp"), [Path("/input")])
                self.assertLess(launch.call_args.args[3], 5.5*3600)
                self.assertEqual({s for _, s in r.jobs(part)}, set(range(10,20)))
            with self.assertRaises(FileNotFoundError):
                kg.launch_baselines("BL1", Path("."), Path("."), [])

    def test_abstract_gradients_only(self):
        tid = jnp.array([0, 0, 0, 1, 2, 3, 4, 5])
        arrays = dict(tid=tid, epg=jnp.arange(3), ang=jnp.arange(3.), fixed_W=jnp.eye(8))
        ref = dict(moments=jnp.ones((2,6)), coral=(jnp.zeros(6), jnp.eye(6)),
                   bins=jnp.ones((2,96)), present=jnp.ones(96, bool))
        params = dict(b=jnp.zeros(6), ltau=jnp.zeros(6))
        feat = dict(groups=tid*16, projection=jnp.ones((3,16)))
        with patch.object(b.pilot, "loss", side_effect=AssertionError("task labels used")):
            for name in b.SAFE:
                u = jnp.zeros(8 if name == b.NEURON else 6)
                step = jax.eval_shape(lambda x: b.stable_step(
                    x, (x, x), 1, params, arrays, jnp.asarray(b.h.ADAPT), ref, feat, "A", name), u)
                self.assertEqual(step[0].shape, u.shape)
                self.assertEqual(step[2].shape, ())

    def test_guard_clipping_and_best(self):
        states = jnp.ones((b.START+3, 1, 2)).at[-1,0,0].set(10.)
        self.assertFalse(bool(b.guard(states, jnp.array([0]))[1]))
        self.assertTrue(bool(b.guard(states*1. + jnp.zeros_like(states).at[-1].set(1),
                                     jnp.array([0]))[1]))
        np.testing.assert_allclose(b.clip(jnp.array([3., 4.])), [.6, .8])
        def fake(u, state, step, *args):
            return u+2, state, [2., 1., .01][step-1], [True, step == 3, True]
        with patch.object(b, "stable_step", side_effect=fake):
            g, meta = b.stable_fit({}, {}, None, {}, {}, "A", b.STABLE)
        self.assertEqual(meta["selected"], 1)
        self.assertIn("10x", meta["warning"])
        np.testing.assert_allclose(g, 3*np.tanh(2.), rtol=1e-6)

    def test_bin_and_type_moments(self):
        hold = jnp.arange(12.).reshape(2, 1, 6)
        mean, cov = b.type_stats(hold, jnp.arange(6))
        np.testing.assert_allclose(mean, np.arange(6)+3)
        np.testing.assert_allclose(cov, 9.)
        stats, valid = b.bin_stats(hold, jnp.array([0,0,1,1,1,1]))
        self.assertEqual(int(valid.sum()), 2)
        self.assertAlmostEqual(float(stats[0,0]), 3.5)
        self.assertAlmostEqual(float(stats[1,0]), np.std([0,1,6,7]), places=5)
        W = b.scaled(jnp.ones((2, 2)), jnp.zeros(2, int), jnp.log(jnp.array([2.,3.])), b.NEURON)
        np.testing.assert_allclose(W, [[2,2],[3,3]])

    def test_random_and_oracle(self):
        starts = b.candidates(b.RANDOM, "A", 10, "fafb")
        self.assertEqual(starts.shape, (200, 6))
        np.testing.assert_array_equal(starts, b.candidates(b.RANDOM, "A", 10, "fafb"))
        self.assertLessEqual(np.abs(starts).max(), 1.5)
        oracle = b.candidates(b.ORACLE, "A", 10, "fafb")
        self.assertEqual(oracle.shape, (5,6))
        seen = []
        def update(g, state, step, params, arrays, cues, model):
            seen.append(cues)
            return g, state, 0., True
        with (patch.object(b.h, "oracle_step", side_effect=update),
              patch.object(b, "oracle_loss", side_effect=[2., 1., np.nan, 3., 4.])):
            g, meta = b.search(b.ORACLE, oracle, {}, {}, b.h.ADAPT, None, "A")
        self.assertEqual(len(seen), 1000)
        self.assertTrue(all(cues is b.h.ADAPT for cues in seen))
        self.assertEqual(meta["invalid_candidates"], 1)
        np.testing.assert_allclose(g, oracle[1])

    def test_jacobian(self):
        W = np.diag([8., 4., 3., 2., 1., .5])
        np.testing.assert_allclose(b.eigenvalues(W, np.zeros(6), np.zeros(6), "A"),
                                   [1., 0., -.25, -.5, -.75, 0.])
        np.testing.assert_allclose(b.eigenvalues(W, np.array([-1,11,1,1,1,1]), np.zeros(6), "C"),
                                   [2,1,0,-.5,-1,0])

    def test_bootstrap_and_gap(self):
        table = pd.MultiIndex.from_product([["A"], b.d.SEEDS, ["fafb","mcns"], b.METHODS],
                  names=report.KEY+["method"]).to_frame(index=False)
        table["intact_pct"] = table.method.map({b.STABLE: 60., b.ORACLE: 40.}).fillna(55.)
        frame = report.gaps(table)
        self.assertTrue(frame.loc[frame.method.eq(b.STABLE), "gap_closed"].eq(1.).all())
        self.assertTrue(report.gaps(table.assign(intact_pct=50.)).gap_closed.isna().all())
        stats = report.bootstrap(table)
        oracle = stats.loc[stats.comparator.eq(b.ORACLE)].iloc[0]
        self.assertEqual((oracle.lower_95, oracle.upper_95, oracle.matched), (20.,20.,20))
        self.assertEqual(len(stats), 20)

    def test_missing_source_and_collect(self):
        with (TemporaryDirectory() as tmp, patch.object(r.d, "TARGETS", ("fafb",)),
              patch.object(r, "jobs", return_value=[("A", 10)]),
              patch.object(r.fit, "train", side_effect=AssertionError("retraining")),
              patch.object(b.pilot, "run", side_effect=AssertionError("trajectory"))):
            root = Path(tmp)
            for part in ("BL1", "BL2"):
                model = "A" if part == "BL1" else "C"
                r.jobs.return_value = [(model, 10)]
                r.run_seed(root, r.Confirmation([]), model, 10, dict(N=6), {},
                           {"fafb": dict(status="aligned")})
                r.collect(root, part)
            rows = pd.read_csv(root/"failures.csv")
            self.assertEqual(len(rows), 22)
            self.assertTrue(rows.reason.str.contains("Missing PR #13").all())

    def test_mocked_complete_target(self):
        item = dict(diverged=False, lost200=False, profile=np.eye(16)[0],
                    change=0., native_change=0., epg_norm_ratio=1., cue_off_norm=1.,
                    min_epg_norm_ratio=1., max_epg_norm_ratio=1., start_norm=1.)
        params = dict(b=np.zeros(6), ltau=np.zeros(6), Z=np.zeros((6,6)), lw0=np.array(0.))
        source = params, np.eye(6), [dict(item, lost200=True)]+[item]*31, {}
        net = dict(name="fafb", tid=np.arange(6), C=np.eye(6), sgn=np.ones(6))
        checks = {"fafb": dict(status="aligned", rotation_rad=0., mirrored=False,
                                target_to_source=list(range(6)))}
        with (TemporaryDirectory() as tmp, patch.object(r.d, "TARGETS", ("fafb",)),
              patch.object(r, "jobs", return_value=[("A", 10)]),
              patch.object(r, "load_source", return_value=source),
              patch.object(r.fit, "measure", return_value=([item]*32, np.zeros((32,6)))),
              patch.object(b, "adapt", return_value=(np.eye(6), np.zeros(6), {})) as adapt):
            root = Path(tmp)
            for _ in range(2):
                r.run_seed(root, None, "A", 10, net, {"fafb":net}, checks)
            r.collect(root, "BL1")
            self.assertEqual(adapt.call_count, 11)
            self.assertEqual(len(list(root.rglob("fit.npz"))), 11)
            self.assertEqual(len(pd.read_csv(root/"eig.csv")), 64)
            self.assertEqual(len(pd.read_csv(root/"summary.csv")), 11)
            self.assertTrue(pd.read_csv(root/"failures.csv").empty)
            table = pd.read_csv(root/"per_seed.csv")
            self.assertEqual(table.eligible.tolist(), [31]*11)
            self.assertTrue(table.gap_closed.isna().all())

    def test_resume_from_fit(self):
        with (TemporaryDirectory() as tmp,
              patch.object(b, "adapt", side_effect=AssertionError("refit")),
              patch.object(r.fit, "measure", side_effect=ValueError("mock evaluation"))):
            root = Path(tmp)
            np.savez(root/"fit.npz", run_label=b.LABEL, model="A", seed=10, target="fafb",
                     method=b.ENTROPY, W=np.eye(6), metadata=json.dumps(dict(fit_seconds=2)))
            with self.assertRaisesRegex(ValueError, "mock evaluation"):
                r.evaluate(root, b.d.setting("A"), 10, {}, {"name":"fafb"},
                           {"target_to_source":[]}, ({},None,None,None), b.ENTROPY, {})
