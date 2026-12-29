"""Static exploratory checks. No fitting, activity rollout or network data."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import fixed_runner, grid, grid_eval, grid_fit, kaggle_grids, pilot


class GridTests(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(len(grid.TARGETS), 8)
        self.assertEqual((len(grid.SEEDS), grid.HEADINGS, grid.SETTLE), (10, 32, 50))
        self.assertEqual([s.cap for s in grid.DIAL[:4]], [1, 2, 5, 10])
        self.assertEqual([s.temperature for s in grid.DIAL[4:]], [.1, .5, 1.])
        for model in "CD":
            candidates = [s for s in grid.EFFORT if s.model == model]
            self.assertEqual(len(candidates), 6)
            self.assertTrue(all(s.steps == 3000 and s.relative_floor for s in candidates))
            self.assertEqual({(s.lr, s.bias) for s in candidates},
                             {(lr, b) for lr in (.01, .03, .1) for b in (0., .5)})

    def test_inputnorm_uses_magnitude_despite_cancellation(self):
        H = np.array([[2., -4.], [8., -2.]])
        T = np.array([[1., -1., 0.], [2., -2., 0.], [3., -3., 0.]])
        h, t = np.array([0, 1]), np.array([0, 0, 1])
        self.assertIs(grid.normalize(H, T, h, t, "no_refit"), T)
        scaled = grid.normalize(H, T, h, t, "inputnorm")
        # H has 16/2 absolute input, T has 12/3 despite zero signed sums.
        np.testing.assert_allclose(scaled, 2*T)
        np.testing.assert_array_equal(np.sign(scaled), np.sign(T))
        self.assertAlmostEqual(np.abs(scaled).sum(1).mean(), 8.)

    def test_typenorm_per_receiver_with_mixed_signs_and_unequal_counts(self):
        H = np.array([[2., -4.], [8., -3.]])
        T = np.array([[1., -1., -1.], [2., -2., -1.], [3., -1., -2.]])
        h, t = np.array([0, 1]), np.array([0, 0, 1])
        blocks = grid.normalize(H, T, h, t, "typenorm")
        # Target type 0 has two receivers and type 1 has one.
        np.testing.assert_allclose(blocks, [[2/3, -2/3, -4], [4/3, -4/3, -4], [6, -2, -3]])
        np.testing.assert_array_equal(np.sign(blocks), np.sign(T))
        for post in (0, 1):
            for pre in (0, 1):
                group = blocks[t == post][:, t == pre]
                self.assertAlmostEqual(np.abs(group).sum(axis=1).mean(), abs(H[post, pre]))

    def test_zero_blocks_do_not_invent_synapses(self):
        ids = np.array([0, 1])
        H = np.eye(2)
        np.testing.assert_array_equal(grid.normalize(H, H, ids, ids, "typenorm"), H)
        with self.assertRaises(ValueError):
            grid.normalize(np.ones((2, 2)), H, ids, ids, "typenorm")

    def test_distance(self):
        source = dict(C=np.eye(6), tid=np.arange(6))
        target = dict(C=np.eye(6)*2, tid=np.arange(6))
        self.assertEqual(grid.distance(source, target), {"distance": 1., "input_ratio": 2.})

    def test_dial_and_relative_floor(self):
        for cap in (1, 2, 5, 10):
            np.testing.assert_allclose(pilot.activate(np.array([-2., 20.]), "C", cap), [0, cap])
        for t in (.1, .5, 1.):
            self.assertAlmostEqual(float(pilot.activate(0., "C", temperature=t)), t*np.log(2))
        self.assertAlmostEqual(float(pilot.silence_floor(np.array([2., 4.]), True)), .15)
        self.assertAlmostEqual(float(pilot.silence_floor(np.array([2., 4.]), False)), .05)
        for setting in grid.EFFORT:
            net = grid_fit.configured({"N": 2}, setting)
            p = pilot.init_params(pilot.jax.random.PRNGKey(0), net)
            np.testing.assert_allclose(p["b"], setting.bias)

    def test_selection_ignores_later_seeds_and_extends_winners_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixed_runner.freeze(root, "B2")
            settings, seeds = fixed_runner.fit_plan(root, "B2", "fit")
            self.assertEqual((settings, seeds), (grid.EFFORT, (0, 1, 2)))
            for i, setting in enumerate(settings):
                for seed in (*seeds, 3):
                    folder = root / setting.name / str(seed)
                    folder.mkdir(parents=True)
                    status = "training_failed" if i == 0 else "completed"
                    # A stale fourth seed would reverse both tie breaks.
                    excluded = 32 if seed == 3 and i in (1, 6) else 2
                    pd.DataFrame([dict(seed=seed, starts=32, status=status, excluded=excluded)]).to_csv(
                        folder / "fit.csv", index=False)
            with self.assertRaises(FileNotFoundError):
                fixed_runner.fit_plan(root, "B2", "extend")
            fixed_runner.select(root, "B2")
            table = pd.read_csv(root / "selection.csv")
            self.assertTrue(table.starts.eq(96).all())
            self.assertTrue(table.loc[table.selected, "exclusion_pct"].eq(6.25).all())
            winners, remaining = fixed_runner.fit_plan(root, "B2", "extend")
            self.assertEqual(winners, (grid.EFFORT[1], grid.EFFORT[6]))
            self.assertEqual(seeds + remaining, tuple(range(10)))
            self.assertEqual(fixed_runner.chosen(root, "B2"), winners)
            self.assertIsNone(grid.choose("C", {}))

    def test_dial_is_independent(self):
        self.assertEqual(fixed_runner.fit_plan(None, "B1", "fit"), (grid.DIAL, grid.SEEDS))
        self.assertEqual(fixed_runner.chosen(None, "B1"), grid.DIAL)
        for part in ("B1", "B2"):
            self.assertLess(kaggle_grids.BUDGETS[part], 7*3600)

    def test_report_and_partial_condition(self):
        checks = {"fafb": dict(status="aligned", distance=.2, input_ratio=.7),
                  "banc": dict(status="skipped", reason="missing type")}
        frame = pd.DataFrame([dict(condition=condition, excluded_control=i==2,
                                   classification="intact" if i==0 else "collapse")
                              for condition in ("own_hemibrain", "swap_fafb_no_refit", "swap_fafb_inputnorm")
                              for i in range(3)])
        a, b = grid_eval.summarize(grid.BASE[0], frame, checks, 0)
        self.assertEqual(a["plain_intact_pct"], 50)
        self.assertEqual(a["inputnorm_eligible"], 2)
        self.assertTrue(np.isnan(a["typenorm_intact_pct"]))
        self.assertEqual(a["status"], "partial")
        self.assertEqual(b["status"], "skipped")

    def test_launcher_orders_selection_before_swaps(self):
        with patch.object(kaggle_grids.subprocess, "Popen") as start:
            start.return_value.wait.return_value = 0
            kaggle_grids.launch("B2", ".", "unused")
            calls = [c.args[0] for c in start.call_args_list]
            phases = [cmd[cmd.index("--phase")+1] for cmd in calls]
            self.assertEqual(list(dict.fromkeys(phases)), ["freeze", "fit", "select", "extend", "evaluate", "collect"])

    def test_snapshot_and_full_eval_from_mocked_fit(self):
        net = dict(N=6, types=np.array(pilot.TYPES), tid=np.arange(6), model="A",
                   C=np.eye(6), sgn=np.ones(6), counts=np.eye(6))
        params = dict(lw0=np.array(0.), Z=np.zeros((6, 6)), b=np.zeros(6), ltau=np.zeros(6))
        checks = {"fafb": dict(status="aligned", target_to_source=list(range(6)))}
        settled = np.arange(32*6).reshape(32, 6)
        result = dict(excluded_control=False, classification="intact")
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(grid_fit, "train", return_value=params) as train,
              patch.object(grid_fit, "measure", return_value=([None]*32, settled)),
              patch.object(grid_fit.scoring, "score", return_value=result),
              patch.object(pilot, "run", side_effect=AssertionError("unexpected simulation"))):
            folder = Path(tmp)
            for _ in range(2):
                grid_fit.fit_one(grid.BASE[0], net, 0, None, folder)
            train.assert_called_once()
            with np.load(folder / "snapshot.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["states"], settled)
                np.testing.assert_array_equal(data["Z"], params["Z"])
            grid_eval.evaluate_seed(grid.BASE[0], net, {"fafb": net}, checks, 0, folder)
            rows = pd.read_csv(folder / "results.csv")
            self.assertEqual(len(rows), 7*32)
            self.assertTrue(rows.analysis.eq("exploratory").all())
            self.assertEqual(set(rows.condition[rows.target.eq("fafb")]),
                             {f"swap_fafb_{mode}" for mode in grid.MODES})
