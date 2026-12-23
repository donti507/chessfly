"""Static checks only. No model rollout, fitting or network files."""
import contextlib
import io
import unittest

import numpy as np
import pandas as pd

from duan_pilot import comparison, runner
from duan_pilot.runner import pilot, swap


class ModelOptions(unittest.TestCase):
    def test_cli_and_layout(self):
        for model in "ABCD":
            args = runner.parse_args(["--out", "unused", "--model", model])
            self.assertEqual((args.model, args.settle, args.seeds), (model, 50, 10))
            p = pilot.init_params(pilot.jax.random.PRNGKey(0), dict(model=model, N=7))
            if model in "AC":
                self.assertEqual(p["Z"].shape, (6, 6))
                self.assertNotIn("g", p)
            else:
                self.assertEqual(p["g"].shape, (7,))
                self.assertNotIn("Z", p)
        self.assertEqual(runner.parse_args(["--out", "x"]).settle, 20)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(["--out", "x", "--model", "E"])

    def test_activation_and_guard(self):
        x = np.array([-1., 0., 2., 12.])
        for model in "AB":
            np.testing.assert_allclose(pilot.activate(x, model), 1 / (1 + np.exp(-x)), rtol=1e-6)
        for model in "CD":
            np.testing.assert_allclose(pilot.activate(x, model), [0, 0, 2, 10])
        self.assertFalse(bool(pilot.finite_tree({"g": np.array([0., np.inf])})))

    def test_presynaptic_direction_and_type_pair_order(self):
        net = dict(tid=np.array([1, 0]), C=np.array([[1., 2.], [3., 4.]]),
                   sgn=np.array([1., -1.]))
        for model in "BD":
            p = dict(lw0=0., g=np.log([2., 3.]))
            np.testing.assert_allclose(pilot.weights(p, dict(net, model=model)),
                                       [[2, -6], [6, -12]], rtol=1e-6)
        for model in "AC":
            p = dict(lw0=0., Z=np.array([[0., 1.], [2., 3.]]))
            np.testing.assert_allclose(pilot.weights(p, dict(net, model=model)),
                                       [[4, -6], [6, -4]])

    def test_gain_transfer(self):
        src = dict(N=2, types=np.array(["EPG", "PEG"]))
        tgt = dict(N=3, types=np.array(["PEG", "EPG", "PEG"]))
        p = dict(g=np.array([.5, -.2]), b=np.arange(6))
        result = swap.transfer(p, src, tgt, [1, 0, 1])
        np.testing.assert_array_equal(result["g"], [-.2, .5, -.2])
        self.assertIs(result["b"], p["b"])
        with self.assertRaises(ValueError):
            swap.transfer(p, src, tgt, [0, 1, 0])
        with self.assertRaises(ValueError):
            swap.transfer(p, src, tgt, [-1, 0, 1])

    def test_exclusions_and_failures(self):
        rows = [dict(seed=0, condition=condition, excluded_control=i == 0,
                     classification="collapse" if i == 0 or (i == 1 and name == "swap") else "intact")
                for name, condition in comparison.CONDITIONS.items() for i in range(4)]
        report = comparison.summarize("D", pd.DataFrame(rows), 2, {1: "bad gradient"})
        total, good, failed = report.to_dict("records")
        self.assertEqual(total["status"], "partial")
        self.assertEqual(total["own_exclusion_pct"], 25)
        self.assertEqual(good["own_intact_pct"], 75)
        self.assertAlmostEqual(good["swap_intact_pct"], 200 / 3)
        self.assertEqual(good["drop10_intact_pct"], 100)
        self.assertEqual(failed["status"], "training_failed")
        self.assertTrue(np.isnan(failed["own_exclusion_pct"]))
        empty = comparison.summarize("C", pd.DataFrame(), 1, {0: "bad loss"})
        self.assertEqual(empty.iloc[0].status, "no_usable_fits")
        self.assertTrue(empty.swap_intact_pct.isna().all())

    def test_runner_skips_failed_seed_and_transfers_only_to_fafb(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        hb = dict(N=6, types=np.array(pilot.TYPES))
        fa = dict(N=7, types=np.array(pilot.TYPES + ["EPG"]))
        params = dict(g=np.arange(6))
        mapping = dict(target_to_source=[0, 1, 2, 3, 4, 5, 0])
        outcome = dict(excluded_control=False, control_lost200=False,
                       classification="deformed", drift_deg=np.nan, paired_drift_deg=np.nan)
        with (tempfile.TemporaryDirectory() as out,
              patch.object(sys, "argv", ["runner", "--model", "D", "--seeds", "2", "--out", out]),
              patch.object(runner, "load_networks", return_value=[hb, fa]),
              patch.object(runner.scoring, "alignment", return_value=mapping),
              patch.object(pilot, "train", side_effect=[pilot.TrainingFailure("bad loss"), (params, [])]),
              patch.object(pilot, "run", side_effect=AssertionError("unexpected rollout")),
              patch.object(runner, "evaluate", return_value=[None] * 32) as evaluate,
              patch.object(swap, "drop", return_value=hb),
              patch.object(swap, "shuffle", return_value=hb),
              patch.object(runner.scoring, "score", return_value=outcome),
              contextlib.redirect_stdout(io.StringIO())):
            runner.main()
            self.assertEqual(evaluate.call_count, 4)
            self.assertEqual([len(c.args[0]["g"]) for c in evaluate.call_args_list], [6, 7, 6, 6])
            report = pd.read_csv(Path(out) / "comparison.csv")
            self.assertEqual(report.status.tolist(), ["partial", "training_failed", "completed"])
            self.assertEqual(len(pd.read_csv(Path(out) / "results.csv")), 128)
