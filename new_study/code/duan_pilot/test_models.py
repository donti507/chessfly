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

    def test_runner_skips_failed_seed_and_transfers_only_to_targets(self):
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
              patch.object(runner, "load_networks", side_effect=[[hb], [fa], [fa], [fa]]),
              patch.object(runner.scoring, "alignment", return_value=mapping),
              patch.object(pilot, "train", side_effect=[pilot.TrainingFailure("bad loss"), (params, [])]),
              patch.object(pilot, "run", side_effect=AssertionError("unexpected rollout")),
              patch.object(runner, "evaluate", return_value=[None] * 32) as evaluate,
              patch.object(swap, "paired_drop10", return_value=(hb, hb)) as paired,
              patch.object(swap, "shuffle", return_value=hb),
              patch.object(runner.scoring, "score", return_value=outcome),
              contextlib.redirect_stdout(io.StringIO())):
            runner.main()
            paired.assert_called_once()
            self.assertEqual(evaluate.call_count, 7)
            self.assertEqual([len(c.args[0]["g"]) for c in evaluate.call_args_list], [6, 7, 7, 7, 6, 6, 6])
            report = pd.read_csv(Path(out) / "comparison.csv")
            self.assertEqual(report.status.tolist(), ["partial", "training_failed", "completed"] * 3)
            self.assertEqual(set(report.target), {"fafb", "mcns", "banc"})
            self.assertEqual(len(pd.read_csv(Path(out) / "results.csv")), 224)

    def test_paired_rescaling(self):
        from unittest.mock import Mock
        rng = Mock()
        rng.binomial.return_value = np.array([[0, 3], [8, 0]])
        net = dict(counts=np.array([[0, 4], [10, 0]]))
        plain, scaled = swap.paired_drop10(net, rng)
        rng.binomial.assert_called_once()
        np.testing.assert_allclose(plain["C"], np.array([[0, 8], [3, 0]]) / 7)
        np.testing.assert_allclose(scaled["C"], np.asarray(plain["C"]) / .9)

    def test_skip_missing_type_and_bad_alignment_independently(self):
        import tempfile
        from unittest.mock import patch
        hb = dict(types=np.array(pilot.TYPES))
        missing = dict(types=np.array(pilot.TYPES[:-1]))
        with (tempfile.TemporaryDirectory() as out,
              patch.object(runner, "load_networks", side_effect=[[missing], [hb], [hb]]),
              patch.object(runner.scoring, "alignment",
                           side_effect=[ValueError("no fit"), dict(circular_agreement=.9)]),
              contextlib.redirect_stdout(io.StringIO())):
            args = runner.parse_args(["--out", out])
            targets, checks = runner.prepare_targets(args, hb)
            self.assertEqual(list(targets), ["banc"])
            self.assertIn("ER", checks["fafb"]["reason"])
            self.assertEqual(checks["mcns"]["status"], "skipped")
            self.assertEqual(checks["mcns"]["reason"], "no fit")
            self.assertEqual(checks["banc"]["status"], "aligned")

    def test_no_target_pooling_or_duplicate_controls(self):
        conditions = ["own_hemibrain", "swap_fafb_no_refit", "swap_mcns_no_refit",
                      "hemibrain_drop10pct", "hemibrain_drop10pct_rescaled"]
        frame = pd.DataFrame(dict(condition=conditions, seed=0, excluded_control=False,
                                  classification=["intact", "collapse", "intact", "collapse", "intact"]))
        checks = dict(fafb=dict(status="aligned"), mcns=dict(status="aligned"),
                      banc=dict(status="skipped", reason="missing type"))
        report = comparison.target_reports("B", frame, 1, {}, checks)
        total = report[report.seed.eq("all")].set_index("target")
        self.assertEqual(total.loc["fafb", "swap_intact_pct"], 0)
        self.assertEqual(total.loc["mcns", "swap_intact_pct"], 100)
        self.assertTrue(np.isnan(total.loc["banc", "swap_intact_pct"]))
        self.assertTrue(total.starts.eq(1).all())
        self.assertTrue(total.drop10_intact_pct.eq(0).all())
        self.assertTrue(total.drop10_rescaled_intact_pct.eq(100).all())

    def test_all_model_scans_are_own_only(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        hb = dict(types=np.array(pilot.TYPES), angles=(np.arange(16) + .5) * np.pi / 8)
        states = np.tile(np.eye(16)[0], (351, 2, 1))
        states[21, 0] *= 3
        with (tempfile.TemporaryDirectory() as out,
              patch.object(runner, "load_networks", return_value=[hb]) as load,
              patch.object(runner, "prepare_targets", side_effect=AssertionError("alignment")),
              patch.object(pilot, "train", side_effect=[(None, []), pilot.TrainingFailure("bad")] * 4),
              patch.object(runner, "hold_trace", return_value=(states, np.isfinite(states).all(2))),
              contextlib.redirect_stdout(io.StringIO())):
            for model in "ABCD":
                argv = ["runner", "--model", model, "--settle-scan", "--seeds", "2", "--out", out]
                with patch.object(sys, "argv", argv):
                    runner.main()
                self.assertEqual(load.call_args.args[-1], ("hemibrain",))
                report = pd.read_csv(Path(out) / "settle_scan.csv")
                self.assertEqual(set(report.analysis), {"exploratory"})
                self.assertEqual(set(report.model), {model})
                self.assertEqual(set(report.settle_steps), {20, 50, 100, 150})
                self.assertEqual(report[report.seed.eq("all")].exclusion_rate.tolist(), [.5, 0, 0, 0])
                self.assertTrue(report[report.seed.eq("1")].exclusion_rate.isna().all())
                self.assertFalse((Path(out) / "comparison.csv").exists())
