"""Exploratory analysis tests. No training or recurrent updates."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import baselines as b, runner
from .input_scale import aggregate, input_scale, relative_distance


class BaselineTests(unittest.TestCase):
    def test_scale_includes_zero_inputs_and_unequal_counts(self):
        hb = dict(C=np.array([[0, 0, 0], [1, 0, 4], [2, 1, 0]]), types=np.array(["A", "A", "B"]))
        fa = dict(C=np.array([[0, 6], [1, 0]]), types=np.array(["A", "B"]))
        table = input_scale(dict(hemibrain=hb, fafb=fa), ["A", "B"])
        indexed = table.set_index(["fly", "pre_type", "post_type"])
        self.assertEqual(indexed.loc[("hemibrain", "B", "A")].mean_input, 2)
        self.assertEqual(indexed.loc[("fafb", "B", "A")].median_ratio_to_hemibrain, 3)
        self.assertTrue(np.isnan(indexed.loc[("fafb", "B", "B")].mean_ratio_to_hemibrain))
        self.assertAlmostEqual(indexed.loc[("hemibrain", "ALL", "ALL")].mean_input, 8/3)
        W = aggregate(hb["C"], hb["types"], ["A", "B"])
        np.testing.assert_allclose(W, [[.5, 2], [3, 0]])
        self.assertAlmostEqual(relative_distance(W, 3*W), 2)

    def test_analytic_leak_and_activation(self):
        W = np.array([[1., 2.], [3., -2.]])
        x = np.zeros(2)
        a = np.array([.2, .5])
        np.testing.assert_allclose(b.jacobian(W, x, x, a, "sigmoid"), [[.85, .1], [.375, .25]])
        np.testing.assert_allclose(b.jacobian(W, x, np.array([1., 11.]), a, "relu"),
                                   [[1., .4], [0., .5]])

    def test_state_snapshot_without_rollout(self):
        net = dict(N=6, types=np.array(b.pilot.TYPES), tid=np.arange(6),
                   C=np.eye(6), sgn=np.ones(6), epg=np.array([0]), angles=np.array([0.]))
        params = dict(lw0=np.array(0.), ltau=np.zeros(6), b=np.zeros(6), g=np.zeros(6))
        states = np.ones((251, 2, 6))
        states[50] = 0
        with tempfile.TemporaryDirectory() as tmp:
            args = runner.parse_args(["--out", tmp, "--model", "B", "--save-baselines"])
            checks = dict(fafb=dict(status="aligned", target_to_source=np.arange(6)))
            with (patch.object(runner, "hold_trace", return_value=(states, np.ones((251, 2)))),
                  patch.object(runner.scoring, "measure") as measure):
                runner.export_control(args, 0, params, net, None, checks)
            self.assertEqual(measure.call_args.args[0].shape, (251, 2, 1))
            nets = dict(hemibrain=net, fafb=dict(net, C=2*np.eye(6)))
            got = b.fitted_features(Path(tmp)/"baseline_B_0.npz", nets, ["fafb"], "B", 0, 50)["fafb"]
            self.assertAlmostEqual(got["weight_distance"], 1.)
            self.assertAlmostEqual(got["mean_radius_hemi"], .925)
            self.assertAlmostEqual(got["delta_radius"], .025)

    def test_prediction_levels_and_missing_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"results.csv"
            rows = [dict(model="B", condition="swap_"+name+"_no_refit", seed=0, start=i,
                         settle_steps=50, excluded_control=i==2,
                         classification="intact" if name=="banc" or i==2 else "collapse")
                    for name in ("banc", "fafb") for i in range(3)]
            pd.DataFrame(rows).to_csv(path, index=False)
            starts = b.load_results([path])
            with self.assertRaises(ValueError):
                b.load_results([path, path])
            hb = dict(C=np.eye(6), types=np.array(b.pilot.TYPES), sgn=np.ones(6))
            nets = dict(hemibrain=hb, banc=hb, fafb=dict(hb, C=.5*np.eye(6)))
            features = b.predictors(starts, nets, input_scale(nets, b.pilot.TYPES))
            units, stats = b.report(starts, features)
            self.assertTrue(units.delta_radius.isna().all())
            self.assertTrue(units.weight_distance.isna().all())
            pooled = stats[stats.target.eq("all")].set_index("predictor")
            self.assertEqual(pooled.loc["total_input_ratio"].n_starts, 4)
            self.assertAlmostEqual(pooled.loc["total_input_ratio"].spearman_rho, 1.)
            self.assertAlmostEqual(pooled.loc["signed_wiring_distance"].auc_intact, 1.)
            self.assertTrue(stats[stats.target.eq("banc")].auc_intact.isna().all())
            self.assertEqual(b.auc([1, 0], [2, 2]), .5)
