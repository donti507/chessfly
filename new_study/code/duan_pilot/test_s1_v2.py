"""CPU checks for S1 v2, including python -O."""
import ast
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import grid, htta, observability, screens_common as s, s1_v2 as v, tta_baselines


class S1V2Tests(unittest.TestCase):
    def setUp(self):
        self.tid = np.repeat(np.arange(6), 8)
        rng = np.random.default_rng(7)
        self.C = rng.integers(0, 5, (48, 48)).astype(float)
        self.C[rng.random(self.C.shape) < .6] = 0
        self.magnitude = dict.fromkeys(s.FAMILIES, .3)

    def test_balanced_reproducible_shifts(self):
        orders = []
        for seed in v.TRAIN_SEEDS:
            for shift in range(v.SHIFTS):
                a, families = v.shifted_counts(self.C, self.tid, seed, shift, self.magnitude)
                b, other = v.shifted_counts(self.C, self.tid, seed, shift, self.magnitude)
                self.assertEqual(a.tobytes(), b.tobytes())
                self.assertEqual(families, other)
                orders.append(families)
                if shift < 30:
                    self.assertEqual(families, (s.FAMILIES[shift % 6],))
                else:
                    rng = np.random.Generator(np.random.PCG64(70_000+1000*seed+shift))
                    expected = tuple(rng.choice(s.FAMILIES, size=int(rng.integers(2, 4)), replace=False))
                    self.assertEqual(families, expected)
                    self.assertIn(len(families), (2, 3))
                    self.assertEqual(len(families), len(set(families)))
        self.assertEqual(len(orders), 600)
        for family in s.FAMILIES:
            self.assertEqual(orders.count((family,)), 50)
        self.assertEqual(sum(len(x) > 1 for x in orders), 300)

    def test_families_rates_and_block_sums(self):
        for family in s.FAMILIES:
            a = s.synthetic_shift(self.C, self.tid, family, np.random.default_rng(19), .25)
            b = s.synthetic_shift(self.C, self.tid, family, np.random.default_rng(19), .25)
            self.assertEqual(a.tobytes(), b.tobytes())
            if family == "F1":
                self.assertLess(observability.structural_residual(a, self.C, self.tid), 1e-10)
            elif family in ("F4", "F5"):
                available = self.C > 0 if family == "F4" else self.C == 0
                changed = available & ((a == 0) if family == "F4" else (a > 0))
                n = available.sum()
                self.assertLessEqual(abs(changed.sum()-.25*n), 5*np.sqrt(n*.25*.75))
                np.testing.assert_array_equal(a[~available], self.C[~available])
            elif family == "F6":
                np.testing.assert_allclose(grid.block_totals(a, self.tid),
                                           grid.block_totals(self.C, self.tid), atol=1e-10, rtol=0)

    def test_composite_order_and_magnitudes(self):
        calls = []
        def apply(C, tid, family, rng, magnitude):
            calls.append((family, magnitude))
            return C*2+1
        magnitudes = dict(zip(s.FAMILIES, np.linspace(.1, .6, 6)))
        with patch.object(s, "synthetic_shift", side_effect=apply):
            changed, order = v.shifted_counts(self.C, self.tid, 0, 30, magnitudes)
        self.assertEqual(calls, [(family, magnitudes[family]) for family in order])
        np.testing.assert_array_equal(changed, (self.C+1)*2**len(order)-1)

    def test_centre_all_candidates_and_no_imputation(self):
        table = pd.DataFrame(dict(seed=[0]*3+[1]*3+[2]*2, shift=0,
                                  candidate=[0, 1, 2, 0, 1, 2, 0, 1],
                                  intact_pct=[0., 10., 20., 100., 90., np.nan, 2., 4.],
                                  finite=True, burst=[False, True, False]+[False]*5))
        result = v.centre_labels(table, 3)
        np.testing.assert_array_equal(result.centred_intact_pct[:3], [-10, 0, 10])
        self.assertTrue(result.centred_intact_pct[3:].isna().all())
        self.assertNotIn("centred_intact_pct", table)

    def test_wiring_features_and_leakage(self):
        self.assertEqual(list(inspect.signature(s.allowed_features).parameters),
                         ["window", "tid", "epg", "angles", "reference"])
        self.assertEqual(list(inspect.signature(v.wiring_features).parameters), ["source", "target"])
        for function in (s.allowed_features, s.shape_statistics, s.relative_residual, v.wiring_features):
            source = inspect.getsource(function)
            calls = ast.walk(ast.parse(source))
            for node in calls:
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, ("measure", "endpoint", "read_heading"))
            for forbidden in ("cue_angles", "headings", "scoring.measure", "scoring.endpoint", "read_heading"):
                self.assertNotIn(forbidden, source)
        source = dict(C=self.C, tid=self.tid)
        target = dict(C=self.C*2, tid=self.tid)
        self.assertEqual(v.wiring_features(source, target), grid.distance(source, target))
        np.testing.assert_allclose(list(v.wiring_features(source, target).values()), [1, 2])
        self.assertEqual(v.FEATURES[-2:], ("distance", "input_ratio"))
        self.assertTrue(set(v.FEATURES).isdisjoint(s.LEAKY))

    def test_heading_invariance(self):
        epg = np.flatnonzero(self.tid == 0)
        angles = np.arange(len(epg))*2*np.pi/len(epg)
        window = np.random.default_rng(1).uniform(.1, 2, (htta.LONG_STEPS, 3, 48))
        ref = np.ones((2, 6))
        a, n = s.allowed_features(window, self.tid, epg, angles, ref)
        b, m = s.allowed_features(window, self.tid, epg, np.roll(angles, 3), ref)
        self.assertEqual((n, m), (0, 0))
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)

    def test_shared_candidates_and_rejections(self):
        starts = v.candidates(60, s.TARGETS[0])
        np.testing.assert_array_equal(starts, tta_baselines.candidates(
            tta_baselines.RANDOM, "A", 60, s.TARGETS[0])[:25])
        table = pd.DataFrame(dict(candidate=np.arange(25), **dict(zip(s.GAINS, starts.T)),
                                  finite=True, burst=False, collapsed=False))
        for method in v.METHODS[:4]:
            table[s.SCORE[method]] = np.arange(25, dtype=float)
            table.loc[24, "burst"] = True
            gain, meta = s.select(table, starts, method)
            self.assertEqual(meta["selected"], 23)
            np.testing.assert_array_equal(gain, starts[23])
        table["finite"] = False
        for method in v.METHODS[:4]:
            gain, meta = s.select(table, starts, method)
            self.assertEqual(meta["status"], "fallback")
            np.testing.assert_array_equal(gain, np.zeros(6))
        with self.assertRaises(ValueError):
            v.candidates(10, s.TARGETS[0])
        with self.assertRaises(ValueError):
            v.candidates(60, s.TARGETS[0], synthetic=True)
        with self.assertRaises(ValueError):
            v.candidates(0, s.TARGETS[0])
        self.assertEqual(v.candidates(60, s.TARGETS[0], 5, synthetic=True, smoke=True).shape, (5, 6))

    def test_default_and_heldout_families(self):
        rng = np.random.default_rng(3)
        table = pd.DataFrame(rng.random((70, len(v.FEATURES))), columns=v.FEATURES)
        table["family"] = np.repeat((*s.FAMILIES, "composite"), 10)
        table["centred_intact_pct"] = rng.uniform(-20, 20, len(table))
        table["intact_pct"] = table.centred_intact_pct+50
        table["finite"], table["burst"], table["collapsed"] = True, False, False
        table["seed"], table["shift"] = 0, np.repeat(np.arange(7), 10)
        model, train = v.train_predictor(table, held_out=True)
        self.assertEqual(model.get_params(), HistGradientBoostingRegressor().get_params())
        self.assertEqual(set(table.loc[train, "family"]), set(s.FAMILIES[:4]))
        self.assertEqual(len(train), 40)
        detail, summary = v.heldout_report(table)
        self.assertEqual(set(detail.family), set(s.FAMILIES[4:]))
        self.assertEqual(set(summary.family), {*s.FAMILIES[4:], "pooled"})
        _, primary = v.train_predictor(table)
        self.assertEqual(len(primary), 70)

    def test_default_fit_reproducible_without_global_rng_side_effect(self):
        rng = np.random.default_rng(16)
        table = pd.DataFrame(rng.random((120, len(v.FEATURES))), columns=v.FEATURES)
        table["centred_intact_pct"] = table.iloc[:, 0]*20 + rng.normal(size=len(table))
        table["finite"], table["burst"], table["collapsed"] = True, False, False
        state = np.random.get_state()
        first, _ = v.train_predictor(table)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        np.random.random(10)
        second, _ = v.train_predictor(table)
        np.testing.assert_array_equal(s.predict(first, table, v.FEATURES),
                                      s.predict(second, table, v.FEATURES))
        self.assertEqual(second.get_params(), HistGradientBoostingRegressor().get_params())

    def test_statistics_winner_missing_and_spearman(self):
        table = pd.DataFrame([dict(seed=seed, model="A", target=target, method=method,
                                   intact_pct=10+seed+{s.S1:4, s.HTTA:0, s.DUAN:2}[method])
                              for seed in (60, 61, 62) for target in ("x", "y")
                              for method in (s.S1, s.HTTA, s.DUAN)])
        report = v.statistics(table, (60, 61, 62), ("x", "y"))
        self.assertTrue(v.qualifies(report))
        for key in ("estimate", "lower_95", "upper_95"):
            np.testing.assert_allclose(report[key], [4, 2])
        report = v.statistics(table[table.seed != 61], (60, 61, 62), ("x", "y"))
        self.assertFalse(v.qualifies(report))
        self.assertEqual(len(report.iloc[0].missing), 2)
        self.assertEqual(s.rank_correlation([1, 2, 3], [3, 2, 1]), -1.)
        self.assertTrue(np.isnan(s.rank_correlation([1, 1], [1, 2])))

    def test_reruns_and_no_completed_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            done = folder/"done.csv"
            for _ in range(3):
                self.assertTrue(s.begin_attempt(folder, done))
            self.assertFalse(s.begin_attempt(folder, done))
            done.write_text("status\nfallback\n")
            self.assertFalse(s.begin_attempt(folder, done))
            self.assertEqual(len((folder/"attempts.jsonl").read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
