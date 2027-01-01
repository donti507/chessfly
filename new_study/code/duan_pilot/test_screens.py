"""CPU checks for the frozen January design (unittest checks survive python -O)."""
import ast
import inspect
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import grid, htta, observability, screens as s, tta_baselines


class ScreensTests(unittest.TestCase):
    def setUp(self):
        self.tid = np.repeat(np.arange(6), 8)
        rng = np.random.default_rng(7)
        self.C = rng.integers(0, 5, (48, 48)).astype(float)
        self.C[rng.random(self.C.shape) < .6] = 0

    def test_f1_and_reproducibility(self):
        for family in s.FAMILIES:
            a = s.synthetic_shift(self.C, self.tid, family, np.random.Generator(np.random.PCG64(50000)), .3)
            b = s.synthetic_shift(self.C, self.tid, family, np.random.Generator(np.random.PCG64(50000)), .3)
            self.assertEqual(a.tobytes(), b.tobytes())
            if family == "F1":
                self.assertLess(observability.structural_residual(a, self.C, self.tid), 1e-10)

    def test_rates_and_block_sums(self):
        rate = .25
        for family in ("F4", "F5"):
            a = s.synthetic_shift(self.C, self.tid, family, np.random.default_rng(8), rate)
            available = self.C > 0 if family == "F4" else self.C == 0
            changed = available & ((a == 0) if family == "F4" else (a > 0))
            n = available.sum()
            self.assertLessEqual(abs(changed.sum()-rate*n), 5*np.sqrt(n*rate*(1-rate)))
            np.testing.assert_array_equal(a[~available], self.C[~available])
        a = s.synthetic_shift(self.C, self.tid, "F6", np.random.default_rng(9), .5)
        np.testing.assert_allclose(grid.block_totals(a, self.tid),
                                   grid.block_totals(self.C, self.tid), atol=1e-10, rtol=0)
        self.assertFalse(np.array_equal(a, self.C))

    def test_leakage_source_and_signature(self):
        self.assertEqual(list(inspect.signature(s.allowed_features).parameters),
                         ["window", "tid", "epg", "angles", "reference"])
        for function in (s.allowed_features, s.shape_statistics, s.relative_residual):
            source = inspect.getsource(function)
            tree = ast.parse(source)
            calls = [node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
                     for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, (ast.Attribute, ast.Name))]
            self.assertTrue(set(calls).isdisjoint({"measure", "endpoint", "read_heading"}))
            for forbidden in ("cue_angles", "headings", "scoring.measure", "scoring.endpoint", "read_heading"):
                self.assertNotIn(forbidden, source)

    def test_heading_invariance(self):
        epg = np.flatnonzero(self.tid == 0)
        angles = np.arange(len(epg))*2*np.pi/len(epg)
        window = np.random.default_rng(1).uniform(.1, 2, (htta.LONG_STEPS, 3, 48))
        ref = np.ones((2, 6))
        a, n = s.allowed_features(window, self.tid, epg, angles, ref)
        b, m = s.allowed_features(window, self.tid, epg, angles+2*np.pi/len(epg), ref)
        c, _ = s.allowed_features(window, self.tid, epg, np.roll(angles, 3), ref)
        self.assertEqual((n, m), (0, 0))
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
        np.testing.assert_allclose(a, c, atol=1e-8, rtol=0)
        invalid, n = s.shape_statistics(np.zeros_like(window), epg, angles)
        self.assertTrue(np.isnan(invalid).all())
        self.assertEqual(n, htta.LONG_STEPS*3)

    def test_shared_candidates_and_selection(self):
        starts = s.shared_candidates("A", 0, s.TARGETS[0])
        np.testing.assert_array_equal(starts, tta_baselines.candidates(
            tta_baselines.RANDOM, "A", 0, s.TARGETS[0])[:25])
        table = pd.DataFrame(dict(candidate=np.arange(25), **dict(zip(s.GAINS, starts.T)),
                                  finite=True, burst=False, collapsed=False))
        for method in (s.S1, s.S2, s.HTTA, s.DUAN, s.RANDOM):
            table[s.SCORE[method]] = np.arange(25, dtype=float)
            table.loc[24, "burst"] = True
            gain, meta = s.select(table, starts, method)
            self.assertEqual(meta["selected"], 23)
            np.testing.assert_array_equal(gain, starts[23])
        table["finite"] = False
        for method in (s.S1, s.S2, s.HTTA, s.DUAN, s.RANDOM):
            gain, meta = s.select(table, starts, method)
            self.assertEqual(meta["status"], "fallback")
            np.testing.assert_array_equal(gain, np.zeros(6))
        with self.assertRaises(ValueError):
            s.shared_candidates("A", 10, s.TARGETS[0])

    def test_sparse_mismatch(self):
        ref = np.ones((2, 6))
        moments = ref.copy()
        moments[0] += [1, 4, 3, 0, 2, 1]
        moments[1, 5] += 10
        active = s.active_types(moments, ref)
        np.testing.assert_array_equal(active, [5, 1, 2])
        gains = s.sparse_candidates("A", 0, s.TARGETS[0], active)
        np.testing.assert_array_equal(gains[:, [0, 3, 4]], np.zeros((25, 3)))
        self.assertTrue(np.all(np.abs(gains) <= 1.5))

    def test_bootstrap_and_spearman(self):
        rows = [dict(seed=seed, model=model, target=target, method=method,
                     intact_pct=10+seed+((4 if model == "A" else 8) if method == s.S2 else 0))
                for seed in range(3) for model in s.MODELS for target in ("x", "y")
                for method in (s.S2, s.HTTA)]
        table = pd.DataFrame(rows)
        report = s.paired_bootstrap(table, s.S2, s.HTTA, s.MODELS, range(3), ("x", "y"))
        self.assertTrue(report["complete"])
        for key in ("estimate", "lower_95", "upper_95"):
            self.assertAlmostEqual(report[key], 6.)
        table = table[table.seed != 1]
        report = s.paired_bootstrap(table, s.S2, s.HTTA, s.MODELS, range(3), ("x", "y"))
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["missing"]), 4)
        self.assertAlmostEqual(report["estimate"], 6.)
        self.assertAlmostEqual(s.rank_correlation([1, 2, 3], [3, 2, 1]), -1.)
        self.assertTrue(np.isnan(s.rank_correlation([1, 1], [1, 2])))
        self.assertTrue(np.isnan(s.rank_correlation([1, np.nan], [1, 2])))

    def test_default_and_heldout_families(self):
        self.assertEqual(s.new_predictor().get_params(), HistGradientBoostingRegressor().get_params())
        rng = np.random.default_rng(3)
        table = pd.DataFrame(rng.random((60, len(s.FEATURES))), columns=s.FEATURES)
        table["family"] = np.repeat(s.FAMILIES, 10)
        table["intact_pct"] = rng.uniform(0, 100, len(table))
        table["finite"], table["burst"], table["collapsed"] = True, False, False
        estimator, train = s.train_predictor(table, held_out=True)
        self.assertEqual(estimator.get_params(), HistGradientBoostingRegressor().get_params())
        self.assertEqual(set(table.loc[train, "family"]), set(s.FAMILIES[:4]))
        self.assertEqual(len(train), 40)
        self.assertEqual({s.shift_family(seed, shift) for seed in s.SEEDS for shift in range(s.SHIFTS)},
                         set(s.FAMILIES))
        for family in s.FAMILIES:
            self.assertEqual(sum(s.shift_family(seed, shift)==family for seed in s.SEEDS
                                 for shift in range(s.SHIFTS)), 25)

    def test_reruns_and_no_completed_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            done = folder/"done.csv"
            for _ in range(3):
                self.assertTrue(s.begin_attempt(folder, done))
            self.assertFalse(s.begin_attempt(folder, done))
            self.assertEqual(len((folder/"attempts.jsonl").read_text().splitlines()), 3)
            done.write_text("status\nfallback\n")
            self.assertFalse(s.begin_attempt(folder, done))
            self.assertEqual(len((folder/"attempts.jsonl").read_text().splitlines()), 3)

    def test_pending_grid_and_terminal_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(len(s.pending_cells(out, seeds=(0,), targets=("x",), shifts=1)), 2)
            for model in s.MODELS:
                folder = out/model/"0"
                folder.mkdir(parents=True)
                (folder/"source.npz").touch()
            self.assertEqual(len(s.pending_cells(out, seeds=(0,), targets=("x",), shifts=1)), 3)
            for folder in (out/"synthetic"/"0"/"0", out/"real"/"A"/"0"/"x", out/"real"/"C"/"0"/"x"):
                folder.mkdir(parents=True)
                (folder/"attempts.jsonl").write_text("{}\n"*3)
            self.assertEqual(s.pending_cells(out, seeds=(0,), targets=("x",), shifts=1), [])


if __name__ == "__main__":
    unittest.main()
