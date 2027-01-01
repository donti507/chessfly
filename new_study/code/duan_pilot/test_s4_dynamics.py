"""CPU checks for the exploratory S4 screen."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import s4_dynamics as d
from . import screens_common as s


class DynamicsTests(unittest.TestCase):
    def test_linear_spectrum(self):
        # Independent starts and a rotation block expose cross-cue transitions.
        matrix = np.diag([.97, .94, .91, .88, .85, .82, 0., 0.])
        matrix[-2:, -2:] = [[.6, -.4], [.4, .6]]
        x = [np.random.default_rng(17).normal(size=(16, 8))]
        for _ in range(50):
            x.append(x[-1] @ matrix)
        expected = [.97, .94, .91, .88, .85, .82, .6-.4j, .6+.4j]
        np.testing.assert_allclose(d.spectrum(np.array(x)), expected, atol=1e-10)

    def test_rotated_bins(self):
        rng = np.random.default_rng(7)
        angles = (np.arange(16)+.5)*np.pi/8
        net = dict(tid=np.r_[np.zeros(16), 1:6], epg=np.arange(16), ang=angles)
        x = rng.normal(size=(200, 16, 21))
        ref = d.log_spectrum(rng.normal(size=x.shape), net)
        base = d.score(x, net, ref)
        self.assertTrue(np.isfinite(base))
        self.assertAlmostEqual(base, d.score(x, dict(net, ang=angles+7*np.pi/8), ref))
        np.testing.assert_allclose(d.state(x, net["tid"], net["epg"], angles), x)
        self.assertEqual(d.score(x, net, d.log_spectrum(x, net)), 0)
        self.assertTrue(np.isnan(d.score(x*0, net, ref)))

    def test_anatomical_means(self):
        # Unequal occupancy distinguishes a bin mean from a sum.
        x = np.broadcast_to(np.arange(23), (200, 16, 23))
        angles = (np.r_[0, 0, 1:16]+.5)*np.pi/8
        values = d.state(x, np.r_[np.zeros(17), 1, 1, 2:6], np.arange(17), angles)
        self.assertEqual(values.shape, (200, 16, 21))
        np.testing.assert_array_equal(values[0, 0], np.r_[.5, 2:17, 17.5, 19:23])

    def test_principal_branch(self):
        values = np.array([-1, 1j, -1j, 1, 1, 1, 1, 1], complex)
        net = dict(tid=np.r_[np.zeros(16), 1:6], epg=np.arange(16),
                   ang=(np.arange(16)+.5)*np.pi/8)
        with patch.object(d, "spectrum", return_value=values):
            result = d.score(np.zeros((200, 16, 21)), net, np.zeros(8))
        self.assertAlmostEqual(result, -2*np.pi)

    def test_shared_candidates(self):
        for model in d.MODELS:
            target = s.TARGETS[2]
            starts, random_scores = d.candidates(model, 3, target, 25)
            np.testing.assert_array_equal(starts, s.baselines.candidates(s.baselines.RANDOM, model, 3, target)[:25])
            self.assertEqual(sorted(random_scores), list(range(25)))
        with self.assertRaises(ValueError):
            d.candidates("A", 10, target, 25)

    def test_gate_threshold_and_missing(self):
        data = pd.DataFrame(dict(s4_score=np.arange(3750), leaky_change=-np.arange(3750)))
        self.assertEqual(d.gate_report(data, [])["status"], "LEAKY")
        self.assertEqual(d.gate_report(data.iloc[:-25], [[0, 0]])["status"], "incomplete")
        with patch.object(s, "rank_correlation", return_value=-.8):
            self.assertEqual(d.gate_report(data, [])["status"], "passed")
        data["leaky_change"] = np.nan
        self.assertIsNone(d.gate_report(data, [])["rho"])

    def test_block_real_without_gate(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            d.freeze(out)
            d.gate(out)
            with self.assertRaisesRegex(ValueError, "synthetic gate"):
                d.run(SimpleNamespace(out=out, phase="run", worker=0, workers=1))

    def test_eligibility_and_whole_seed_weights(self):
        rows = []
        for model in d.MODELS:
            for seed in d.SEEDS:
                for target in s.TARGETS:
                    for method in d.METHODS:
                        eligible = not (model == "C" and seed in (0, 2))
                        rate = (4 if model == "A" else 2) if method == d.S4 else 0
                        rows.append(dict(model=model, seed=seed, target=target, method=method,
                                         eligible_cues=32*eligible, spearman=np.nan,
                                         intact_pct=rate if eligible else np.nan))
        table = pd.DataFrame(rows)
        report = d.statistics(table, dict(status="passed"))
        self.assertEqual(len(report["source_ineligible"]), 14)
        self.assertTrue(report["winner"])
        self.assertEqual(report["comparisons"][s.HTTA]["estimate"], 3)
        self.assertFalse(d.statistics(table, dict(status="LEAKY"))["winner"])
        missing = d.statistics(table.drop(index=420), dict(status="passed"))
        self.assertFalse(missing["complete"])
        self.assertFalse(missing["winner"])

    def test_empty_collection_and_partial_gate(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch("builtins.print"):
                d.collect(out, dict(status="passed"))
            report = json.loads((out/"summary.json").read_text())
            self.assertFalse(report["winner"])
            self.assertEqual(len(report["missing"]), 840)
            self.assertIsNone(report["comparisons"][s.HTTA]["estimate"])

    def test_rejection_and_fallback(self):
        table = pd.DataFrame(dict(candidate=[0, 1], finite=[True, True], burst=[True, False], collapsed=False,
                                  **{field: [2., 1.] for field in d.SCORES.values()}))
        starts = np.zeros((2, 6))
        self.assertEqual(d.selections(table, starts)[d.S4]["selected"], 1)
        table["s4_score"] = np.nan
        self.assertEqual(d.selections(table, starts)[d.S4]["status"], "fallback")


if __name__ == "__main__":
    unittest.main()
