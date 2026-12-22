"""Static synthetic traces. No training, network data or simulation."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from duan_pilot import scoring as s

ANGLES = (np.arange(16) + .5) * 2 * np.pi / 16
BUMP = np.eye(16)[0]


def trace():
    return np.tile(BUMP, (201, 1, 1))


def measure(x, angles=ANGLES, mirror=False):
    return s.measure(x, angles, np.isfinite(x).all(axis=2), mirror)[0]


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.control = measure(trace())

    def test_classes_and_boundaries(self):
        for factor, expected in ((.49, "collapse"), (.5, "intact"), (1., "intact"),
                                 (2., "intact"), (2.01, "runaway"), (np.nan, "runaway")):
            with self.subTest(factor=factor):
                x = trace()
                x[-1] *= factor
                row = s.score(measure(x), self.control)
                self.assertEqual(row["classification"], expected)
                self.assertEqual(np.isfinite(row["drift_deg"]), expected == "intact")
                if np.isnan(factor):
                    self.assertEqual(row["x1_class"], "diverged")

    def test_deformed_by_peaks_or_shape(self):
        for pattern, peaks in ((BUMP + np.roll(BUMP, 8), 2),
                               (np.r_[np.ones(6), np.zeros(10)] / np.sqrt(6), 1)):
            x = trace()
            x[-1] = pattern
            row = s.score(measure(x), self.control)
            self.assertEqual(row["n_peaks"], peaks)
            self.assertEqual(row["classification"], "deformed")
            self.assertTrue(np.isnan(row["paired_drift_deg"]))

    def test_control_excursions_and_exclusion_count(self):
        rows = []
        for step, factor in ((1, .49), (137, 2.01), (200, .49), (20, 1.)):
            x = trace()
            x[step] *= factor
            row = s.score(self.control, measure(x))
            if step in (1, 137):
                self.assertEqual(row["control_class"], "intact")
                self.assertTrue(row["control_lost200"])
                self.assertTrue(np.isnan(row["drift_deg"]))
            rows.append(dict(condition="test", **row))
        x = trace()
        x[-1] += np.roll(BUMP, 8)
        rows.append(dict(condition="test", **s.score(self.control, measure(x))))
        summary = s.summarize(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(summary.control_lost200, 3)
        self.assertEqual(summary.excluded_control, 4)
        self.assertEqual(summary.eligible, 1)
        self.assertEqual(summary.drift_n, 1)

    def test_own_cue_norm_target_bins_and_paired_drift(self):
        x = trace() * .25
        x[-1] = np.roll(BUMP, 1) * .375
        y = trace()
        y[-1] = np.roll(BUMP, -1)
        item = measure(x, ANGLES + 2*np.pi/16)
        self.assertEqual(item["profile"].argmax(), 2)
        row = s.score(item, measure(y))
        self.assertAlmostEqual(row["epg_norm_ratio"], 1.5)
        self.assertAlmostEqual(row["drift_deg"], 22.5)
        self.assertAlmostEqual(row["paired_drift_deg"], 45.)
        mirrored = s.score(measure(x, mirror=True), measure(y))
        self.assertAlmostEqual(mirrored["paired_drift_deg"], 0.)

    def test_recovered_target_has_no_drift(self):
        x = trace()
        x[100] = 0
        row = s.score(measure(x), self.control)
        self.assertFalse(row["excluded_control"])
        self.assertTrue(row["bump_lost200"])
        self.assertTrue(np.isnan(row["drift_deg"]))

    def test_many_to_one_alignment(self):
        def net(a):
            n = len(a) + 1
            return dict(types=np.array(["EPG"] * len(a) + ["PEG"]),
                        counts=np.ones((n, n)), angles=np.array(a))
        src, tgt = net([0., 1.]), net([.2, -.8, .2])
        fit = (.2, True, np.array([0, 1, 0, 2]))
        with patch.object(s.maps, "align", return_value=(.8, fit)):
            report = s.alignment(src, tgt)
            self.assertEqual(report["n_pairs"], 3)
            self.assertEqual(report["distinct_sources"], 2)
            self.assertAlmostEqual(report["circular_agreement"], 1.)
        tgt["types"][-1] = "ER"
        with self.assertRaises(ValueError):
            s.alignment(src, tgt)
