"""Independent CPU checks for S5."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import s5_runner as r, s5_tangent as t, screens_common as s


class TangentTests(unittest.TestCase):
    def test_linear_fixed_point(self):
        W = np.array([[.9, .1], [0., .8]])
        bias = np.array([.3, .4])
        expected = np.linalg.solve(np.eye(2)-W, bias)
        def advance(x):
            return W @ x + bias

        def objective(x):
            residual = advance(x)-x
            return residual @ residual, 2*(W-np.eye(2)).T @ residual

        result = t.slow_point(np.array([-3., 1.]), advance, objective)
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.x, expected, atol=.001)

    def test_symmetric_ring_and_tangent(self):
        # Projection onto the unit circle fixes every angle. A small rotation
        # adds a known tangent component while preserving radial symmetry.
        for theta in t.GRID:
            x = np.array([np.cos(theta), np.sin(theta)])
            for delta in (0., .03):
                R = t.jnp.array([[np.cos(delta), -np.sin(delta)],
                                 [np.sin(delta), np.cos(delta)]])
                def advance(y):
                    return R @ (y/t.jnp.linalg.norm(y))
                J = t.jax.jacfwd(advance)(t.jnp.asarray(x))
                value, defect = t.tangent(np.asarray(J), np.asarray(advance(x))-x)
                self.assertAlmostEqual(value.real, np.cos(delta), places=5)
                self.assertAlmostEqual(defect, abs(np.tan(delta)), places=5)
                if delta:
                    self.assertGreater(defect, 0)

    def test_left_eigenvector(self):
        # Neutral right vector (1,0), left vector proportional to (1,4).
        value, defect = t.tangent(np.array([[1., 2.], [0., .5]]), np.array([0., 1.]))
        self.assertEqual(value, 1)
        self.assertAlmostEqual(defect, 4)

    def test_rotation(self):
        tid = np.repeat(np.arange(6), 16)
        phase = np.tile(t.GRID, 6)
        template = np.cos(t.GRID)[None, :] + np.arange(6)[:, None]
        x = t.bumps(template, tid, phase)
        rotated = t.bumps(template, tid, phase+3*np.pi/8)
        np.testing.assert_allclose(rotated, np.roll(x, 3, axis=0), atol=1e-12)

    def test_guard_all_points(self):
        points = np.tile([1., .01, .1, 0., 0.], (16, 1))
        self.assertTrue(t.summarize(points, 1, .01)["survives"])
        points[5, 0] = .99
        self.assertFalse(t.summarize(points, 1, .01)["survives"])

    def test_shortlist_no_backfill_and_raw_sign(self):
        data = pd.DataFrame(dict(candidate=np.arange(6), finite=True, burst=False, collapsed=False,
                                 htta_score=-np.arange(6), tds=np.arange(6, 0, -1),
                                 duan_score=0, random_score=1, survives=True, eligible_cues=32,
                                 intact_pct=np.arange(6)))
        starts = np.zeros((6, 6))
        choices = r.selections(data, starts)
        self.assertEqual(choices[r.PRIMARY]["selected"], 4)
        self.assertEqual(choices[r.FULL]["selected"], 5)
        outcomes = r.outcomes(data, choices, data.iloc[0]).set_index("method")
        self.assertAlmostEqual(outcomes.loc[r.PRIMARY, "spearman"], 1.)
        self.assertAlmostEqual(outcomes.loc[r.PRIMARY, "raw_spearman"], -1.)
        data.loc[:4, "collapsed"] = True
        diagnostic = r.outcomes(data, choices, data.iloc[0]).set_index("method")
        self.assertAlmostEqual(diagnostic.loc[r.PRIMARY, "spearman"], 1.)
        data["collapsed"] = False
        data.loc[:4, "survives"] = False
        self.assertEqual(r.selections(data, starts)[r.PRIMARY]["selected"], -1)

    def test_grid_decisions(self):
        rows = []
        for model in r.MODELS:
            for seed in r.SEEDS:
                for target in s.TARGETS:
                    for method in r.METHODS:
                        eligible = not (model == "C" and seed in (0, 2))
                        gain = (2 if model == "A" else 4) if method == r.PRIMARY else 0
                        rows.append(dict(model=model, seed=seed, target=target, method=method,
                                         eligible_cues=int(eligible)*32, spearman=.5, raw_spearman=-.5,
                                         intact_pct=50+gain if eligible else np.nan))
        data = pd.DataFrame(rows)
        report = r.statistics(data)
        self.assertTrue(report["winner"])
        self.assertEqual(report["C_minus_A"], 2)
        self.assertEqual(len(report["source_ineligible"]), 14)
        self.assertEqual(r.statistics(data.assign(spearman=.1))["gate"], "early kill")
        self.assertFalse(r.statistics(data.iloc[1:])["winner"])
        mask = data.method.eq(r.PRIMARY) & data.target.isin(s.TARGETS[:3])
        data.loc[mask, "intact_pct"] = 49
        data.loc[~mask & data.method.eq(r.PRIMARY), "intact_pct"] = 65
        self.assertFalse(r.statistics(data)["winner"])

    def test_empty_collection(self):
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            r.collect(Path(tmp))
            self.assertTrue((Path(tmp)/"summary.json").exists())


if __name__ == "__main__":
    unittest.main()
