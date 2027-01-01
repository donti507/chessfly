"""Small CPU-only unittest checks; no experiment source or new training."""
import inspect
import unittest

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import gemini_tests as g, htta, observability, pilot


class GeminiTests(unittest.TestCase):
    def test_equal_norm_controls(self):
        for d in g.D_VALUES:
            paired = g.pen_gain(d)
            self.assertEqual(paired[g.TYPES.index("PEN_a")], d)
            self.assertEqual(paired[g.TYPES.index("PEN_b")], -d)
            self.assertEqual(np.count_nonzero(paired), 2 if d else 0)
            for k in range(10):
                a = g.random_gain(d, k)
                np.testing.assert_array_equal(a, g.random_gain(d, k))
                self.assertAlmostEqual(np.linalg.norm(a), np.linalg.norm(paired))

    def test_blind_spot_exact_boundary(self):
        rows = [dict(d=d, direction=name, htta_loss=.1, intact_pct=90.,
                     mean_abs_heading_deg=0.)
                for d in g.D_VALUES for name in ["PEN"]+["random"]*10]
        table = pd.DataFrame(rows)
        chosen = table.d.eq(.4) & table.direction.eq("PEN")
        table.loc[chosen, ["htta_loss", "intact_pct"]] = [.05, 70.]
        scored, verdict = g.test1_decision(table)
        self.assertEqual(verdict, "CONFIRMED")
        self.assertEqual(scored.criterion_met.sum(), 1)
        table.loc[table.d.eq(.4) & table.direction.eq("random"), "htta_loss"] = .05
        self.assertEqual(g.test1_decision(table)[1], "REJECTED")
        table.loc[chosen, ["intact_pct", "mean_abs_heading_deg"]] = [90., 45.]
        table.loc[table.d.eq(.4) & table.direction.eq("random"), "htta_loss"] = .1
        self.assertEqual(g.test1_decision(table)[1], "CONFIRMED")
        self.assertEqual(g.test1_decision(table.iloc[:-1])[1], "INCOMPLETE")

    def test_cue_er_moments_ignore_hold(self):
        with jax.enable_x64():
            tid = jnp.arange(6)
            states = jnp.ones((pilot.T_CUE+3, 2, 6), dtype=jnp.float64)
            cue = jnp.arange(pilot.T_CUE*2., dtype=jnp.float64).reshape(pilot.T_CUE, 2)
            states = states.at[:pilot.T_CUE, :, g.ER].set(cue)
            states = states.at[pilot.T_CUE:, :, g.ER].set(1e6)
            expected = [float(cue.mean()), float(cue.std())]
            np.testing.assert_allclose(g.cue_er_moments(states, tid), expected, atol=1e-12)

    def test_weighted_relative_residual(self):
        with jax.enable_x64():
            ref = jnp.ones(14, dtype=jnp.float64).at[1].set(0.)
            values = ref*2
            residual = np.asarray(g.weighted_residual(values, ref))
            self.assertEqual(residual[1], 0.)
            np.testing.assert_allclose(residual[[0, 6, 12, 13]], [1., np.sqrt(.5), 1., np.sqrt(.5)])
            self.assertAlmostEqual(np.sum(residual**2), 5+3+1+.5)

    def test_exact_repair(self):
        W = np.arange(1., 37.).reshape(6, 6)
        tid = np.arange(6)
        for draw in g.DRAWS:
            shifted, log_d, _ = observability.synthetic_shift(
                W, tid, "R-low", np.random.Generator(np.random.PCG64(40_000+draw)), None, None)
            np.testing.assert_allclose(shifted*np.exp(-log_d)[:, None], W, rtol=1e-14)
            self.assertLess(observability.structural_residual(shifted, W, tid), 1e-10)

    def test_gram_and_smallest_singular_vector(self):
        J = np.vstack((np.diag([1., 1., 1., 1., 1., .01]), np.zeros((6, 6))))
        plus = np.vstack((J, np.eye(6)[g.ER], np.zeros(6)))
        cond, cond_plus, drop, singular, vector, name = g.condition_metrics(J, plus)
        self.assertAlmostEqual(cond, 10000.)
        self.assertAlmostEqual(cond_plus, 1.0001)
        self.assertGreater(drop, 10.)
        self.assertAlmostEqual(singular[-1], .01)
        self.assertEqual(name, "ER")
        self.assertAlmostEqual(abs(vector[g.ER]), 1.)

    def test_anchoring_verdict(self):
        table = pd.DataFrame(dict(draw=range(6), cond_gram_M=100., cond_gram_Mplus=10.,
                                  condition_drop=10., dominant_type="ER"))
        self.assertEqual(g.test3_decision(table), "CONFIRMED")
        table.loc[3, "dominant_type"] = "PEN_a"
        self.assertEqual(g.test3_decision(table), "REJECTED")
        table.loc[3, "dominant_type"] = "ER"
        table.loc[1, "condition_drop"] = 9.99
        self.assertEqual(g.test3_decision(table), "REJECTED")
        self.assertEqual(g.test3_decision(table.iloc[:-1]), "INCOMPLETE")

    def test_raw_prefix_and_ad(self):
        # A tiny six-type sigmoid network, not a trained source.
        with jax.enable_x64():
            params = dict(b=jnp.full(6, -2.), ltau=jnp.zeros(6))
            arrays = dict(fixed_W=jnp.eye(6)*.2, tid=jnp.arange(6),
                          epg=jnp.array([0]), ang=jnp.array([0.]))
            headings = jnp.asarray([-.1, .2])
            gain = jnp.zeros(6)
            raw = g.raw_vector(gain, params, arrays, headings)
            existing = observability.activity_vector(gain, params, arrays, headings, "A")
            np.testing.assert_allclose(raw[:12], existing, rtol=1e-12, atol=1e-12)
            J = np.asarray(g.raw_jacobian(gain, params, arrays, headings, jnp.zeros(6, bool), False))
            old = observability.exact_stats_jacobian(gain, params, arrays, headings, "A")
            self.assertEqual(J.shape, (14, 6))
            np.testing.assert_allclose(J[:12], old, rtol=1e-10, atol=1e-10)

    def test_label_free_paths(self):
        for function in (g.htta_loss, g.augmented_vector, g.augmented_residual, g.cue_er_moments):
            source = inspect.getsource(function)
            for forbidden in ("scoring.measure", "scoring.score", "grid_fit.measure", "read_heading", "grid_fit.CUES"):
                self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
