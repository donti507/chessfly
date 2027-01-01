"""EXPLORATORY regression checks for the FWD analysis."""
import unittest

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import fw_distance as fw
from .pilot import jax, jnp


class FWDistance(unittest.TestCase):
    def test_hold_finite_difference(self):
        with jax.enable_x64():
            net = dict(N=3, model="A", tid=jnp.zeros(3, dtype=int),
                       epg=jnp.arange(3), ang=jnp.array([-2., 0., 2.]))
            p = fw.pilot.init_params(jax.random.PRNGKey(0), net)
            cues = jnp.array([-.8, .2, 1.])
            W = jnp.array([[.3, .1, 0.], [-.2, .4, .1], [.1, -.2, .8]])
            S = fw.sensitivity(p, net, W, cues)
            loss = jax.jit(lambda w: fw.pilot.loss(p, dict(net, fixed_W=w), cues))
            h = 1e-5
            fd = np.empty_like(S)
            for i, j in np.ndindex(W.shape):
                d = jnp.zeros_like(W).at[i, j].set(h)
                fd[i, j] = abs(loss(W+d) - loss(W-d)) / (2*h)
            self.assertGreater(S.max(), .01)
            np.testing.assert_allclose(S, fd, rtol=1e-5, atol=1e-8)

    def test_gather_and_normalization(self):
        S = np.array([[1., 2.], [3., 0.]])
        W = np.array([[1., -2.], [0., 3.]])
        T = np.arange(9).reshape(3, 3)
        self.assertEqual(fw.distance(S, W, T, [2, 0]), (7+16+6)/5)
        self.assertEqual(fw.distance(S, W, T, [0, 0]), 1.)
        with self.assertRaises(ValueError):
            fw.distance(S, W*0, T, [0, 1])

    def test_screen_keys(self):
        data = pd.concat([fw.INDEX.to_frame(index=False).assign(
            method=m, model="A", intact_pct=i) for i, m in enumerate(fw.METHODS)])
        wide = fw.outcomes(data.sample(frac=1, random_state=0), "A")
        self.assertEqual(wide.shape, (70, 2))
        np.testing.assert_array_equal(wide["HTTA-search"], 1.)
        for invalid in (data.iloc[1:], pd.concat([data, data.iloc[:1]]),
                        data.assign(intact_pct=np.nan), data.assign(model="C")):
            with self.assertRaises(ValueError):
                fw.outcomes(invalid, "A")

    def test_paired_ranks(self):
        rng = np.random.default_rng(1)
        frame = pd.DataFrame(dict(fwd=rng.random(70), type_distance=np.tile(np.arange(7), 10),
                                  none=rng.integers(10, size=70)), index=fw.INDEX)
        def pair(rows):
            return np.array([spearmanr(rows[k], -rows.none).statistic
                             for k in ("fwd", "type_distance")])
        pooled, within, delta = fw.compare(frame.sample(frac=1, random_state=1), "none")
        np.testing.assert_allclose(pooled, pair(frame))
        np.testing.assert_allclose(within, [pair(frame.loc[s]) for s in range(10)], atol=1e-14)
        self.assertEqual(delta.shape, (2000,))
        draws = np.random.default_rng(11019).integers(10, size=(2000, 10))
        for i in [0, 1, 1999]:
            a, b = pair(pd.concat([frame.loc[s] for s in draws[i]]))
            self.assertAlmostEqual(delta[i], a-b)

    def test_archive_members(self):
        from io import BytesIO
        from zipfile import ZipFile
        with ZipFile(BytesIO(), "w") as archive:
            archive.writestr("run/screens_jan/per_case.csv", b"model,seed")
            archive.writestr("other/per_case.csv", b"wrong")
            with fw.member(archive, "per_case.csv") as data:
                self.assertEqual(data.read(), b"model,seed")
            archive.writestr("screens_jan/per_case.csv", b"duplicate")
            with self.assertRaises(ValueError):
                fw.member(archive, "per_case.csv")

    def test_primary_only(self):
        from unittest.mock import patch
        frame = pd.DataFrame({"model": ["A", "C"]})
        def result(diff, low):
            return ((diff, 0.), np.zeros((10, 2)), np.full(2000, low))
        for diff, low, decision in [(.10, .01, "PASS"), (.099, .01, "REJECTED"),
                                    (.2, 0., "REJECTED")]:
            others = result(.3, .1) if decision == "REJECTED" else result(-.2, -.3)
            with patch.object(fw, "compare", side_effect=[result(diff, low)] + [others]*3):
                report = fw.summary(frame)
            self.assertEqual(report.count("Primary decision"), 1)
            self.assertIn("Primary decision " + decision, report)

    def test_constant_outcome(self):
        x = np.arange(21.).reshape(3, 7)
        x[2] = 0.
        self.assertTrue(np.isnan(fw.correlations(x)).all())

    def test_zero_eligible_secondary(self):
        data = pd.concat([fw.INDEX.to_frame(index=False).assign(
            method=m, model="C", intact_pct=50., eligible_cues=20) for m in fw.METHODS])
        data.loc[data.seed.eq(0), ["intact_pct", "eligible_cues"]] = [np.nan, 0]
        wide = fw.outcomes(data, "C")
        self.assertEqual(len(wide), 70)
        self.assertTrue(wide.loc[0].isna().all().all())
        for invalid in (data.iloc[1:], data.assign(eligible_cues=1)):
            with self.assertRaises(ValueError):
                fw.outcomes(invalid, "C")
        with self.assertRaises(ValueError):
            fw.outcomes(data.assign(model="A"), "A")
