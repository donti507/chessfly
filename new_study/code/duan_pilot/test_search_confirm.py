"""Synthetic selection and paired-statistics tests; no research runs."""
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from . import search_confirm_design as c, kaggle_grids as kg


class ConfirmationTests(unittest.TestCase):
    def test_guard_recovery_and_fallback(self):
        choice = c.Selection()
        choice.consider(0, np.zeros(6), 0., True, True, False)
        choice.consider(1, np.ones(6), .3, True, False, False)
        choice.consider(2, np.ones(6)*2, .1, True, False, True)
        gain, meta = choice.result()
        self.assertEqual(meta["selected"], 1)
        self.assertEqual(meta["burst_rejections"], 1)
        self.assertEqual(meta["collapse_rejections"], 1)
        np.testing.assert_array_equal(gain, np.ones(6))
        choice = c.Selection()
        choice.consider(0, np.ones(6), 0., True, True, True)
        gain, meta = choice.result()
        self.assertEqual(meta["status"], "fallback")
        np.testing.assert_array_equal(gain, np.zeros(6))

    def test_prefixes(self):
        starts = np.repeat(np.arange(200)[:,None], 6, axis=1)
        calls = []
        def score(g):
            i = int(g[0])
            calls.append(i)
            return -i, (True, i < 25, i == 99)
        chosen = c.prefixes(starts, score)
        self.assertEqual(calls, list(range(200)))
        self.assertEqual(chosen[25][1]["status"], "fallback")
        self.assertEqual([chosen[n][1]["selected"] for n in c.BUDGETS], [-1,49,98,199])

    def test_paired_equal_models_and_fallback(self):
        rows = []
        for model in ("A", "C"):
            for seed in c.SEEDS:
                for target in ("x", "y") if model == "A" else ("x",):
                    for method in c.BASE_METHODS:
                        rate = {c.PLAIN: 20, c.SEARCH: 30 if model == "A" else 50,
                                c.STABLE: 40, c.CORAL: 25, c.ORACLE: 80}[method]
                        rows.append(dict(model=model, seed=seed, target=target, method=method,
                                         intact_pct=rate, status="fallback" if method==c.PLAIN else "ok"))
        table = pd.DataFrame(rows)
        stats = c.statistics(table, complete=True).set_index("hypothesis")
        self.assertAlmostEqual(stats.loc["H1", "difference_pp"], 20)
        self.assertAlmostEqual(stats.loc["H1", "lower_95"], 20)
        self.assertTrue(stats.loc["H1", "success"])
        self.assertAlmostEqual(stats.loc["H2", "difference_pp"], 0)
        self.assertFalse(stats.loc["H2", "success"])
        self.assertEqual(stats.loc["H1", "draws"], 2000)
        partial = c.statistics(table[table.model.eq("A")]).set_index("hypothesis")
        self.assertTrue(np.isnan(partial.loc["H1", "lower_95"]))

    def test_launch(self):
        with patch.object(kg, "_launch") as launch:
            kg.launch_search_confirm("CF_A", Path("."), Path("/tmp"))
            self.assertEqual(launch.call_args.args[3], 19500)
            self.assertEqual(launch.call_args.args[2], Path("/tmp/search_confirm"))
            kg.launch_search_confirm("CF_C", Path("."), Path("/tmp"))
            self.assertEqual(launch.call_args.args[0], "CF_C")


if __name__ == "__main__":
    unittest.main()
