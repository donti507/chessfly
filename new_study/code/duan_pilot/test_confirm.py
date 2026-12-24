"""Fixed confirmation tests. No network or simulation required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import confirm_design as d, htta_runner as worker, stats, kaggle_grids


def fixture():
    index = pd.MultiIndex.from_product([d.SEEDS, d.MODELS, d.TARGETS, d.METHODS],
                                       names=stats.INDEX)
    frame = index.to_frame(index=False)
    return frame.assign(status="ok", eligible=20, run_label=d.LABEL,
                        intact_pct=frame.condition.map(dict(zip(d.METHODS, [20., 35., 40., 60.]))))


class Confirmation(unittest.TestCase):
    def test_protocol(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker.protocol(root, "H4")
            spec = json.loads((root / "protocol.json").read_text())
            self.assertEqual(spec["seeds"], list(range(10, 20)))
            self.assertEqual(spec["models"], ["C", "Ceq"])
            self.assertEqual(d.PARTS["H3"], ("A", "B"))
            self.assertEqual(spec["targets"], [t for t in worker.grid.TARGETS if t != "mcns_v09"])
            self.assertEqual(spec["methods"], ["no_refit", "CTIN-static", "HTTA-6-meanstd", "oracle"])
            self.assertEqual(spec["settings"][1], dict(model="C", name="Ceq", lr=.01,
                             bias=.5, steps=3000, relative_floor=True, temperature=None, cap=10.))
            self.assertEqual((spec["settle"], spec["updates"], spec["lr"],
                              len(spec["adaptation_rad"]), len(spec["evaluation_rad"])),
                             (50, 200, .03, 16, 32))
            with self.assertRaises(ValueError):
                worker.protocol(root, "H3")

    def test_failure_retained(self):
        with TemporaryDirectory() as tmp, patch.object(
                worker, "source", side_effect=worker.pilot.TrainingFailure("fixture")):
            root = Path(tmp)
            worker.run_seed(root, d.setting("Ceq"), {}, {}, dict.fromkeys(d.TARGETS), 10, None, d)
            rows = pd.read_csv(root / "Ceq/10/summary.csv")
            self.assertEqual(len(rows), 28)
            self.assertTrue(rows.model.eq("Ceq").all())
            self.assertTrue(rows.status.eq("training_failed").all())

    def test_complete(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            results = stats.analyze(fixture(), out)
            self.assertEqual(results.estimate.tolist(), [.5, 5.])
            self.assertEqual(results.lower_95.tolist(), [.5, 5.])
            self.assertTrue(results.success.iloc[0])
            for name, count in zip(("all_fits", "seed_target", "per_target",
                                    "per_seed_stats", "bootstrap", "confirm_stats"),
                                   (1120, 280, 28, 10, 1000, 2)):
                self.assertEqual(len(pd.read_csv(out / (name + ".csv"))), count)

    def test_invalid_inputs(self):
        data = fixture()
        for bad in (data.iloc[1:], pd.concat([data, data.iloc[:1]]),
                    data.replace({"seed": {10: 0}}), data.assign(run_label="v1")):
            with self.assertRaises(ValueError):
                stats.validate(bad)

    def test_gap_boundary_failures_and_secondary(self):
        data = fixture()
        data.loc[3, "intact_pct"] = 25
        data.loc[7, "intact_pct"] = 20
        data.loc[10, ["status", "intact_pct"]] = ["nonfinite", np.nan]
        data.loc[15, ["status", "intact_pct"]] = ["undefined", np.nan]
        data.loc[16:19, ["eligible", "intact_pct"]] = [0, np.nan]
        frame = stats.contrasts(stats.validate(data)).set_index(stats.KEY).reindex(
            pd.MultiIndex.from_product([d.SEEDS, d.MODELS, d.TARGETS], names=stats.KEY))
        self.assertEqual(frame.gap_status.tolist()[:5],
                         ["defined", "below_5pp", "missing_fit", "missing_bound", "missing_bound"])
        self.assertEqual(frame.gap_closed.iloc[0], 4)
        self.assertEqual(frame.paired_pp.iloc[3], 5)
        self.assertTrue(np.isnan(frame.paired_pp.iloc[2]))

    def test_paired_resampling(self):
        x = np.array([[0., 1., 9.], [6., 5., 0.]])
        a, b = stats.estimate(x, x, np.array([[0, 1], [1, 1]]))
        np.testing.assert_allclose(a, [3, 5])
        np.testing.assert_allclose(b, [3.5, 11/3])

    def test_strict_success_and_missing(self):
        frame = stats.contrasts(stats.validate(fixture()))
        result, _ = stats.bootstrap(frame.assign(gap_closed=0.))
        self.assertFalse(result.success.iloc[0])
        result, _ = stats.bootstrap(frame.assign(gap_closed=np.nan))
        self.assertTrue(pd.isna(result.success.iloc[0]))
        self.assertEqual(result.undefined_resamples.iloc[0], 1000)

    def test_cells(self):
        with TemporaryDirectory() as tmp, patch.object(kaggle_grids, "_launch") as launch, \
                patch.object(kaggle_grids.subprocess, "run") as run:
            base = Path(tmp)
            for part in ("H3", "H4"):
                path = base / ("htta_v11_" + part)
                path.mkdir()
                (path / "per_seed.csv").touch()
                kaggle_grids.launch_confirmation(part, base, base)
                self.assertEqual(launch.call_args.args[2], path)
                self.assertEqual(run.call_count, int(part == "H4"))
