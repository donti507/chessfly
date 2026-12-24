"""Static and synthetic tests. No network training or trajectories."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import principle_runner as r, kaggle_grids as kg
from . import principle as p, confirm_design as d
import numpy as np
import pandas as pd


def params():
    return dict(lw0=np.array(0.), ltau=np.zeros(6), b=np.zeros(6), Z=np.zeros((6, 6)))


def fake_control(lost=False):
    return dict(diverged=False, lost200=lost, profile=np.eye(16)[0],
                change=0., native_change=0., epg_norm_ratio=1., cue_off_norm=1.,
                min_epg_norm_ratio=1., max_epg_norm_ratio=1., start_norm=1.)


class Principle(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        token = r.worker.LABEL.set(p.LABEL)
        self.addCleanup(r.worker.LABEL.reset, token)
        guard = patch.object(r.pilot, "run", side_effect=AssertionError("unexpected simulation"))
        guard.start()
        self.addCleanup(guard.stop)
        self.net = dict(name="hemibrain", N=6, types=np.array(r.pilot.TYPES), tid=np.arange(6),
                        C=np.eye(6), sgn=np.ones(6), epg=np.array([0]), ang=np.zeros(1),
                        angles=np.zeros(1), counts=np.eye(6))
        self.targets = {t: dict(self.net, name=t) for t in p.FLIES}
        self.checks = {t: dict(status="aligned", rotation_rad=0., mirrored=False,
                               target_to_source=list(range(6))) for t in p.FLIES}

    def test_design_and_freeze(self):
        for part, count in (("P1", 120), ("P2", 270)):
            jobs = r.jobs(part)
            self.assertEqual(len(jobs)*len(r.conditions(part)), count)
            self.assertEqual(set(seed for _, seed in jobs), set(range(10, 20)))
            self.assertEqual(len(set(jobs)), len(jobs))
            r.freeze(self.root/part, part, [])
            spec = json.loads((self.root/part/"protocol.json").read_text())
            self.assertEqual(spec["label"], "PRINCIPLE v1, fixed before results")
            self.assertEqual(spec["settle"], 50)
            self.assertEqual(len(spec["headings"]), 32)
            with self.assertRaises(ValueError):
                r.freeze(self.root/part, part, [self.root])
        self.assertEqual(p.PARTS["P2"], ("A", "C", "Ceq"))
        self.assertEqual(p.COARSE, ("original", "coarse_8", "coarse_16"))

    def test_signed_block_including_zeros(self):
        W = np.array([[1., -3., 0.], [0., 0., -2.], [3., 5., 7.]])
        actual = p.coarse(W, np.array([4, 4, 10]))
        np.testing.assert_allclose(actual, [[-.5, -.5, -1], [-.5, -.5, -1], [4, 4, 7]])
        np.testing.assert_array_equal(p.coarse(actual, np.array([4, 4, 10])), actual)

    def test_angles(self):
        A = np.zeros((6, 6))
        A[2, 0] = A[3, 1] = A[4, 0] = A[5, 1] = 1
        net = dict(counts=A, types=np.repeat(["EPG", "PEG", "ER"], 2),
                   tid=np.repeat([0, 2, 5], 2), angles=np.array([0., -.2]))
        for n in p.BINS:
            np.testing.assert_array_equal(p.groups(net, n), [0, n-1, 2*n, 3*n-1, 5*n, 5*n])

    def test_distances(self):
        pairs = np.array([1, 0, 2, 3, 4, 5, 1])
        target = dict(tid=pairs, C=2*self.net["C"][np.ix_(pairs, pairs)])
        checks = {t: dict(status="skipped", reason="missing type") for t in d.TARGETS}
        checks["fafb"] = dict(status="aligned", target_to_source=pairs)
        rows = list(p.distances(self.net, {"fafb": target}, checks))
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[0]["neuron_distance"], 1.)
        self.assertEqual(rows[0]["type_distance"], p.grid.distance(self.net, target)["distance"])
        self.assertEqual(rows[0]["distinct_sources"], 6)
        self.assertTrue(all(x["reason"] == "missing type" for x in rows[1:]))

    def test_one_shared_objective_no_held_out(self):
        nets = dict(self.targets, hemibrain=self.net)
        for held in p.FLIES:
            seen = []
            theta = object()
            def loss(params, net, cues):
                self.assertIs(params, theta)
                seen.append(net["name"])
                return len(seen)**2
            with (patch.object(r.fit, "make_update", side_effect=lambda net, objective: objective),
                  patch.object(r.pilot, "loss", side_effect=loss)):
                obj = r.mct_update(d.setting("Ceq"), held, nets)
                self.assertAlmostEqual(obj(theta, None), 14/3)
                self.assertEqual(set(seen), set(nets)-{held})
        with self.assertRaises(ValueError):
            r.mct_update(d.setting("B"), "fafb", nets)

    def test_source_reuse_and_identity(self):
        folder = self.root/"htta_v11_H4/Ceq/10"
        folder.mkdir(parents=True)
        cache = r.Confirmation([folder.parents[1]])
        np.savez(folder/"source.npz", model="Ceq", seed=10, run_label=d.LABEL, **params())
        with patch.object(r.fit, "train", side_effect=AssertionError("unexpected training")):
            _, origin = r.fitted(self.root/"own", d.setting("Ceq"), self.net, 10, None, cache)
            self.assertEqual(origin, "confirmation")
            np.savez(folder/"source.npz", model="C", seed=10, run_label=d.LABEL, **params())
            with self.assertRaises(ValueError):
                cache.source("Ceq", 10, 6)

    def test_p1_fallback_and_resume(self):
        exp = r.Experiment(self.root, d.setting("A"), self.net, {}, {}, r.Confirmation([]))
        own = [fake_control(True)] + [fake_control()]*31
        other = [fake_control()]*32
        with (patch.object(r.fit, "train", return_value=params()) as train,
              patch.object(r.fit, "measure", side_effect=[(own, None), (other, None), (other, None)]),
              patch.object(r, "jobs", return_value=[(exp.setting, 10)])):
            exp.run("P1", 10)
            exp.run("P1", 10)
            train.assert_called_once()
            r.collect(self.root, "P1")
        data = pd.read_csv(self.root/"per_seed.csv")
        self.assertEqual(set(data.origin), {"retrained_hemibrain"})
        self.assertEqual(data.eligible.tolist(), [31]*3)
        self.assertEqual(len(pd.read_csv(self.root/"results.csv")), 96)

    def test_mct_own_eligibility_and_cached_comparisons(self):
        root = self.root/"htta_v11_H3"
        root.mkdir()
        pd.DataFrame([dict(condition=method, model="A", target=t, seed=10, run_label=d.LABEL,
                           reason="fixture", status="training_failed")
                      for t in p.FLIES for method in p.BASELINES]).to_csv(root/"per_seed.csv", index=False)
        exp = r.Experiment(self.root, d.setting("A"), self.net, self.targets, self.checks,
                           r.Confirmation([root]))
        own = [fake_control(True)]*3 + [fake_control()]*29
        other = [fake_control()]*32
        with (patch.object(r.fit, "train", return_value=params()) as train,
              patch.object(r.fit, "measure", side_effect=[(own, np.zeros(1)), (other, None)]*3),
              patch.object(r, "jobs", return_value=[(exp.setting, 10)])):
            exp.run("P2", 10)
            r.collect(self.root, "P2")
            self.assertEqual(train.call_count, 3)
        table = pd.read_csv(self.root/"per_seed.csv")
        self.assertEqual(table.loc[table.condition.eq("MCT"), "eligible"].tolist(), [29]*3)
        self.assertEqual(len(pd.read_csv(self.root/"failures.csv")), 6)

    def test_missing_comparator_fallback(self):
        exp = r.Experiment(self.root, d.setting("Ceq"), self.net, self.targets, self.checks,
                           r.Confirmation([]))
        exp.seed = 11
        controls = [fake_control()]*32
        fake = (params(), np.eye(6), np.ones((2,6)), controls)
        with (patch.object(exp, "source", return_value=fake),
              patch.object(r.worker, "optimize", return_value=(np.zeros(6), 0.)) as opt,
              patch.object(r.fit, "measure", return_value=(controls, np.zeros(1)))):
            exp.origin = "confirmation"
            for method in p.BASELINES:
                (table, rows), origin = exp.comparator("fafb", method, self.root/method)
                self.assertEqual(origin, "recomputed_from_confirmation")
                self.assertEqual(table.status.iat[0], "ok")
                self.assertEqual(len(rows), 32)
            opt.assert_called_once()
            self.assertEqual(opt.call_args.args[1:3], (d.HTTA, "C"))

    def test_confirmation_csv_reuses_only_the_requested_fit(self):
        root = self.root/"htta_v11_H4"
        root.mkdir()
        rows = []
        for model in ("C", "Ceq"):
            for seed in (10, 11):
                for method in p.BASELINES:
                    controls = [fake_control()]*32
                    _, detail = r.scored(method, controls, controls)
                    rows.append(detail.assign(model=model, seed=seed, target="mcns", run_label=d.LABEL))
        pd.concat(rows).to_csv(root/"results.csv", index=False)
        cache = r.Confirmation([root])
        exp = r.Experiment(self.root, d.setting("Ceq"), self.net, self.targets, self.checks, cache)
        exp.seed = 11
        with patch.object(exp, "source", side_effect=AssertionError("unexpected recomputation")):
            (table, data), origin = exp.comparator("mcns", d.HTTA, self.root/"unused")
        self.assertEqual(origin, "confirmation_results")
        self.assertEqual(table.eligible.iat[0], 32)
        self.assertEqual(len(data), 32)
        self.assertTrue((data.model.eq("Ceq") & data.seed.eq(11) & data.condition.eq(d.HTTA)).all())
        self.assertIsNone(cache.comparison("Ceq", 11, "banc", d.HTTA))

    def test_training_failure_is_persisted(self):
        exp = r.Experiment(self.root, d.setting("C"), self.net, {}, {}, r.Confirmation([]))
        with (patch.object(r.fit, "train", side_effect=r.pilot.TrainingFailure("fixture")) as train,
              patch.object(r, "jobs", return_value=[(exp.setting, 10)])):
            exp.run("P1", 10)
            exp.run("P1", 10)
            r.collect(self.root, "P1")
            train.assert_called_once()
        data = pd.read_csv(self.root/"failures.csv")
        self.assertEqual(len(data), 3)
        self.assertTrue(data.status.eq("training_failed").all())
        self.assertTrue(data.reason.str.contains("retrained_hemibrain").all())
        self.assertTrue(pd.read_csv(self.root/"summary.csv").intact_pct.isna().all())

    def test_cells(self):
        cells = json.loads(Path(__file__).with_name("principle.ipynb").read_text())["cells"]
        self.assertEqual(len(cells), 2)
        root = self.root/"htta_v11_H4"
        root.mkdir()
        with patch.object(kg, "_launch") as launch:
            for cell, part in zip(cells, ("P1", "P2")):
                code = "".join(cell["source"])
                compile(code, part, "exec")
                self.assertIn(f'launch_principle("{part}"', code)
                kg.launch_principle(part, self.root, self.root)
                args = launch.call_args.args
                self.assertLess(args[3], 6*3600)
                self.assertEqual(args[-1], ["--confirmation", str(root)])
