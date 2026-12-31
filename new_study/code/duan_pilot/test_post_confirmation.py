"""Small synthetic tests of candidate selection, held-out evaluation and pairing."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import post_confirmation as p, search_confirm_design as c, tta_baselines as b, confirm_design as d, kaggle_grids


class PostConfirmationTests(unittest.TestCase):
    def test_exact_candidates_and_winner_verification(self):
        starts = b.candidates(b.RANDOM, "C", 20, d.TARGETS[0])
        index = 0

        def score(g):
            nonlocal index
            i = index
            index += 1
            return float(i), (True, i == 0, i == 1)

        scores, winner = p.score_candidates(starts, score)
        self.assertEqual(len(scores), 200)
        self.assertEqual(winner[1]["selected"], 2)
        np.testing.assert_array_equal(winner[0], starts[2])
        self.assertEqual(p.verify_winner(winner, winner), 0.)
        with self.assertRaisesRegex(ValueError, "winner mismatch"):
            p.verify_winner(winner, (starts[3], dict(winner[1], selected=3)))
        top, deciles = p.candidate_groups(scores)
        self.assertEqual(top, list(range(2, 12)))
        self.assertEqual(len(deciles), 10)
        self.assertTrue(all(scores.eligible.iloc[i] for i in deciles))

    def test_fallback_and_ties(self):
        starts = np.zeros((200,6))
        scores, winner = p.score_candidates(starts, lambda g: (0., (True, False, True)))
        self.assertEqual(winner[1]["status"], "fallback")
        self.assertEqual(p.candidate_groups(scores), ([], []))
        np.testing.assert_array_equal(winner[0], np.zeros(6))
        scores, winner = p.score_candidates(starts, lambda g: (1., (True, False, False)))
        self.assertEqual(winner[1]["selected"], 0)

    def test_structural_prior_seed_and_bounds(self):
        gain = np.array([-1.5,-1.,-.3,.3,1.,1.5])
        starts = p.structural_candidates(gain, "C", 20, d.TARGETS[2])
        rng = np.random.Generator(np.random.PCG64([11019,20,d.MODELS.index("C"),2,p.METHOD_INDEX]))
        expected = np.vstack([gain,np.clip(rng.uniform(gain-.75,gain+.75,(199,6)),-1.5,1.5)])
        np.testing.assert_array_equal(starts, expected)
        self.assertTrue((abs(starts) <= 1.5).all())
        self.assertTrue((abs(starts-gain) <= .75+1e-12).all())
        self.assertNotEqual(p.METHOD_INDEX, b.METHODS.index(b.RANDOM)+1)

    def test_candidate_summary(self):
        rows = pd.DataFrame(dict(candidate=np.arange(20),loss=np.arange(20),
                                 intact_pct=100-np.arange(20),**{k: np.arange(20)*.1 for k in p.GAINS}))
        summary = p.candidate_summary(rows, list(range(10)),list(range(10,20)))
        self.assertAlmostEqual(summary["top_spearman"], -1.)
        self.assertAlmostEqual(summary["decile_spearman"], -1.)
        self.assertAlmostEqual(summary["top_within_5pp"], .6)
        self.assertGreater(summary["top_gain_distance_mean"], 0.)
        rows.loc[:9,"intact_pct"] = np.nan
        self.assertTrue(np.isnan(p.candidate_summary(rows,list(range(10)),list(range(10,20)))["top_spearman"]))

    def test_fit_checkpoint_precedes_evaluation_and_reuses_scores(self):
        starts = b.candidates(b.RANDOM,"A",20,d.TARGETS[0])
        objective = lambda g: (float(np.sum(g*g)),(True,False,False))
        saved = p.score_candidates(starts,objective)[1]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            maker = lambda counts: objective
            scores,gain,meta = p.fit_candidates(dest,starts,maker,saved)
            self.assertEqual(meta["forward_evals"],200)
            self.assertTrue((dest/"selection.npz").exists())
            with patch.object(p,"score_candidates",side_effect=RuntimeError("should not refit")):
                again = p.fit_candidates(dest,starts,maker,saved)
            np.testing.assert_array_equal(gain,again[1])
            self.assertEqual(meta["selected"],again[2]["selected"])
            self.assertEqual(len(scores),200)

    def test_case_evaluation_after_verified_selection(self):
        target = d.TARGETS[0]
        setting = d.setting("A")
        starts = b.candidates(b.RANDOM, "A", 20, target)
        def objective(g):
            return float(np.sum(np.asarray(g, dtype=np.float32)**2)), (True,False,False)
        winner = p.score_candidates(starts,objective)[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"confirmation"
            dest = root/"B4"
            dest.mkdir()
            path = folder/target/c.SEARCH/"selection.npz"
            path.parent.mkdir(parents=True)
            path.touch()
            (folder/"source.npz").touch()
            (folder/"own.npz").touch()
            W = np.eye(6)
            net = dict(name=target,tid=np.arange(6),epg=np.array([0]),ang=np.array([0.]))
            check = dict(rotation_rad=0.,mirrored=False,target_to_source=list(range(6)))
            reference = dict(moments=np.ones((2,6)))
            def evaluate(*args):
                self.assertTrue((dest/"selection.npz").exists())
                return dict(intact_pct=75.,status="ok",evaluation_forward_evals=1,
                            evaluation_seconds=.01,**dict(zip(p.GAINS,args[1])))
            with patch.object(p.cf,"load_selection",return_value={200:winner}), \
                 patch.object(p.b,"unadapted_norm",return_value=1.), \
                 patch.object(p.adapt,"search_loss",side_effect=lambda g,*args: objective(g)), \
                 patch.object(p,"evaluate_once",side_effect=evaluate) as evaluated:
                p.run_case(dest,folder,setting,20,net,W,check,{},W,np.arange(6),[],reference,"",True)
                self.assertGreaterEqual(evaluated.call_count,10)
                result = pd.read_csv(dest/"candidates.csv")
                self.assertEqual(len(result),evaluated.call_count)
                self.assertEqual(int(result.top.sum()),10)
                self.assertEqual(int(result.decile.sum()),10)
                mismatch = root/"mismatch"
                mismatch.mkdir()
                evaluated.reset_mock()
                wrong = (starts[0],dict(winner[1],selected=-1))
                with patch.object(p.cf,"load_selection",return_value={200:wrong}):
                    with self.assertRaisesRegex(ValueError,"winner mismatch"):
                        p.run_case(mismatch,folder,setting,20,net,W,check,{},W,np.arange(6),[],reference,"",True)
                self.assertEqual(evaluated.call_count,0)

    def test_x6_case_fallback(self):
        target = d.TARGETS[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"confirmation"
            dest = root/"XS"
            folder.mkdir()
            dest.mkdir()
            (folder/"source.npz").touch()
            (folder/"own.npz").touch()
            W = np.eye(6)
            net = dict(name=target,tid=np.arange(6),epg=np.array([0]),ang=np.array([0.]))
            check = dict(rotation_rad=0.,mirrored=False,target_to_source=list(range(6)))
            def evaluate(*args):
                self.assertTrue((dest/"selection.npz").exists())
                np.testing.assert_array_equal(args[1], np.zeros(6))
                return dict(intact_pct=75.,status="ok",evaluation_forward_evals=1,
                            evaluation_seconds=.01,**dict(zip(p.GAINS,args[1])))
            with patch.object(p,"evaluate_once",side_effect=evaluate):
                p.run_case(dest,folder,d.setting("A"),20,net,W,check,{},W,np.arange(6),[],{},
                           "unavailable moments",False)
            result = pd.read_csv(dest/"status.csv").iloc[0]
            self.assertEqual(result.status,"fallback")
            self.assertEqual(result.intact_pct,75.)
            self.assertEqual(result.forward_evals,0)
            with np.load(dest/"fit.npz",allow_pickle=False) as data:
                np.testing.assert_array_equal(data["log_gain"],np.zeros(6))

    def test_paired_statistics_and_launcher(self):
        rows = [dict(model=m,seed=s,target=t,method=method,intact_pct=rate)
                for m in "AC" for s in c.SEEDS for t in d.TARGETS
                for method,rate in ((p.X6,80),(c.SEARCH,75),(c.STRUCTURAL,70))]
        stats = p.paired_statistics(pd.DataFrame(rows),True,True)
        pooled = stats[(stats.model == "pooled") & (stats.target == "all")]
        self.assertEqual(set(pooled.difference_pp),{5.,10.})
        self.assertTrue((pooled.lower_95 == pooled.upper_95).all())
        self.assertNotIn("success",stats)
        self.assertNotIn("hypothesis",stats)
        partial = p.paired_statistics(pd.DataFrame(rows),False,True)
        self.assertTrue(np.isnan(partial.loc[(partial.model == "pooled") &
                                       (partial.comparator == c.SEARCH),"difference_pp"]).all())
        with patch.object(kaggle_grids,"_launch") as launch:
            for part in ("TH_A","TH_C","CAND_A","CAND_C","XS_A","XS_C"):
                kaggle_grids.launch_post_confirmation(part,Path("code"),Path("out"))
                self.assertEqual(launch.call_args.args[3],19500)
                self.assertIn("search_confirm",launch.call_args.args[-1][-1])
                self.assertEqual(launch.call_args.args[4], "duan_pilot.theory_check" if part.startswith("TH")
                                 else "duan_pilot.post_confirmation")


if __name__ == "__main__":
    unittest.main()
