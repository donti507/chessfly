"""Synthetic tests for the frozen selection, shared trace and bootstrap."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import (combined_confirm as cb, combined_confirm_runner as run, confirm_design as d,
               duan_baseline as duan, kaggle_grids, search_confirm_design as c,
               search_confirm_fit as old, tta_baselines as b)


def toy():
    return cb.rank_table(pd.DataFrame(dict(candidate=[0,1,2,3,4,5],
        htta_loss=[1.,1.,2.,0.,np.nan,3.],duan_loss=[3.,2.,1.,0.,0.,np.nan],
        finite=True,burst=[False,False,False,True,False,False],collapsed=False,
        **{g:np.arange(6)*.1 for g in cb.GAINS})))


class CombinedTests(unittest.TestCase):
    def test_rank_and_individual_winners(self):
        table = toy()
        selected = cb.select(table,lambda g:(True,False,False))
        self.assertEqual(selected[cb.RANK][1]["selected"],0)
        self.assertEqual(selected[cb.TOP][1]["selected"],2)
        self.assertEqual(selected[c.SEARCH][1]["selected"],0)
        self.assertEqual(selected[duan.SEARCH][1]["selected"],4)
        self.assertFalse(table.loc[3,"eligible"])
        self.assertTrue(np.isnan(table.loc[4,"rank_sum"]))
        self.assertEqual(table.loc[0,"htta_rank"],1)
        self.assertEqual(table.loc[1,"htta_rank"],2)
        # Compare with original strict-less-than selection over the identical draws.
        for method,loss in ((c.SEARCH,"htta_loss"),(duan.SEARCH,"duan_loss")):
            s = c.Selection()
            for row in table.itertuples(index=False):
                s.consider(row.candidate,[getattr(row,k) for k in cb.GAINS],getattr(row,loss),
                           row.finite,row.burst,row.collapsed)
            np.testing.assert_array_equal(selected[method][0],s.result()[0])
            self.assertEqual(selected[method][1]["selected"],s.result()[1]["selected"])

    def test_mean_guard_fallback(self):
        table = toy()
        good = cb.select(table,lambda g:(True,False,False))
        np.testing.assert_allclose(good[cb.MEAN][0],.1)
        bad = cb.select(table,lambda g:(True,True,False))
        np.testing.assert_array_equal(bad[cb.MEAN][0],bad[cb.RANK][0])
        self.assertEqual(bad[cb.MEAN][1]["status"],"fallback")
        empty = cb.select(table.iloc[:0],lambda g:self.fail("unexpected guard"))
        self.assertEqual(empty[cb.RANK][1]["status"],"fallback")
        np.testing.assert_array_equal(empty[cb.MEAN][0],np.zeros(6))

    def test_rank_sum_ties(self):
        table = toy().iloc[:3].copy()
        table["htta_loss"]=[1.,2.,3.]
        table["duan_loss"]=[3.,2.,1.]
        result = cb.select(cb.rank_table(table),lambda g:(True,False,False))
        self.assertEqual(result[cb.RANK][1]["selected"],0)

    def test_shared_objective_matches_existing(self):
        tid=jnp.array([0,0,0,0,1,2,3,4,5])
        arrays=dict(fixed_W=jnp.eye(9)*.1,tid=tid,epg=jnp.arange(4),ang=jnp.arange(4)*jnp.pi/2)
        params=dict(b=jnp.full(6,.1),ltau=jnp.zeros(6))
        cues=jnp.asarray(b.h.ADAPT)
        for model in "AC":
            g=jnp.linspace(-.2,.2,6)
            ref=jnp.full((2,6),.2)
            C=jnp.eye(9)
            h,z,flags=cb.both_losses(g,params,arrays,cues,ref,C,model,1.)
            expected_h,old_flags=old.search_loss(g,params,arrays,cues,ref,model,1.)
            expected_z,duan_flags=duan.objective(g,params,arrays,cues,C,model,1.)
            np.testing.assert_allclose(h,expected_h,rtol=1e-6)
            np.testing.assert_allclose(z,expected_z,rtol=1e-6)
            np.testing.assert_array_equal(flags,old_flags)
            np.testing.assert_array_equal(flags,duan_flags)

    def test_fresh_rng_and_one_sweep(self):
        starts=duan.candidates("C",30,d.TARGETS[0])
        np.testing.assert_array_equal(starts,b.candidates(b.RANDOM,"C",30,d.TARGETS[0]))
        counts={"forward_evals":0}
        table=cb.score_table(starts,lambda g:(float(np.sum(g*g)),float(np.sum(g)),(True,False,False)),counts)
        self.assertEqual(counts["forward_evals"],200)
        self.assertEqual(len(table),200)

    def test_statistics(self):
        table=pd.DataFrame([dict(model=m,seed=s,target=t,method=k,status="ok",
            intact_pct=10+s+(4 if m=="A" else 8)*(k==cb.RANK))
            for m,s,t,k in cb.expected()])
        stats=cb.statistics(table)
        primary=stats.loc[stats.hypothesis.isin(["H4","H5"])]
        self.assertEqual(len(primary),2)
        np.testing.assert_allclose(primary.difference_pp,6.)
        np.testing.assert_allclose(primary.lower_95,6.)
        self.assertTrue(primary.success.all())
        self.assertTrue(stats.loc[stats.hypothesis.eq("secondary"),"success"].isna().all())
        partial=cb.statistics(table[table.model.eq("A")])
        self.assertTrue(partial.loc[partial.model.eq("pooled"),"difference_pp"].isna().all())

    def test_checkpoint_resume(self):
        net=dict(name=d.TARGETS[0],tid=jnp.arange(6),epg=jnp.array([0]),
                 ang=jnp.array([0.]),counts=np.eye(6))
        check=dict(rotation_rad=0.,mirrored=False)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            args=(dest,d.setting("A"),30,net,{},jnp.eye(6),check,jnp.ones((2,6)),"")
            with patch.object(b,"unadapted_norm",return_value=1.),patch.object(
                cb,"both_losses",return_value=(0.,0.,(True,False,False))) as score:
                selected=run.plan(*args)
                self.assertEqual(score.call_count,201)
            self.assertTrue((dest/"candidate_scores.csv").exists())
            with patch.object(cb,"both_losses",side_effect=AssertionError("refit")):
                resumed=run.plan(*args)
            for m in cb.METHODS:
                np.testing.assert_array_equal(resumed[m][0],selected[m][0])
            self.assertEqual(pd.read_csv(dest/"candidate_cost.csv").forward_evals.iat[0],201)

    def test_launcher(self):
        for part in cb.PARTS:
            with patch.object(kaggle_grids,"_launch") as launch:
                kaggle_grids.launch_combined_confirm(part,Path("/code"),Path("/base"))
            self.assertEqual(launch.call_args.args[2],Path("/base/combined_confirm"))
            self.assertEqual(launch.call_args.args[3],19500)


if __name__=="__main__":
    unittest.main()
