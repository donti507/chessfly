"""Synthetic verification without running any research fits."""
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from . import (confirm_design as d, duan_baseline as duan, duan_baseline_runner as run,
               kaggle_grids, search_confirm_design as c, tta_baselines as b, pilot)


class DuanTests(unittest.TestCase):
    def test_self_consistency_and_wrap(self):
        angles = jnp.arange(4)*jnp.pi/2
        held = jnp.tile(jnp.array([1.,0.,0.,0.]), (4,2,1))
        drift = held.at[2:,:,:].set(jnp.array([0.,1.,0.,0.]))
        np.testing.assert_array_equal(duan.stability_terms(held, jnp.arange(4), angles), [0.,0.])
        self.assertTrue(all(float(v)>0 for v in duan.stability_terms(drift,jnp.arange(4),angles)))
        self.assertAlmostEqual(float(duan.wrap(jnp.array(2*np.pi-.2))), -.2, places=5)

    def test_no_external_reference_or_labels(self):
        self.assertEqual(list(inspect.signature(duan.loss_terms).parameters),
                         ["states","gain","tid","epg","angles","C"])
        self.assertEqual(list(inspect.signature(duan.objective).parameters),
                         ["gain","params","arrays","cues","C","model","m0"])
        states = jnp.ones((4,2,6)).at[:,:,0].set(3.)
        g = jnp.zeros(6)
        args = states,g,jnp.arange(6),jnp.arange(4),jnp.arange(4)*jnp.pi/2,jnp.ones((6,6))
        with patch.object(b,"references",side_effect=AssertionError("source reference")), \
             patch.object(pilot,"loss",side_effect=AssertionError("supervised target")), \
             patch.object(run.fit,"CUES",np.full(32,np.nan)):
            actual = duan.loss_terms(*args)
        np.testing.assert_array_equal(actual,duan.loss_terms(*args))
        self.assertTrue(np.isfinite(actual).all())

    def test_candidate_draws(self):
        for model in "AC":
            for seed in c.SEEDS:
                for target in d.TARGETS:
                    expected = b.candidates(b.RANDOM,model,seed,target)
                    exact = np.random.Generator(np.random.PCG64(
                        [11019,seed,d.MODELS.index(model),d.TARGETS.index(target),b.METHODS.index(b.RANDOM)+1]))
                    np.testing.assert_array_equal(duan.candidates(model,seed,target),expected)
                    np.testing.assert_array_equal(expected,exact.uniform(-1.5,1.5,(200,6)))

    def test_search_guards_fallback_cost(self):
        arrays = dict(fixed_W=jnp.eye(6),tid=jnp.arange(6))
        args = ("A",20,d.TARGETS[0],{},arrays,jnp.zeros(16),jnp.eye(6))
        flags = (True,False,True)
        with patch.object(b,"unadapted_norm",return_value=1.), \
             patch.object(duan,"objective",return_value=(0.,flags)):
            gain, meta = duan.adapt(duan.SEARCH,*args)
        np.testing.assert_array_equal(gain,np.zeros(6))
        self.assertEqual(meta["status"],"fallback")
        self.assertEqual(meta["collapse_rejections"],200)
        self.assertEqual(meta["forward_evals"],200)
        self.assertEqual(meta["backward_evals"],0)
        self.assertEqual(meta["preparation_forward_evals"],1)

    def test_adam_matched_cost_and_selection(self):
        arrays = dict(fixed_W=jnp.eye(6),tid=jnp.arange(6))
        args = ("C",20,d.TARGETS[0],{},arrays,jnp.zeros(16),jnp.eye(6))
        def step(u,state,i,*unused):
            return u+.001,state,200.-i,jnp.array([True,False,False,True])
        with patch.object(b,"unadapted_norm",return_value=1.), \
             patch.object(duan,"matched_step",side_effect=step), \
             patch.object(duan,"matched_objective",return_value=(-1.,(True,False,False))):
            gain, meta = duan.adapt(duan.ADAM,*args)
        self.assertEqual(meta["selected"],200)
        self.assertEqual((meta["forward_evals"],meta["backward_evals"]),(201,200))
        np.testing.assert_allclose(gain,1.5*np.tanh(.2),atol=1e-6)

    def test_real_objective_gradients(self):
        tid = jnp.array([0,0,0,0,1,2,3,4,5])
        arrays = dict(fixed_W=jnp.eye(9)*.1,tid=tid,epg=jnp.arange(4),ang=jnp.arange(4)*jnp.pi/2)
        params = dict(b=jnp.full(6,.1),ltau=jnp.zeros(6))
        for model in "AC":
            args = params,arrays,jnp.asarray(b.h.ADAPT),jnp.eye(9),model,1.
            (loss,flags), grad = jax.value_and_grad(duan.matched_objective,has_aux=True)(jnp.zeros(6),*args)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(np.isfinite(grad).all())
            self.assertTrue(bool(flags[0]))

    def test_bootstrap_exact_conventions(self):
        rows = [dict(model=m,seed=s,target=t,method=method,status="ok",
                     intact_pct=10+s+(4 if m=="A" else 8)*(method in duan.METHODS))
                for m in "AC" for s in c.SEEDS for t in d.TARGETS
                for method in (*duan.METHODS,*run.COMPARATORS)]
        table = pd.DataFrame(rows)
        stats = run.paired_statistics(table)
        pooled = stats.loc[stats.model.eq("pooled") & stats.target.eq("all")]
        self.assertEqual(len(pooled),6)
        np.testing.assert_allclose(pooled.difference_pp,6.)
        np.testing.assert_allclose(pooled.lower_95,6.)
        np.testing.assert_allclose(pooled.upper_95,6.)
        self.assertTrue(pooled.draws.eq(2000).all())
        self.assertFalse({"hypothesis","success"} & set(stats.columns))
        incomplete = run.paired_statistics(table[table.model.eq("A")])
        self.assertTrue(incomplete.loc[incomplete.model.eq("pooled"),"difference_pp"].isna().all())

    def test_selection_checkpoint_resume(self):
        setting = d.setting("A")
        net = dict(name=d.TARGETS[0], tid=jnp.arange(6), epg=jnp.array([0]),
                   ang=jnp.array([0.]), counts=np.eye(6))
        check = dict(rotation_rad=0.,mirrored=False)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            winner = (np.ones(6),dict(status="ok",selected=3,forward_evals=200))
            with patch.object(duan,"adapt",return_value=winner) as adapt:
                first = run.selected(dest,duan.SEARCH,setting,20,net,{},jnp.eye(6),check)
                self.assertEqual(adapt.call_count,1)
                self.assertEqual(len(adapt.call_args.args),8)
            with patch.object(duan,"adapt",side_effect=AssertionError("refit")):
                second = run.selected(dest,duan.SEARCH,setting,20,net,{},jnp.eye(6),check)
            np.testing.assert_array_equal(first[0],second[0])
            self.assertEqual(first[1],second[1])
            with self.assertRaisesRegex(ValueError,"identity mismatch"):
                run.selected(dest,duan.SEARCH,setting,21,net,{},jnp.eye(6),check)

    def test_launcher_budget_only(self):
        with patch.object(kaggle_grids,"_launch") as launch:
            kaggle_grids.launch_duan_baseline("DUAN_C",Path("/code"),Path("/base"))
        args = launch.call_args.args
        self.assertEqual(args[2],Path("/base/duan_baseline"))
        self.assertEqual(args[3],19500)
        self.assertEqual(args[-1],("--confirmation","/base/search_confirm"))


if __name__ == "__main__":
    unittest.main()
