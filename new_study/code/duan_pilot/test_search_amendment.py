"""Amendment unit tests use synthetic arrays and mocked optimization, never research data."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from . import search_confirm_design as c, search_confirm_fit as f
from . import search_confirm_runner as r, kaggle_grids as kg


class AmendmentTests(unittest.TestCase):
    def test_matched_bounds_and_start_seeds(self):
        starts = c.multistart(20, 2, 4)
        expected = np.random.default_rng([11019,20,2,4,c.METHODS.index(c.MULTI)])
        np.testing.assert_array_equal(starts[0], np.zeros(6))
        np.testing.assert_array_equal(starts[1:], expected.uniform(-1.5,1.5,(2,6)))
        np.testing.assert_allclose(1.5*np.tanh(c.initial_u(starts)), starts,
                                   rtol=0, atol=4*np.finfo(float).eps)
        self.assertTrue(np.all(np.abs(1.5*jnp.tanh(jnp.array([-100.,100.]))) <= 1.5))
        self.assertFalse(np.array_equal(starts, c.multistart(21,2,4)))

    def test_hybrid_initialization_and_retains_exact_winner(self):
        gain = np.array([1.5,-1.5,.4,-.3,1.495,-1.495])
        winner = (gain, dict(status="ok",loss=.01))
        seen = []
        def step(u,state,step,*args):
            seen.append(np.asarray(1.5*jnp.tanh(u)))
            return u, state, jnp.array(.02), jnp.array([True,False,False,True])
        counts = dict(forward_evals=0,backward_evals=0)
        with patch.object(f.b.h,"STEPS",2), patch.object(f,"matched_step",side_effect=step), \
                patch.object(f,"matched_final",return_value=(.03,[True,False,False])):
            answer, meta = f.matched_fit([gain],None,None,None,None,"A",1.,counts,winner)
        np.testing.assert_allclose(seen[0], np.clip(gain,-1.49,1.49), atol=2e-7,rtol=0)
        np.testing.assert_array_equal(answer,gain)
        self.assertEqual(meta["selected"],0)
        self.assertEqual(counts,dict(forward_evals=3,backward_evals=2))

    def test_multistart_best_guarded_iterate_counts(self):
        starts = c.multistart(20,0,0)
        calls = iter([(1.,True),(.5,False),(.2,False)])
        def step(u,state,step,*args):
            loss,burst = next(calls)
            return u,state,loss,[True,burst,False,True]
        counts = dict(forward_evals=0,backward_evals=0)
        with patch.object(f.b.h,"STEPS",1), patch.object(f,"matched_step",side_effect=step), \
                patch.object(f,"matched_final",return_value=(.9,[True,False,False])):
            gain, meta = f.matched_fit(starts,None,None,None,None,"A",1.,counts)
        self.assertEqual(meta["selected"],4)
        self.assertEqual(meta["burst_rejections"],1)
        self.assertEqual(counts,dict(forward_evals=6,backward_evals=3))
        np.testing.assert_allclose(gain,starts[2],atol=2e-7,rtol=0)

    def test_structural_map_signed_and_masked(self):
        tid = np.repeat(np.arange(6), [1,2,3,1,2,3])
        W = np.random.default_rng(42).normal(size=(len(tid),len(tid)))
        scale = np.array([.5,2.,1.,.75,1.5,.9])
        gain,a,masked,nonpositive = c.structural_map(W,tid,scale[tid,None]*W,tid)
        np.testing.assert_allclose(a,scale,rtol=1e-14,atol=0)
        np.testing.assert_allclose(gain,-np.log(scale),atol=1e-14,rtol=0)
        self.assertFalse(masked.any() or nonpositive.any())
        W[tid==0] = 0
        scale[1]=-1
        scale[2]=100
        gain,a,masked,nonpositive = c.structural_map(W,tid,scale[tid,None]*W,tid)
        self.assertTrue(masked[0] and nonpositive[1])
        self.assertTrue(np.isnan(a[0]))
        self.assertEqual(gain[0],0)
        self.assertEqual(gain[1],0)
        self.assertEqual(gain[2],-1.5)

    def test_H3_secondary_and_partial(self):
        rows = [dict(model=m, seed=s,target="x",method=method,
                     intact_pct=70 if method==c.SEARCH else 50)
                for m in ("A","C") for s in c.SEEDS for method in (c.SEARCH,c.MULTI,c.PLAIN,c.STABLE)]
        table=pd.DataFrame(rows)
        stats=c.statistics(table,complete=True,complete_extra=True).set_index("hypothesis")
        self.assertEqual(stats.loc["H3","lower_95"],20)
        self.assertTrue(pd.isna(stats.loc["H3","success"]))
        self.assertTrue(np.isnan(c.statistics(table,complete=True).set_index("hypothesis").loc["H3","lower_95"]))

    def test_partial_collection_structural_join_and_no_retraining(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            r.freeze(root,"CF_A")
            r.freeze(root,"CF_A_extra")
            folder=root/"A"/"20"/"fafb"
            for method in (c.SEARCH,c.ORACLE,c.STRUCTURAL,c.MULTI):
                dest=folder/method
                dest.mkdir(parents=True)
                row=dict(r.metadata(), model="A",seed=20,target="fafb",method=method,
                         budget=200,status="ok")
                row["intact_pct"]=80 if method==c.SEARCH else 60
                row.update({f"gain_{i}":.1*i for i in range(6)})
                r.save(pd.DataFrame([row]),dest/"status.csv")
            struct=folder/c.STRUCTURAL/"structural.csv"
            r.save(pd.DataFrame(dict(model="A",seed=20,target="fafb",
                                    cell_type=c.TYPES,a_k=np.ones(6),predicted_log_gain=0.,
                                    masked=False,nonpositive=False)),struct)
            r.collect(root,"CF_A")
            r.collect(root,"CF_A_extra")
            r.combine(root)
            output=pd.read_csv(root/"structural.csv")
            self.assertEqual(len(output),6)
            np.testing.assert_allclose(output.search_log_gain,[.1*i for i in range(6)],atol=1e-15)
            self.assertTrue(output.oracle_status.eq("ok").all())
            self.assertEqual(len(pd.read_csv(root/"per_seed.csv")),4)
            self.assertTrue(pd.read_csv(root/"stats.csv").query("hypothesis=='H3'").lower_95.isna().all())
            with patch.object(r.worker,"source",side_effect=AssertionError("extra attempted training")):
                # Model A seed 21 has no source or completed base statuses.
                r.run_seed(root,r.d.setting("A"),{}, {}, {},21,None,"CF_A_extra")
            self.assertFalse((root/"A"/"21"/"source.npz").exists())

    def test_matched_objective_shapes(self):
        tid=jnp.array([0,0,0,1,2,3,4,5])
        arrays=dict(tid=tid,epg=jnp.arange(3),ang=jnp.arange(3.),fixed_W=jnp.eye(8))
        params=dict(b=jnp.zeros(6),ltau=jnp.zeros(6))
        reference=jnp.ones((2,6))
        u=jnp.zeros(6)
        with patch.object(f.pilot,"loss",side_effect=AssertionError("supervised loss used")):
            step=jax.eval_shape(lambda x:f.matched_step(
                x,(x,x),1,params,arrays,jnp.asarray(f.b.h.ADAPT),reference,"A",1.),u)
        self.assertEqual(step[0].shape,(6,))
        self.assertEqual(step[2].shape,())

    def test_old_output_rejected_and_extra_launch(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"A").mkdir()
            with self.assertRaises(ValueError):
                r.freeze(root,"CF_A")
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            r.freeze(root,"CF_A")
            r.freeze(root,"CF_A_extra")
            r.freeze(root,"CF_A_extra")
        with patch.object(kg,"_launch") as launch:
            kg.launch_search_confirm("CF_C_extra",Path("."),Path("/tmp"))
            self.assertEqual(launch.call_args.args[0],"CF_C_extra")
            self.assertEqual(launch.call_args.args[3],19500)


if __name__=="__main__":
    unittest.main()
