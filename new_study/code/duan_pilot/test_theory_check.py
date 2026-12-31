"""Analytic and synthetic B5 tests; no trained research sources."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logit

from . import theory_check as th, kaggle_grids


class TheoryTests(unittest.TestCase):
    def test_sigmoid_ring(self):
        # a changes the operating-point slope D=d0/(1+a); b scales the cosine kernel.
        n = 192
        theta = 2*np.pi*np.arange(n)/n
        d0 = .1875
        W = 2*np.cos(theta[:, None]-theta[None, :])/(n*d0)
        v = np.cos(theta)/np.linalg.norm(np.cos(theta))
        r = np.full(n, .25)
        tau = np.ones(n)
        bias = logit(r)
        J, D, dd, _ = th.linearize(W, r, bias, tau, "A", 10.)
        self.assertAlmostEqual(np.linalg.norm(J @ v), 0., places=12)
        # Exact twofold Fourier degeneracy: both perturbations preserve symmetry.
        sa, sa0, _, _ = th.sensitivity(J, D, dd, W, r, tau, np.zeros_like(W),
                                       v, v, v, db=-2.)
        sb, _, _, _ = th.sensitivity(J, D, dd, W, r, tau, W, v, v, v)
        self.assertAlmostEqual(sa, -1., places=10)
        self.assertAlmostEqual(sa0, 0., places=12)
        self.assertAlmostEqual(sb, 1., places=10)
        for h in th.HS:
            def lam(a, b):
                rr = np.full(n, (1-np.sqrt(1-4*d0/(1+a)))/2)
                JJ = th.linearize((1+b)*W, rr, logit(rr), tau, "A", 10.)[0]
                value = v @ JJ @ v
                self.assertAlmostEqual(value, (1+b)/(1+a)-1, places=12)
                return value
            self.assertAlmostEqual((lam(h,0)-lam(-h,0))/(2*h), -1/(1-h*h), places=10)
            self.assertAlmostEqual((lam(0,h)-lam(0,-h))/(2*h), 1., places=10)

    def test_newton_perturbed_bump(self):
        theta = 2*np.pi*np.arange(192)/192
        z = 2*np.cos(theta)
        r = expit(z)
        # Choose the cosine weight so this nonuniform sigmoid bump is an exact root.
        W = 2*np.cos(theta[:, None]-theta[None, :])/(np.cos(theta) @ r)
        tangent = 2*np.sin(theta)*r*(1-r)
        initial = expit(1.8*np.cos(theta))
        solved, residual, steps, ok = th.newton(W, initial, np.zeros(192), "A", 10.,
                                                tangent, dict(forward_evals=0))
        self.assertTrue(ok)
        self.assertLess(steps, 20)
        self.assertLessEqual(residual, th.ROOT_TOL)
        np.testing.assert_allclose(solved, r, atol=1e-8, rtol=0)

    def test_moving_point_and_fd(self):
        W = np.array([[.4, .1], [.2, .3]])
        b, tau, r = np.array([-.8, -.2]), np.ones(2), np.array([.5,.5])
        cost = dict(forward_evals=0)
        r, _, ok = th.settle(W, r, b, tau, "A", 10., cost)
        self.assertNotEqual(ok, "failed")
        J,D,dd,_ = th.linearize(W,r,b,tau,"A",10.)
        _,u,v,_,_ = th.critical(J)
        H = W*np.array([1.,0.])[:,None]
        s,s0,_,res = th.sensitivity(J,D,dd,W,r,tau,H,u,v,v.real)
        self.assertLess(res, 1e-10)
        self.assertGreater(abs(s-s0), 1e-5)
        errors = []
        for h in th.HS:
            vals = []
            for sign in (-1,1):
                M = W*np.exp(sign*h*np.array([1.,0.]))[:,None]
                rp,_,ok = th.settle(M,r,b,tau,"A",10.,cost)
                self.assertNotEqual(ok, "failed")
                vals.append(th.critical(th.linearize(M,rp,b,tau,"A",10.)[0],v)[0])
            errors.append(abs((vals[1]-vals[0])/(2*h)-s))
        # Central differences have O(h**2) truncation error; test its rate
        # before checking absolute accuracy at the two smaller steps.
        self.assertLess(errors[1], errors[0]/10)
        self.assertLess(errors[1], 2e-6)
        self.assertLess(errors[2], 2e-6)

    def test_row_scaling_and_rank(self):
        rng = np.random.default_rng(42)
        W = rng.normal(size=(12,12))*.03
        tid = np.repeat(np.arange(6),2)
        b, tau = np.zeros(12), np.ones(12)
        r, _, ok = th.settle(W,np.ones(12)*.5,b,tau,"A",10.,dict(forward_evals=0))
        self.assertNotEqual(ok, "failed")
        rows, distortion, cost = th.analyze_state(W,r,b,tau,tid,np.ones(12),"A",20,0)
        self.assertEqual(len(rows),18)
        self.assertEqual(cost["backward_evals"],0)
        self.assertGreater(cost["forward_evals"],0)
        self.assertTrue(all(d["exact_weight_error"] < 1e-15 for d in distortion))
        self.assertTrue(all(d["exact_eig_error"] < 1e-12 for d in distortion))
        import pandas as pd
        result = th.compensation(pd.DataFrame(distortion))
        self.assertTrue((result["rank"] <= 2).all())
        self.assertTrue((result["projected_error"] < .01).all())
        np.testing.assert_array_equal(th.row_distortion(20,"A"),th.row_distortion(20,"A"))

    def test_checkpoint_resume(self):
        from . import grid_fit, search_confirm_design as c
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"search_confirm"/"A"/"20"
            source.mkdir(parents=True)
            params = dict(b=np.zeros(6), ltau=np.zeros(6), lw0=np.array(0.), Z=np.zeros((6,6)))
            meta = dict(run_label=c.LABEL, model="A", seed=20, **params)
            np.savez(source/"source.npz", **meta)
            np.savez(source/"own.npz", states=np.full((len(grid_fit.CUES),6),.5),
                     cue_rad=grid_fit.CUES, **meta)
            hb = dict(tid=np.arange(6), cap=10., model="A")
            row = dict(model="A",seed=20,state=0)
            with patch("duan_pilot.pilot.weights",return_value=np.zeros((6,6))), \
                 patch.object(th,"analyze_state",return_value=([row],[row],
                     dict(row,forward_evals=1,backward_evals=0,seconds=.1))) as analyze:
                th.run_seed(root/"output",root/"search_confirm","A",20,hb)
                self.assertEqual(analyze.call_count,len(grid_fit.CUES))
                th.run_seed(root/"output",root/"search_confirm","A",20,hb)
                self.assertEqual(analyze.call_count,len(grid_fit.CUES))
            self.assertEqual(pd.read_csv(root/"output/A/20/0/cost.csv").iloc[0].status,"ok")

    def test_relu_boundaries_and_launcher(self):
        self.assertTrue(th.boundary(np.array([1e-8,5]),"C",10))
        self.assertTrue(th.boundary(np.array([10+1e-8]),"C",10))
        self.assertFalse(th.boundary(np.array([1.,9.]),"C",10))
        self.assertFalse(th.boundary(np.array([0.]),"A",10))
        with patch.object(kaggle_grids,"_launch") as launch:
            kaggle_grids.launch_post_confirmation("TH_A",Path("code"),Path("out"))
            self.assertEqual(launch.call_args.args[3], 19500)
            self.assertIn("search_confirm", launch.call_args.args[-1][-1])
            with self.assertRaises(ValueError):
                kaggle_grids.launch_post_confirmation("unknown",Path("code"),Path("out"))


if __name__ == "__main__":
    unittest.main()
