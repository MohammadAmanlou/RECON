import unittest
import numpy as np
from engine import Model, Assessment, sigmoid, systematic
from benchmark import model
import replay_audit as r

class Tests(unittest.TestCase):
    def test_exact_frozen(self):
        a=Assessment(model(6),'exact');np.testing.assert_allclose(a.weights,r.prior('hyperedge',r.FIT['hyperedge']),atol=1e-14);np.testing.assert_allclose(a.like,r.like(r.FIT['hyperedge']),atol=1e-14)
    def test_conditional(self):
        for kind in ('dina','compensatory'):
            m=Model(4,{2:(0,1),3:(1,2)},((0,2),(1,3),(2,)),(0,1,2),response_kind=kind)
            z=m.prior_sample(60,np.random.default_rng(42));orig=z.copy();hist=[(0,True),(1,False)]
            for j in range(m.k):
                odds=m.gibbs_log_odds(z,j,hist);np.testing.assert_array_equal(z,orig)
                z0=z.copy();z1=z.copy();z0[:,j]=0;z1[:,j]=1
                np.testing.assert_allclose(odds,m.log_target(z1,hist)-m.log_target(z0,hist),atol=1e-12)
    def test_replay_and_budget(self):
        for method in ('exact','is','rm'):
            a,b=(Assessment(model(6),method,seed=11,budget=8) for _ in range(2))
            for step in range(8):
                j=a.recommend();self.assertEqual(j,b.recommend());a.observe(j,step%2);b.observe(j,step%2)
                self.assertAlmostEqual(a.weights.sum(),1);np.testing.assert_allclose(a.marginals(),b.marginals());self.assertTrue(np.all(a.scores()>=-1e-12))
                with self.assertRaises(ValueError):a.observe(j,True)
            self.assertEqual(len(set(a.model.families[j] for j,_ in a.history)),8)
            with self.assertRaises(RuntimeError):a.recommend()
    def test_endpoint_likelihood(self):
        m=Model(2,{},((0,),(0,1)),(0,1),response_kind='compensatory');z=np.array([[0,0],[1,0],[1,1]])
        l=m.likelihood(z);self.assertEqual(l[0,1],.25);self.assertEqual(l[2,1],.78);self.assertTrue(.25<l[1,1]<.78)
    def test_resample_move_trigger(self):
        a=Assessment(model(6),'rm',seed=5,threshold=1);a.observe(0,True);self.assertEqual(a.resamples,1);self.assertAlmostEqual(a.ess(),512);self.assertTrue(np.isfinite(a.scores()).all())
    def test_systematic(self):
        idx=systematic(np.array([0.,1.,0.]),np.random.default_rng(0));np.testing.assert_array_equal(idx,[1,1,1])
    def test_graph_validation(self):
        with self.assertRaises(ValueError):Model(2,{0:(1,)},((0,),),(0,))
        with self.assertRaises(ValueError):Assessment(model(20),'exact')
if __name__=='__main__':unittest.main()
