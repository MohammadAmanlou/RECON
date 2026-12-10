import unittest
import numpy as np
from newton import solve
class Tests(unittest.TestCase):
 def test_equal_evidence(self):
  p=np.array([.25,.75]);w,d=solve(np.zeros((12,2)),p,np.array([.6,.4]));np.testing.assert_allclose(w,p,atol=1e-8);self.assertTrue(d['converged'])
 def test_stationarity(self):
  r=np.random.default_rng(42);p=r.dirichlet(np.ones(9));w,d=solve(r.normal(size=(100,9)),p,np.ones(9)/9);self.assertTrue(d['converged']);self.assertLessEqual(d['tangent_gradient_per_learner'],1e-8);self.assertTrue(np.all(np.diff(d['objective'])<=1e-8));self.assertAlmostEqual(w.sum(),1);self.assertTrue((w>0).all())
if __name__=='__main__':unittest.main()
