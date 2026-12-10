import unittest
import numpy as np
import mirt as m
class Tests(unittest.TestCase):
    def test_quadrature(self):
        t,w=m.quadrature(6);self.assertEqual(t.shape,(729,6));self.assertAlmostEqual(w.sum(),1);np.testing.assert_allclose(w@t,0,atol=1e-14);np.testing.assert_allclose((t.T*w)@t,np.eye(6),atol=1e-14)
    def test_counts(self):
        c,n=m.observed_counts(np.array([[0,2],[1,2]]),np.array([[True,False],[True,True]]),3);np.testing.assert_array_equal(c,[[1,0,0],[0,1,1]]);np.testing.assert_array_equal(n,[[0,0,1],[0,0,0]])
    def test_em(self):
        t,w=m.quadrature(2);q=np.array([[1,0],[0,1],[1,1]]);rng=np.random.default_rng(42);latent=rng.normal(size=(80,2));y=rng.random((80,3))<m.likelihood(latent,q,np.zeros(3));a,b,p,em=m.fit_em(t,w,q,y.astype(float),(~y).astype(float),max_iter=4);self.assertTrue(np.all(np.diff(em['objective'])>=-1e-7));self.assertTrue(np.all(a[q==0]==0));l=m.likelihood(t,a,b);self.assertTrue(np.all((l>0)&(l<1)));np.testing.assert_allclose(p.sum(1),1)
    def test_mapping(self):
        t,w=m.quadrature(2);p=np.tile(w,(20,1));z=np.zeros((20,2));z[:7,0]=1;z[:12,1]=1;v,_=m.fit_mapping(t,p,z);np.testing.assert_allclose((p@m.features(t,v)).mean(0),[.35,.6],atol=1e-5)
    def test_policy(self):
        t,w=m.quadrature(6);l=m.likelihood(t,m.r.Q,np.zeros(len(m.r.F)));f=m.features(t,np.tile([0.,1.],(6,1)));y=np.random.default_rng(7).random((3,len(m.r.F)))<.5;out,j,p=m.assess(w,l,f,y);np.testing.assert_allclose(p.sum(1),1);self.assertTrue(all(len(set(m.r.F[ix]))==8 for ix in j));np.testing.assert_allclose(out[0],m.assess(w,l,f,y[:1])[0][0],atol=1e-12)
if __name__=='__main__':unittest.main()
