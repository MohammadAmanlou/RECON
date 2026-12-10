import unittest
import numpy as np
from scipy.optimize import check_grad
import refine as m
class Tests(unittest.TestCase):
 def test_graph_space(self):
  gs,p,w=m.components();self.assertEqual(len(gs),27);self.assertEqual(p.shape,(3,27,64));np.testing.assert_allclose(p.sum(2),1);self.assertAlmostEqual(w.sum(),1)
  for g,_ in gs:self.assertTrue(all(pa<ch for ch,ps in g.items() for pa in ps))
 def test_dense_equivalence(self):
  _,_,w=m.components();g=m.GraphMixture(w);dense=g.joint.copy();p=g.p0[None].copy()
  for j,y in [(0,True),(3,False),(1,True)]:
   ll=g.likes[:,:,j];v=ll if y else 1-ll;dense*=v[:,None,:];dense/=dense.sum();p*=v;p/=p.sum();np.testing.assert_allclose(dense.sum(1),p[0],atol=1e-14);np.testing.assert_allclose(dense.sum(2),g.posterior_components(p)[0],atol=1e-14)
   sc,pred=g.score(p);z=dense.sum((0,1));num=(dense[:,:,:,None]*g.likes[:,None,:,:]).sum((0,1));np.testing.assert_allclose(pred[0],num.sum(0));np.testing.assert_allclose(sc[0],m.r.entropy(num.sum(0))-(z[:,None]*m.r.entropy(num/z[:,None])).sum(0));self.assertGreaterEqual(sc.min(),-1e-12)
 def test_single_family(self):
  _,_,w=m.components(True);w=np.array([[.2],[.3],[.5]]);g=m.GraphMixture(w,True);sc,_=g.score(g.p0[None]);self.assertEqual(sc.shape,(1,20));np.testing.assert_allclose(g.posterior_components(g.p0[None]),w[None]);
  # Limit at one family: direct IG on the same conditional likelihood.
  pp=np.zeros_like(g.p0);pp[0]=g.p0[0]/g.p0[0].sum();s,_=g.score(pp[None]);l=g.likes[0];np.testing.assert_allclose(s[0],m.r.entropy(pp[0]@l)-pp[0]@m.r.entropy(l),atol=1e-12)
 def test_weights(self):
  rng=np.random.default_rng(42);e=rng.normal(size=(30,6));w,d=m.fit_weights(e,np.ones((3,2))/6);self.assertTrue(np.all(np.diff(d['trace'])>=-1e-8));self.assertAlmostEqual(w.sum(),1);self.assertTrue((w>0).all())
 def test_gradient(self):
  t,w=m.sobol(5,.35);rng=np.random.default_rng(17);y=rng.integers(0,2,(7,20)).astype(float);n=1-y;v=m.pack(m.Q,np.zeros(20));e=check_grad(lambda x:m.mirt_objective(x,t,w,y,n)[0],lambda x:m.mirt_objective(x,t,w,y,n)[1],v);self.assertLess(e,3e-5);a,b=m.unpack(v);self.assertTrue((a[~m.MASK]==0).all());p,ll=m.mirt_post(t,w,a,b,y,n);np.testing.assert_allclose(p.sum(1),1)
 def test_risk(self):
  rng=np.random.default_rng(42);p=rng.dirichlet(np.ones(7),size=3);l=rng.uniform(.05,.95,(7,4));f=rng.uniform(0,1,(7,6));s=m.risk_scores(p,l,f);base=np.minimum(p@f,1-p@f).mean(1)
  for j in range(4):
   pred=p@l[:,j];p1=p*l[:,j];p1/=pred[:,None];p0=p*(1-l[:,j]);p0/=(1-pred[:,None]);e=base-pred*np.minimum(p1@f,1-p1@f).mean(1)-(1-pred)*np.minimum(p0@f,1-p0@f).mean(1);np.testing.assert_allclose(s[:,j],e,atol=1e-14)
  self.assertGreaterEqual(s.min(),-1e-12)
 def test_replay_isolation(self):
  _,_,w=m.components();g=m.GraphMixture(w);z,y=m.r.world('matched',100,5);a=g.assess(y);b=g.assess(y.copy());np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_allclose(a[0],b[0]);self.assertTrue(all(len(set(m.F[j]))==8 for j in a[1]));self.assertTrue(((a[0]>=0)&(a[0]<=1)).all());t,w=m.sobol(6,.35);tt,ww=m.sobol(6,.35);np.testing.assert_array_equal(t,tt)
 def test_fit_history(self):
  z,y=m.r.world('matched',100,10);i,o=m.histories(100,y);a,b=m.counts(i,o);self.assertTrue(((a+b).sum(1)==8).all());np.testing.assert_equal(o,np.take_along_axis(y,i,axis=1));self.assertTrue(all(len(set(m.F[j]))==8 for j in i))
if __name__=='__main__':unittest.main()
