import unittest
import numpy as np
import compare as c
r=c.r
class Checks(unittest.TestCase):
 def test_seed_separation(self):
  d=set(sum(c.DEV.values(),[]));f=set(sum(c.FRESH.values(),[]));old={s for b in r.REG.values() for s in range(b,b+20)};self.assertEqual(len(f),60);self.assertFalse(f&(d|old))
 def test_likelihood(self):
  for p in c.GRID:
   a=c.likelihood('dina',p);b=c.likelihood('compensatory',p);frac=r.S@r.Q.T/r.Q.sum(1);m=(frac==0)|(frac==1);np.testing.assert_array_equal(a[m],b[m]);self.assertTrue(np.all(b[~m]>p[4]));self.assertTrue(np.all(b[~m]<1-p[3]))
 def test_budget_and_no_leakage(self):
  p=r.prior('pairwise',r.FIT['pairwise']);l=c.likelihood('compensatory',r.FIT['pairwise']);y=np.zeros(20,bool);m,e=c.assess(p,l,'ig',lambda j:y[j]);self.assertEqual(len(e),8);self.assertEqual(len({r.F[j] for j,_,_ in e}),8);self.assertEqual(m.shape,(9,6));self.assertTrue(np.all((m>=0)&(m<=1)));y2=~y;y2[e[0][0]]=y[e[0][0]];_,e2=c.assess(p,l,'ig',lambda j:y2[j]);self.assertEqual(e[0],e2[0]);self.assertEqual(e[1][0],e2[1][0])
 def test_old_code_equivalence(self):
  z,y=r.world('mismatch',300,10);f={'pairwise_dina':r.FIT['pairwise'],'hyperedge_dina':r.FIT['hyperedge']}
  for model,fam,policy in [('pairwise_dina','pairwise','ig'),('hyperedge_dina','hyperedge','ig'),('pairwise_dina','pairwise','static')]:
   a=c.score(z,y,model,policy,f);b=r.infer(z,y,fam,r.FIT[fam],policy,300)
   for k in a:
    if k!='seconds':np.testing.assert_allclose(a[k],b[k],atol=1e-14)
if __name__=='__main__':unittest.main()
