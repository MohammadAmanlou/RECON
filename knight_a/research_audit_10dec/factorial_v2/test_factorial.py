import unittest
import numpy as np
import factorial as f

class Tests(unittest.TestCase):
    def test_seed_replay(self):
        a=f.base_world(4100);b=f.base_world(4100)
        for c in f.CELLS:
            for x,y in zip(f.generate(a,c),f.generate(b,c)):np.testing.assert_array_equal(x,y)
    def test_response_switch(self):
        base=f.base_world(4101);z,y,p=f.generate(base,(0,0,0,0));z2,y2,p2=f.generate(base,(0,0,1,0));np.testing.assert_array_equal(z,z2)
        frac=z@f.r.Q.T/f.r.Q.sum(1);endpoint=(frac==0)|(frac==1);np.testing.assert_allclose(p[endpoint],p2[endpoint]);self.assertTrue(np.all(p2[~endpoint]>p[~endpoint]))
    def test_root_unchanged(self):
        base=f.base_world(4102);z=f.generate(base,(0,0,0,0))[0]
        for c in f.CELLS:np.testing.assert_array_equal(z[:,:2],f.generate(base,c)[0][:,:2])
    def test_budget_and_normalization(self):
        z,y,_=f.generate(f.base_world(4103),(1,1,1,1))
        for p,l in f.MODELS.values():
            m,j,post=f.assess(p,l,y);self.assertEqual(j.shape,(len(y),8));np.testing.assert_allclose(post.sum(1),1);self.assertTrue(np.isfinite(m).all());self.assertTrue(all(len(set(f.r.F[ix]))==8 for ix in j))
    def test_factorial_effects(self):
        out=f.summarize_seed({c:2*c[0]+3*c[1]+4*c[0]*c[1] for c in f.CELLS});self.assertAlmostEqual(out[f.FACTORS[0]],4);self.assertAlmostEqual(out[f.FACTORS[1]],5);self.assertAlmostEqual(out[f.FACTORS[0]+' x '+f.FACTORS[1]],4);self.assertAlmostEqual(out[f.FACTORS[2]],0)
if __name__=='__main__':unittest.main()
