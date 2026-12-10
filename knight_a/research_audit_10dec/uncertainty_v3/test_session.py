import unittest
import numpy as np
import session as s
import refine as m
class Tests(unittest.TestCase):
 def test_incremental_graph(self):
  a=s.Session('graph_newton');_,y=m.r.world('matched',17,1);p=a.snapshot();self.assertAlmostEqual(sum(p['model_family_probability'].values()),1);self.assertEqual(len(p['edge_inclusion']),7)
  for _ in range(8):
   x=a.recommend();self.assertEqual(a.recommend(),x);res=a.observe(bool(y[0,x['item']]));self.assertAlmostEqual(a.p.sum(),1);self.assertTrue(all(0<=v<=1.00000000001 for v in res['edge_inclusion'].values()))
  self.assertIsNone(a.recommend());self.assertEqual(len({h['family'] for h in a.history}),8);g=a.graph;pred,selected,_,_=g.assess(y);np.testing.assert_allclose(pred[0],a.snapshot()['mastery'],atol=1e-12);np.testing.assert_array_equal(selected[0],[h['item'] for h in a.history])
 def test_incremental_mirt(self):
  a=s.Session('mirt_correlated_risk');_,y=m.r.world('mismatch',17,1)
  for _ in range(8):x=a.recommend();self.assertGreaterEqual(x['score'],-1e-12);a.observe(bool(y[0,x['item']]));self.assertAlmostEqual(a.p.sum(),1)
  self.assertEqual(len(set(h['family'] for h in a.history)),8);self.assertTrue(all(0<=v<=1 for v in a.snapshot()['mastery']));self.assertIsNone(a.recommend());self.assertNotIn('edge_inclusion',a.snapshot())
 def test_input_gate(self):
  a=s.Session('graph_newton');self.assertRaises(RuntimeError,a.observe,True);a.recommend();self.assertRaises(ValueError,a.observe,1)
if __name__=='__main__':unittest.main()
