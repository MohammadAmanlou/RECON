import json, unittest
import numpy as np
import replay_audit as r

class ReplayChecks(unittest.TestCase):
    def test_graph_and_bank(self):
        self.assertEqual(r.Q.shape,(20,6)); self.assertEqual(len(set(r.F)),11)
        self.assertTrue(all(p<j for j,ps in r.P.items() for p in ps))
    def test_normalization_and_likelihood(self):
        for f,params in r.FIT.items():
            p=r.prior(f,params); l=r.like(params)
            self.assertAlmostEqual(p.sum(),1); self.assertTrue((p>0).all())
            self.assertTrue(((l>0)&(l<1)).all())
            for v in [True,False]:
                post=p*(l[:,0] if v else 1-l[:,0]); post/=post.sum()
                self.assertAlmostEqual(post.sum(),1)
    def test_deterministic_world(self):
        a,b=r.world('mismatch',1200);c,d=r.world('mismatch',1200)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
    def test_replay_endpoint_checks(self):
        data=json.loads((r.ROOT/'replay_summary.json').read_text())
        self.assertTrue(all(v['match'] for x in data['endpoint_checks'].values() for v in x.values()))
    def test_primary_contrast(self):
        data=json.loads((r.ROOT/'replay_summary.json').read_text())
        ex={'matched':[.0055,-.0004166667,.0111666667],'noisy':[-.0006666667,-.0054166667,.0045],'mismatch':[.0079166667,.0015833333,.0138333333]}
        for reg,ref in ex.items():
            v=data['primary_replay'][reg]['hamming'];np.testing.assert_allclose([v['mean'],*v['ci95']],ref,atol=5e-10)
    def test_paired_rows(self):
        rows=json.loads((r.ROOT/'per_world_replay.json').read_text())
        self.assertEqual(len(rows),300);self.assertEqual(len({(v['regime'],v['seed'],v['method']) for v in rows}),300)
        for a in rows:self.assertEqual(len(a['hamming']),9);self.assertEqual(len(a['exact']),9)
if __name__=='__main__':unittest.main()
