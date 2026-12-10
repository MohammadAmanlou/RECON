"""Clean-checkout acceptance tests; uses actual archived research engines."""
import json, threading, unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import numpy as np
from server import Research, MODELS, V3, make_server

class WorkbenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.r=Research()
    def test_portable_manifest_keys(self):
        from verify_portable import portable_keys
        self.assertEqual(portable_keys({r'uncertainty_v3\refine.py':'digest'}),{'uncertainty_v3/refine.py':'digest'})
        with self.assertRaises(ValueError):
            portable_keys({r'a\b':'one','a/b':'two'})
    def test_all_models_and_shared_world(self):
        x=self.r.compare({'seed':17,'regime':'mismatch','budget':8})
        self.assertEqual(len(x['rows']),14)
        truth,answers=self.r.r.world('mismatch',17,n=1)
        self.assertEqual(x['truth'],truth[0].tolist())
        for row in x['rows']:
            self.assertEqual(row['simulation']['truth'],x['truth'])
            self.assertEqual(len(row['history']),8)
            self.assertEqual(len({h['family'] for h in row['history']}),8)
            self.assertIsNone(row['next'])
            self.assertTrue(all(0<=p<=1+1e-12 for p in row['final']['mastery']))
            for h in row['history']:self.assertEqual(h['correct'],bool(answers[0,h['item']]))
    def test_v3_direct_api_parity(self):
        for name in V3:
            with self.subTest(model=name):
                x=self.r.run(dict(model=name,mode='synthetic',seed=17,steps=8,regime='mismatch'))
                a=self.r.v3.Session(name,8)
                for h in x['history']:
                    q=a.recommend()
                    self.assertEqual(q['item'],h['item'])
                    self.assertAlmostEqual(q['predicted'],h['predicted'],places=12)
                    self.assertAlmostEqual(q['score'],h['score'],places=12)
                    z=a.observe(h['correct']);np.testing.assert_allclose(z['mastery'],h['mastery'],rtol=0,atol=1e-12)
                    if 'edge_inclusion' in z:self.assertEqual(z['edge_inclusion'],h['edge_inclusion'])
                self.assertIsNone(a.recommend())
    def test_manual_no_oracle_and_stateless_prefix(self):
        for name in ('graph_newton','mirt_correlated_risk','hyperedge_rm'):
            p=dict(model=name,mode='manual',seed=9,options=['A','B','C'])
            a=self.r.run(p);b=self.r.run(dict(p,options=['A','B','C','D']))
            self.assertEqual(a['history'],b['history'][:3])
            self.assertNotIn('simulation',a)
            self.assertNotIn('key',a['next'])
            self.assertEqual(a['next']['item'],b['history'][3]['item'])
            self.assertEqual(a['regime'],None)
    def test_scalability(self):
        a=self.r.scale({'k':6,'seed':3100});b=self.r.scale({'k':100,'seed':3100})
        self.assertEqual({x['method'] for x in a['rows']},{'exact','is','rm'})
        self.assertEqual({x['method'] for x in b['rows']},{'is','rm'})
        self.assertTrue(all('mae' not in x for x in b['rows']))
    def test_review_gate(self):
        source={'text':'Computing eigenvalues requires the characteristic polynomial.'}
        rows=self.r.candidates(source);self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['kind'],'explicit_prerequisite')
        self.assertEqual(self.r.dispatch('/api/compile',dict(source,decisions=[]))['parents'],{})
        d={'candidate_id':rows[0]['id'],'decision':'approve','reviewer':'test reviewer','justification':'Synthetic test only'}
        result=self.r.dispatch('/api/compile',dict(source,decisions=[d]))
        self.assertEqual(result['parents']['eigenvalues'],['characteristic_polynomial'])
        with self.assertRaises(ValueError):self.r.dispatch('/api/compile',dict(source,decisions=[dict(d,reviewer='')]))
        self.assertEqual(self.r.candidates({'archived':True}),self.r.evidence()['extraction'])
    def test_evidence_and_input_validation(self):
        e=self.r.evidence();self.assertEqual(len(e['v3']['means']['mismatch']),11);self.assertEqual(len(e['newton']['means']['mismatch']),9)
        self.assertEqual(len(e['original']['means']['mismatch']),6)
        self.assertEqual(len(e['cdm']['means']['mismatch']),4)
        self.assertEqual(len(e['mirt']['means']['mismatch']),5)
        for bad in ({'seed':-1},{'steps':9},{'model':'bad'},{'mode':'manual','options':['X']}):
            with self.assertRaises(ValueError):self.r.run(bad)
    def test_http_and_origin_guard(self):
        s=make_server(self.r,0);thread=threading.Thread(target=s.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{s.server_port}'
        try:
            self.assertIn(b'KNIGHT-A Research Workbench',urlopen(base+'/',timeout=10).read())
            req=Request(base+'/api/session',data=b'{"model":"graph_newton","steps":1}',headers={'Content-Type':'application/json'})
            self.assertEqual(len(json.loads(urlopen(req,timeout=10).read())['history']),1)
            req=Request(base+'/api/meta',headers={'Host':'evil.example'})
            with self.assertRaises(HTTPError) as ctx:urlopen(req,timeout=10)
            self.assertEqual(ctx.exception.code,403)
            req=Request(base+'/api/session',data=b'{}',headers={'Content-Type':'application/json','Origin':'https://evil.example'})
            with self.assertRaises(HTTPError) as ctx:urlopen(req,timeout=10)
            self.assertEqual(ctx.exception.code,403)
        finally:s.shutdown();s.server_close();thread.join()
if __name__=='__main__':unittest.main(verbosity=2)
