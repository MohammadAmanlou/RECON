import unittest
from extract import extract, compile_graph, model_from_graph

V={'A':['alpha'],'B':['beta'],'C':['gamma'],'D':['delta']}
def ex(t):return extract([{'id':'synthetic','source':'synthetic test fixture','text':t}],V)
def reviews(cs):return [{'candidate_id':c['id'],'decision':'approve','reviewer':'synthetic fixture (not a human review)','justification':'test expected graph compilation'} for c in cs]
class Tests(unittest.TestCase):
    def test_offsets(self):
        t='  Alpha requires beta.\nGamma requires both alpha and beta.';cs=ex(t);self.assertEqual(len(cs),2)
        for c in cs:
            self.assertEqual(t[c['start']:c['end']],c['evidence'])
            for m in c['mentions']:self.assertEqual(t[m['start']:m['end']],m['text'])
    def test_joint(self):
        c=ex('Gamma requires both alpha and beta.')[0];self.assertEqual(c['kind'],'explicit_prerequisite');self.assertEqual(c['parents'],['A','B']);self.assertEqual(c['child'],'C')
    def test_direction(self):
        self.assertEqual(ex('Alpha is required for beta.')[0]['parents'],['A']);self.assertEqual(ex('Gamma using beta.')[0]['parents'],['B'])
    def test_conservative(self):
        for t in ('Gamma does not require beta.','Gamma requires alpha or beta.','Gamma requires alpha and beta.','Gamma may require beta.'):
            c=ex(t)[0];self.assertEqual(c['kind'],'uncertain');self.assertEqual(c['parents'],[])
        self.assertEqual(ex('Alpha and beta.')[0]['kind'],'cooccurrence');self.assertEqual(ex('Alpha is equivalent to beta.')[0]['kind'],'mathematical_condition')
    def test_review_gate(self):
        cs=ex('Gamma requires alpha.');g=compile_graph(V,cs,[]);self.assertEqual(g['parents'],{});self.assertEqual(g['unreviewed_count'],1)
        with self.assertRaises(ValueError):compile_graph(V,ex('Alpha and beta.'),reviews(ex('Alpha and beta.')))
        with self.assertRaises(ValueError):compile_graph(V,cs,[{'candidate_id':cs[0]['id'],'decision':'approve','reviewer':'','justification':'no'}])
    def test_no_implicit_union(self):
        cs=ex('Gamma requires alpha. Gamma requires beta.')
        with self.assertRaises(ValueError):compile_graph(V,cs,reviews(cs))
    def test_cycle(self):
        cs=ex('Alpha requires beta. Beta requires alpha.')
        with self.assertRaises(ValueError):compile_graph(V,cs,reviews(cs))
    def test_unknown(self):
        cs=ex('Gamma requires alpha.')
        with self.assertRaises(ValueError):compile_graph(['B','C'],cs,reviews(cs))
    def test_engine_integration(self):
        cs=ex('Gamma requires both alpha and beta.');g=compile_graph(V,cs,reviews(cs));m=model_from_graph(g,[{'skills':['A'],'family':'one'},{'skills':['C'],'family':'two'}]);from engine import Assessment
        a=Assessment(m,'exact',budget=2);p=a.marginals().copy();a.observe(1,True);self.assertGreater(a.marginals()[g['skills'].index('C')],p[g['skills'].index('C')]);self.assertGreater(a.marginals()[g['skills'].index('A')],p[g['skills'].index('A')])
if __name__=='__main__':unittest.main()
