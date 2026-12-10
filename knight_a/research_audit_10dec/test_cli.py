import contextlib,io,tempfile,unittest
from pathlib import Path
import knight_cli as cli
class Tests(unittest.TestCase):
    def test_hashes(self):self.assertGreaterEqual(cli.verify_hashes(),30)
    def test_session_and_output(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p=Path(d)/'session.json';r=cli.session('hyperedge_dina','exact',7,8,True,p);self.assertEqual(len(r['history']),8);self.assertEqual(len({x['family'] for x in r['history']}),8);self.assertEqual(cli.load(p),r)
            with self.assertRaises(FileExistsError):cli.session('hyperedge_dina','exact',7,8,True,p)
    def test_manual_no_oracle(self):
        from unittest.mock import patch
        with contextlib.redirect_stdout(io.StringIO()),patch('builtins.input',return_value='A'):
            r=cli.session('pairwise_dina','rm',8,2,False,None);self.assertNotIn('simulation',r);self.assertEqual(r['mode'],'manual assessment')
    def test_custom_graph(self):
        import json
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            g=Path(d)/'graph.json';b=Path(d)/'bank.json';g.write_text(json.dumps({'skills':['A','B'],'parents':{'B':['A']}}));b.write_text(json.dumps([{'id':'one','question':'Synthetic question','options':{'A':'Yes','B':'No'},'key':'A','skills':['B'],'family':'one'}]));r=cli.session('hyperedge_dina','rm',3,1,True,None,g,b,[.45,-.8,1.5,.22,.25]);self.assertEqual(r['skills'],['A','B']);self.assertIn('calibration not verified',r['source'])
if __name__=='__main__':unittest.main()
