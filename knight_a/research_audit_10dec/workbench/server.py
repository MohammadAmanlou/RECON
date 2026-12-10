"""Local-only research workbench. Uses archived Python engines; no network services.
Run from any directory: python path/to/server.py [--port 8765] [--no-browser].
"""
from pathlib import Path
import argparse, csv, json, os, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
MAX_BODY = 128 * 1024
SKILLS = ['Vector spaces', 'Matrices', 'Linear maps', 'Determinants', 'Eigenpairs', 'Linear systems']
MODELS = {
    'graph_newton': 'Graph uncertainty · Newton MAP',
    'full_newton': 'Full graph mixture · Newton MAP',
    'graph_em': 'Graph uncertainty · EM',
    'graph_fixed': 'Graph uncertainty · fixed weights',
    'mirt_correlated_risk': 'MIRT V3 · correlated / Hamming risk',
    'mirt_correlated_ig': 'MIRT V3 · correlated / latent IG',
    'mirt_independent_risk': 'MIRT V3 · independent / Hamming risk',
    'mirt_v2_ig': 'MIRT V2 · latent IG',
    'hyperedge_ig': 'Hyperedge DINA · exact IG',
    'pairwise_ig': 'Pairwise DINA · exact IG',
    'compensatory_ig': 'Compensatory CDM · exact IG',
    'static_bkt': 'Static BKT-style · uncertainty',
    'hyperedge_is': 'Hyperedge DINA · importance sampling',
    'hyperedge_rm': 'Hyperedge DINA · resample-move',
}
V3 = tuple(MODELS)[:8]
REGIMES = ('matched', 'noisy', 'mismatch')

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def integer(x, name, lo, hi):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f'{name} must be an integer in {lo}..{hi}')
    return x

class Research:
    def __init__(self):
        # Import only the published implementations. No rewritten V3 mathematics.
        for p in (AUDIT, AUDIT/'scalable_v2', AUDIT/'uncertainty_v3', AUDIT/'extraction_v2'):
            sys.path.insert(0, str(p))
        import numpy as np
        import replay_audit as r
        import session as v3
        import engine
        import benchmark
        import extract
        self.np, self.r, self.v3, self.engine, self.benchmark, self.extract = np,r,v3,engine,benchmark,extract
        self.bank = v3.bank_load(AUDIT/'demo_v2/bank.json')
        self.fit = load(AUDIT/'multiskill/results/fit_manifest.json')['fit']
        self.vocab = load(AUDIT/'extraction_v2/vocabulary.json')
        self.documents = load(AUDIT/'extraction_v2/documents.json')
        if set(V3) != set(v3.MODELS):
            raise RuntimeError('V3 model registry mismatch')

    def metadata(self):
        return {'models':MODELS,'skills':SKILLS,'regimes':REGIMES,'budget':8,'bank_size':len(self.bank),'families':len(set(self.r.F)),'documents':self.documents,'vocabulary':self.vocab}

    def new(self, name, seed, budget):
        if name in V3:
            return self.v3.Session(name,budget)
        family = 'pairwise_dina' if name in ('pairwise_ig','static_bkt') else 'pairwise_compensatory' if name=='compensatory_ig' else 'hyperedge_dina'
        prior = 'hyperedge' if family=='hyperedge_dina' else 'pairwise'
        response = 'compensatory' if family=='pairwise_compensatory' else 'dina'
        r=self.r
        model=self.engine.Model(6,r.P,tuple(r.tags),tuple(r.F.tolist()),params=tuple(self.fit[family]),prior_kind=prior,response_kind=response)
        method={'hyperedge_is':'is','hyperedge_rm':'rm'}.get(name,'exact')
        a=self.engine.Assessment(model,method,seed=seed,budget=budget)
        return Classic(a,name,self.np,r)

    def params(self, data):
        model=data.get('model','graph_newton');regime=data.get('regime','mismatch');mode=data.get('mode','synthetic')
        if model not in MODELS or regime not in REGIMES or mode not in ('manual','synthetic'):
            raise ValueError('unknown model, regime or mode')
        seed=integer(data.get('seed',17),'seed',0,2**32-1)
        budget=integer(data.get('budget',8),'budget',1,8)
        return model,regime,mode,seed,budget

    def run(self,data,world=None):
        name,regime,mode,seed,budget=self.params(data)
        options=data.get('options',[])
        if not isinstance(options,list) or len(options)>budget or any(type(x) is not str or x not in ('A','B','C','D') for x in options):
            raise ValueError('options must be a list of A/B/C/D within budget')
        if mode=='synthetic':
            if options: raise ValueError('synthetic mode does not take manual options')
            steps=integer(data.get('steps',0),'steps',0,budget)
            truth,answers=world if world is not None else self.r.world(regime,seed,n=1)
        else:
            if data.get('steps',0)!=0: raise ValueError('manual mode takes options, not steps')
            steps=len(options);truth=answers=None
        a=self.new(name,seed,budget); initial=a.snapshot(); history=[]
        for i in range(steps):
            rec=a.recommend();j=rec['item'];q=self.bank[j]
            correct=bool(answers[0,j]) if mode=='synthetic' else options[i]==q[3]
            row=a.observe(correct)
            history.append(dict(row,id=q[0],question=q[1],tags=q[4],**({'option':options[i]} if mode=='manual' else {})))
        final=a.snapshot();rec=a.recommend();question=None
        if rec is not None:
            q=self.bank[rec['item']];question=dict(rec,id=q[0],question=q[1],options=q[2],tags=q[4])
        result=dict(model=name,label=MODELS[name],mode=mode,seed=seed,budget=budget,regime=regime if mode=='synthetic' else None,initial=initial,history=history,final=final,next=question)
        if mode=='synthetic':
            result['simulation']=dict(truth=truth[0].tolist(),hamming=float(((self.np.asarray(final['mastery'])>=.5)!=truth[0]).mean()))
        return result

    def compare(self,data):
        _,regime,_,seed,budget=self.params(dict(data,mode='synthetic'))
        world=self.r.world(regime,seed,n=1)
        names=data.get('models',list(MODELS))
        if not isinstance(names,list) or not names or len(names)>len(MODELS) or any(x not in MODELS for x in names) or len(set(names))!=len(names):
            raise ValueError('invalid comparison models')
        rows=[self.run(dict(model=name,mode='synthetic',regime=regime,seed=seed,budget=budget,steps=budget),world) for name in names]
        return dict(regime=regime,seed=seed,budget=budget,truth=world[0][0].tolist(),rows=rows,warning='One illustrative synthetic learner, not benchmark evidence.')

    def scale(self,data):
        k=integer(data.get('k',100),'skills',6,100)
        if k not in self.benchmark.SIZES: raise ValueError('unsupported benchmark size')
        seed=integer(data.get('seed',3100),'seed',0,2**32-1)
        return dict(k=k,seed=seed,rows=self.benchmark.run(k,seed),warning='One synthetic common-history numerical benchmark. Exact reference through 14 skills only.')

    def candidates(self,data):
        if data.get('archived',False) is True:
            docs=self.documents
        else:
            text=data.get('text','')
            if not isinstance(text,str) or not text.strip() or len(text)>12000:raise ValueError('provide 1–12000 characters of text')
            docs=[dict(id='manual-text',source='User-provided text (local)',text=text)]
        return self.extract.extract(docs,self.vocab)

    def evidence(self):
        with (AUDIT/'factorial_v2/results/effects.csv').open(encoding='utf-8',newline='') as f:
            factors=list(csv.DictReader(f))
        cdm=load(AUDIT/'multiskill/results/summary.json')
        cdm['contrasts']={reg:{name+'__minus__hyperedge_ig':v[reg] for name,v in cdm['contrasts'].items()} for reg in REGIMES}
        mirt=load(AUDIT/'mirt_v2/results/summary.json')
        mirt['contrasts']={reg:{name+'__minus__hyperedge_ig':v for name,v in group.items()} for reg,group in mirt['contrasts'].items()}
        replay=load(AUDIT/'replay_summary.json')
        with (AUDIT.parent/'results_delivery/summary.csv').open(encoding='utf-8',newline='') as f:
            frozen=list(csv.DictReader(f))
        original={'learners':6000,'means':{reg:{row['method']:{k:float(row[col]) for k,col in [('hamming','hamming_8'),('exact','exact_8'),('brier','brier_8'),('ece','ece_8')]} for row in frozen if row['regime']==reg} for reg in REGIMES},'contrasts':{reg:{'static_BKT__minus__hyperedge_IG (independent replay)':replay['direct_bkt'][reg]} for reg in REGIMES}}
        return dict(v3=load(AUDIT/'uncertainty_v3/results/summary.json'),newton=load(AUDIT/'uncertainty_v3/newton_results/summary.json'),cdm=cdm,mirt=mirt,original=original,scale=load(AUDIT/'scalable_v2/results/summary.json'),factors=factors,extraction=load(AUDIT/'extraction_v2/results/candidates.json'))

    def dispatch(self,route,data):
        if route=='/api/session':return self.run(data)
        if route=='/api/compare':return self.compare(data)
        if route=='/api/scale':return self.scale(data)
        if route=='/api/extract':return {'candidates':self.candidates(data)}
        if route=='/api/compile':
            decisions=data.get('decisions',[])
            if not isinstance(decisions,list) or len(decisions)>500:raise ValueError('invalid review list')
            return self.extract.compile_graph(self.vocab,self.candidates(data),decisions)
        raise ValueError('unknown endpoint')

class Classic:
    """Adapter around the published scalable engine, retaining static BKT selection."""
    def __init__(self,a,name,np,r):self.a,self.name,self.np,self.r=a,name,np,r;self.pending=None
    def snapshot(self):
        x={'mastery':self.a.marginals().tolist()}
        if self.a.method!='exact':x['particles']=self.a.diagnostics()
        return x
    def recommend(self):
        if len(self.a.history)>=self.a.budget:return None
        if self.pending is not None:return dict(self.pending)
        if self.name=='static_bkt':
            p=self.a.marginals();s=self.r.Q@(p*(1-p))/self.r.Q.sum(1);criterion='mean_tagged_mastery_variance'
        else:s=self.a.scores();criterion='mastery_profile_IG_nats' if self.a.method=='exact' else 'particle_IG_nats'
        j=int(self.np.argmax(self.np.where(self.a.eligible,s,-self.np.inf)))
        self.pending=dict(item=j,family=str(self.a.families[j]),predicted=float(self.a.weights@self.a.like[:,j]),score=float(s[j]),criterion=criterion)
        return dict(self.pending)
    def observe(self,correct):
        if self.pending is None:raise RuntimeError('recommend first')
        rec=dict(self.pending);self.a.observe(rec['item'],correct);self.pending=None
        return dict(rec,correct=correct,**self.snapshot())

def make_server(research,port=8765):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,fmt,*args):pass  # No response histories in logs.
        def safe(self):
            port=self.server.server_port
            host=self.headers.get('Host','');origin=self.headers.get('Origin')
            return host in (f'127.0.0.1:{port}',f'localhost:{port}') and origin in (None,f'http://{host}')
        def send(self,status,data,mime='application/json; charset=utf-8'):
            if not isinstance(data,bytes):data=json.dumps(data,allow_nan=False,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer');self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'");self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if not self.safe():return self.send(403,{'error':'Local requests only'})
            try:
                if self.path=='/':return self.send(200,(HERE/'index.html').read_bytes(),'text/html; charset=utf-8')
                if self.path=='/api/meta':return self.send(200,research.metadata())
                if self.path=='/api/evidence':return self.send(200,research.evidence())
                if self.path=='/favicon.ico':return self.send(204,b'','image/x-icon')
                return self.send(404,{'error':'Not found'})
            except Exception as e:
                print('GET failed:',type(e).__name__,file=sys.stderr);return self.send(500,{'error':'Unable to load research data; check the terminal.'})
        def do_POST(self):
            if not self.safe():return self.send(403,{'error':'Local requests only'})
            if self.headers.get_content_type()!='application/json':return self.send(415,{'error':'JSON required'})
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=MAX_BODY:return self.send(413,{'error':'Invalid request size'})
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):raise ValueError('JSON object required')
                return self.send(200,research.dispatch(self.path,data))
            except (ValueError,TypeError,KeyError) as e:return self.send(400,{'error':str(e)[:250]})
            except Exception as e:
                print('POST failed:',type(e).__name__,str(e)[:200],file=sys.stderr);return self.send(500,{'error':'Model request failed; check the terminal.'})
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);server.daemon_threads=True;return server

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8765);p.add_argument('--no-browser',action='store_true');args=p.parse_args()
    research=Research();server=make_server(research,args.port);url=f'http://127.0.0.1:{server.server_port}/'
    print('KNIGHT-A Research Workbench:',url,'\nCtrl+C to stop. No external API or persisted responses.',flush=True)
    if not args.no_browser:threading.Timer(.25,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
