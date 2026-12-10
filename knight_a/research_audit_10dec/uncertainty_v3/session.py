"""Incremental no-oracle assessment for v3; verify frozen artifacts or run a session."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.special import expit
import refine as m
import newton
ROOT=m.ROOT
MODELS=('graph_newton','full_newton','graph_em','graph_fixed','mirt_correlated_risk','mirt_correlated_ig','mirt_independent_risk','mirt_v2_ig')

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))

class Session:
    def __init__(self,model,budget=8):
        if not 1<=budget<=len(set(m.F)):raise ValueError('invalid budget')
        if model not in MODELS:raise ValueError(model)
        self.model=model;self.budget=budget;self.history=[];self.pending=None;self.eligible=np.ones(m.NQ,bool);self.graph=None
        old=load(ROOT/'results/fit_manifest.json')
        if model.startswith(('graph','full')):
            full=model.startswith('full');name='full' if full else 'graph';weights=load(ROOT/'newton_results/fit_manifest.json')['models'][name]['weights'] if model.endswith('newton') else old['mix'][name]['initial' if model=='graph_fixed' else 'weights'];self.graph=m.GraphMixture(weights,full);self.p=self.graph.p0[None].copy()
        else:
            if model=='mirt_v2_ig':t,self.p=m.gh3();self.l=expit(t@np.asarray(m.OLD['a']).T+m.OLD['b']);oldmap=np.asarray(m.OLD['mastery_mapping']);self.feat=expit(t*oldmap[:,1]+oldmap[:,0])
            else:
                cfg=old['mirt']['independent' if 'independent' in model else 'correlated'];t,self.p=m.sobol(11,cfg['rho']);self.l=expit(t@np.asarray(cfg['a']).T+cfg['b']);self.feat=m.mapping_features(t,cfg['mapping'])
            self.p=self.p[None].copy();self.noise=m.r.entropy(self.l);self.lf=(self.l[:,:,None]*self.feat[:,None,:]).reshape(len(self.l),-1)
    def snapshot(self):
        if self.graph:
            p=self.p.sum(1);co=self.graph.posterior_components(self.p)[0];pg=co.sum(0);edge=pg@self.graph.inc
            return {'mastery':(p@m.S)[0].tolist(),'model_family_probability':dict(zip(m.names,co.sum(1).tolist())),'edge_inclusion':{f'S{pa+1}->S{ch+1}':float(v) for (pa,ch),v in zip(self.graph.edges,edge)},'graph_entropy_nats':float(-np.sum(pg*np.log(np.maximum(pg,1e-300)))),'effective_components':float(1/np.sum(co**2)),'top_graphs':[{'parents':{f'S{j+1}':[f'S{k+1}' for k in ps] for j,ps in self.graph.gs[i][0].items()},'probability':float(pg[i])} for i in np.argsort(-pg)[:3]]}
        return {'mastery':(self.p@self.feat)[0].tolist()}
    def recommend(self):
        if len(self.history)>=self.budget:return None
        if self.pending is not None:return dict(self.pending)
        if self.graph:score,pred=self.graph.score(self.p);criterion='mastery_profile_IG_nats'
        else:
            pred=self.p@self.l
            if self.model.endswith('risk'):score=m.risk_scores(self.p,self.l,self.feat,self.lf);criterion='expected_marginal_Hamming_risk_reduction'
            else:score=m.r.entropy(pred)-self.p@self.noise;criterion='latent_trait_IG_nats'
        j=int(np.argmax(np.where(self.eligible,score[0],-np.inf)));self.pending=dict(item=j,family=str(m.F[j]),predicted=float(pred[0,j]),score=float(score[0,j]),criterion=criterion);return dict(self.pending)
    def observe(self,correct):
        if self.pending is None:raise RuntimeError('recommend before observe')
        if not isinstance(correct,(bool,np.bool_)):raise ValueError('correct must be boolean')
        rec=dict(self.pending);j=rec['item'];l=self.graph.likes[:,:,j] if self.graph else self.l[:,j];self.p*=l if correct else 1-l;self.p/=self.p.sum();self.eligible &= m.F!=m.F[j];self.pending=None;rec.update(correct=bool(correct),**self.snapshot());self.history.append(rec);return rec

def bank_load(path):
    bank=load(path)
    if len(bank)!=m.NQ:raise ValueError('bank length mismatch')
    if len({q[0] for q in bank})!=len(bank) or any(len(q[2])!=4 or q[3] not in 'ABCD' for q in bank):raise ValueError('invalid bank')
    if [q[5] for q in bank]!=m.F.tolist() or [tuple(int(s[1:])-1 for s in q[4]) for q in bank]!=m.r.tags:raise ValueError('bank family or tag mismatch')
    return bank

def run(model,bank,budget=8,simulate=False,regime='mismatch',seed=17,out=None):
    a=Session(model,budget);initial=a.snapshot();truth=answers=None
    if simulate:truth,answers=m.r.world(regime,seed,n=1)
    while (rec:=a.recommend()) is not None:
        q=bank[rec['item']];print(f"Q{len(a.history)+1}: {q[1]} | P(correct)={rec['predicted']:.3f}; {rec['criterion']}={rec['score']:.5f}")
        if simulate:correct=bool(answers[0,rec['item']]);print('  Simulated response observed')
        else:
            for k,v in zip('ABCD',q[2]):print(f'  {k}. {v}')
            while (reply:=input('Your option: ').strip().upper()) not in ('A','B','C','D'):print('Choose A/B/C/D.')
            correct=reply==q[3]
        res=a.observe(correct);print('  Mastery:',np.round(res['mastery'],3).tolist())
        if a.graph:print('  Edge inclusion:',{k:round(v,3) for k,v in res['edge_inclusion'].items()})
    result={'model':model,'mode':'illustrative synthetic session' if simulate else 'manual assessment (not a validated student diagnosis)','initial':initial,'history':[dict(x,id=bank[x['item']][0]) for x in a.history],'final':a.snapshot()}
    if simulate:result['simulation']={'regime':regime,'seed':seed,'truth':truth[0].tolist(),'hamming':float(((np.asarray(result['final']['mastery'])>=.5)!=truth[0]).mean())}
    if out:m.save(out,result)
    return result

def verify(previous=False):
    mfit=load(ROOT/'results/fit_manifest.json');nfit=load(ROOT/'newton_results/fit_manifest.json');assert mfit['hashes']==m.hashes() and nfit['hashes']==newton.hashes()
    count=len(mfit['hashes'])+len(nfit['hashes'])
    for sub in ('results','newton_results'):
        p=ROOT/sub;marker=load(p/'evaluation_started.json');summary=load(p/'summary.json');assert marker['fit_sha256']==m.sha(p/'fit_manifest.json')==summary['fit_sha256'];count+=2
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        expected,path=line.split('  ',1);assert m.sha(ROOT/path)==expected,path;count+=1
    archive=ROOT.parent/'mirt_v2/results/fit_manifest.json'
    if archive.exists():
        old=load(archive);assert all(m.OLD[k]==old[k] for k in m.OLD);count+=1
    else:print('Original v2 fit file absent; standalone v3 check only.')
    print(f'PASS {count} hash/lineage checks',flush=True)
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1';subprocess.run([sys.executable,'-m','unittest','-v','test_refine','test_newton','test_session'],cwd=ROOT,env=env,check=True)
    if previous:subprocess.run([sys.executable,'knight_cli.py','verify','--original'],cwd=ROOT.parent,env=env,check=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True);v=sub.add_parser('verify');v.add_argument('--previous',action='store_true');a=sub.add_parser('assess');a.add_argument('--model',choices=MODELS,default='graph_newton');a.add_argument('--budget',type=int,default=8);a.add_argument('--simulate',action='store_true');a.add_argument('--regime',choices=list(m.r.REG),default='mismatch');a.add_argument('--seed',type=int,default=17);a.add_argument('--out');a.add_argument('--bank',type=Path,default=ROOT.parent/'demo_v2/bank.json');x=p.parse_args()
    if x.command=='verify':verify(x.previous)
    else:run(x.model,bank_load(x.bank),x.budget,x.simulate,x.regime,x.seed,x.out)
if __name__=='__main__':main()
