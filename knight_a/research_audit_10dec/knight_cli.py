"""Unified KNIGHT-A research extension CLI. Never overwrite archived runs."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SUITES=(('.', 'test_replay'),('multiskill','test_compare'),('scalable_v2','test_engine'),('factorial_v2','test_factorial'),('extraction_v2','test_extract'),('mirt_v2','test_mirt'),('.', 'test_cli'))


def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify_hashes():
    n=0
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        expected,name=line.split('  ',1)
        if digest(ROOT/name)!=expected:raise ValueError('Original audit hash mismatch: '+name)
        n+=1
    locations=[('multiskill','fit_manifest.json',{'compare.py':'multiskill/compare.py','replay_audit.py':'replay_audit.py','PROTOCOL.md':'multiskill/PROTOCOL.md'}),
               ('scalable_v2','manifest.json',{'engine.py':'scalable_v2/engine.py','benchmark.py':'scalable_v2/benchmark.py','PROTOCOL.md':'scalable_v2/PROTOCOL.md','replay_audit.py':'replay_audit.py'}),
               ('factorial_v2','manifest.json',{'factorial.py':'factorial_v2/factorial.py','PROTOCOL.md':'factorial_v2/PROTOCOL.md','replay_audit.py':'replay_audit.py','compare.py':'multiskill/compare.py'}),
               ('extraction_v2','manifest.json',None),('mirt_v2','fit_manifest.json',{})]
    for sub,file,mapping in locations:
        manifest=load(ROOT/sub/'results'/file)
        for name,expected in manifest['hashes'].items():
            target=(ROOT/sub/name) if mapping is None else ROOT/mapping.get(name,name)
            if digest(target)!=expected:raise ValueError('Manifest hash mismatch: '+str(target))
            n+=1
    for sub in ('multiskill','mirt_v2'):
        p=ROOT/sub/'results';marker=load(p/'evaluation_started.json');summary=load(p/'summary.json')
        if marker['fit_sha256']!=digest(p/'fit_manifest.json') or summary['fit_sha256']!=marker['fit_sha256']:raise ValueError('Fit lineage mismatch: '+sub)
        n+=2
    return n


def command(args,cwd):
    env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1';return subprocess.run([sys.executable,*args],cwd=cwd,env=env,check=True)


def verify(original=False):
    n=verify_hashes();print(f'PASS {n} archived hash and fit-lineage checks',flush=True)
    for sub,name in SUITES:command(['-m','unittest','-v',name],ROOT/sub)
    if original:
        repo=ROOT.parent.parent
        if not (repo/'knight_a'/'assessment.py').exists():raise FileNotFoundError('Original repository not present at expected location')
        command(['knight_a/validate_freeze.py'],repo);command(['-m','unittest','knight_a.test_assessment','-v'],repo)
    print('PASS all requested Python suites',flush=True)


def session(model_name,method,seed,budget,simulate,output,graph_path=None,bank_path=None,params=None):
    import numpy as np
    sys.path.insert(0,str(ROOT/'scalable_v2'));from engine import Model,Assessment
    sys.path.insert(0,str(ROOT/'extraction_v2'));from extract import model_from_graph
    fit=load(ROOT/'multiskill/results/fit_manifest.json')['fit']
    kinds={'pairwise_dina':('pairwise','dina'),'hyperedge_dina':('hyperedge','dina'),'pairwise_compensatory':('pairwise','compensatory')};prior,response=kinds[model_name]
    if bool(graph_path)!=bool(bank_path):raise ValueError('provide both custom graph and bank')
    if graph_path:
        if params is None:raise ValueError('custom graph requires explicit uncalibrated or externally fitted parameters')
        graph=load(graph_path);bank=load(bank_path);model=model_from_graph(graph,bank,params=tuple(params),prior_kind=prior,response_kind=response);skills=graph['skills']
        source='custom graph and item bank; calibration not verified'
    else:
        if params is not None:raise ValueError('do not override frozen default model parameters')
        import replay_audit as r
        raw=load(ROOT/'demo_v2'/'bank.json');skills=['S'+str(i+1) for i in range(6)]
        bank=[dict(id=q[0],question=q[1],options=dict(zip('ABCD',q[2])),key=q[3],skills=q[4],family=q[5]) for q in raw]
        if tuple(tuple(skills.index(s) for s in item['skills']) for item in bank)!=tuple(r.tags) or [item['family'] for item in bank]!=r.F.tolist():raise ValueError('frozen bank tag/family mismatch')
        model=Model(6,r.P,tuple(r.tags),tuple(r.F.tolist()),params=tuple(fit[model_name]),prior_kind=prior,response_kind=response);source='original frozen recognition bank and development parameters'
    if len({q['id'] for q in bank})!=len(bank) or any(q['key'] not in q['options'] or not q['options'] for q in bank):raise ValueError('invalid question IDs/options/keys')
    a=Assessment(model,method,seed=seed,budget=budget);trace=[];truth=None;answers=None
    if simulate:
        rr=np.random.default_rng(np.random.SeedSequence([seed,917]));truth=model.prior_sample(1,rr)[0];answers=rr.random(len(bank))<model.likelihood(truth[None,:])[0]
    initial=a.marginals().tolist()
    for step in range(budget):
        j=a.recommend();q=bank[j];pred=float(a.weights@a.like[:,j]);ig=float(a.scores()[j]);print(f'Q{step+1}: {q["question"]} (P(correct)={pred:.3f}; IG={ig:.4f})')
        if simulate:y=bool(answers[j]);print('  Simulated response observed')
        else:
            for k,v in q['options'].items():print(f'  {k}. {v}')
            while (reply:=input('Your option: ').strip().upper()) not in q['options']:print('Choose a listed option.')
            y=reply==q['key']
        a.observe(j,y);trace.append(dict(id=q['id'],family=q['family'],correct=y,predicted=pred,ig=ig,mastery=a.marginals().tolist()))
    result=dict(source=source,mode='illustrative simulation' if simulate else 'manual assessment',model=model_name,engine=method,seed=seed,budget=budget,skills=skills,initial=initial,history=trace,final=a.marginals().tolist(),diagnostics=a.diagnostics())
    if simulate:result['simulation']={'planted_profile':truth.tolist(),'hamming':float(((a.marginals()>=.5)!=truth).mean())}
    print('Estimated mastery:',dict(zip(skills,result['final'])))
    if output:
        with Path(output).open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    return result


def reproduce(name,out):
    out=Path(out).resolve()
    if out.exists():raise FileExistsError('Use fresh output directory')
    if name=='scale':command(['benchmark.py','--out',str(out)],ROOT/'scalable_v2')
    elif name=='factorial':command(['factorial.py','--out',str(out)],ROOT/'factorial_v2')
    elif name in ('multiskill','mirt'):
        sub,script=('multiskill','compare.py') if name=='multiskill' else ('mirt_v2','mirt.py')
        command([script,'tune','--out',str(out)],ROOT/sub);command([script,'fresh','--out',str(out)],ROOT/sub)
    else:raise ValueError(name)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('verify');v.add_argument('--original',action='store_true')
    a=sub.add_parser('assess');a.add_argument('--model',choices=['pairwise_dina','hyperedge_dina','pairwise_compensatory'],default='hyperedge_dina');a.add_argument('--engine',choices=['exact','is','rm'],default='exact');a.add_argument('--seed',type=int,default=17);a.add_argument('--budget',type=int,default=8);a.add_argument('--simulate',action='store_true');a.add_argument('--out');a.add_argument('--graph');a.add_argument('--bank');a.add_argument('--params',nargs=5,type=float)
    r=sub.add_parser('reproduce');r.add_argument('experiment',choices=['scale','factorial','multiskill','mirt']);r.add_argument('--out',required=True)
    e=sub.add_parser('extract');e.add_argument('--documents',required=True);e.add_argument('--vocabulary',required=True);e.add_argument('--out',required=True)
    c=sub.add_parser('compile');c.add_argument('--vocabulary',required=True);c.add_argument('--candidates',required=True);c.add_argument('--reviews',required=True);c.add_argument('--out',required=True)
    x=p.parse_args()
    if x.command=='verify':verify(x.original)
    elif x.command=='assess':session(x.model,x.engine,x.seed,x.budget,x.simulate,x.out,x.graph,x.bank,x.params)
    elif x.command=='reproduce':reproduce(x.experiment,x.out)
    else:
        sys.path.insert(0,str(ROOT/'extraction_v2'));from extract import extract,compile_graph,save
        vocabulary=load(x.vocabulary)
        if x.command=='extract':save(x.out,extract(load(x.documents),vocabulary))
        else:save(x.out,compile_graph(vocabulary,load(x.candidates),load(x.reviews)))
if __name__=='__main__':main()
