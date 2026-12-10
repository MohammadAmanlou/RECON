"""Controlled generator factorial, fixed model parameters and paired common randomness."""
import argparse, csv, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import replay_audit as r
sys.path.insert(0,str(ROOT.parent/'multiskill'))
from compare import likelihood
FACTORS=('edge_deletion','additive_latent','compensatory_response','heterogeneity')
CELLS=list(itertools.product((0,1),repeat=4))
SEEDS=range(4100,4112)
N=50
ARMS={'hyperedge_shared':('hyperedge','dina',r.FIT['hyperedge']),
      'pairwise_shared':('pairwise','dina',r.FIT['hyperedge']),
      'compensatory_shared':('pairwise','compensatory',r.FIT['hyperedge']),
      'pairwise_frozen':('pairwise','dina',r.FIT['pairwise'])}
MODELS={name:(r.prior(f,p),likelihood(kind,p)) for name,(f,kind,p) in ARMS.items()}


def base_world(seed,n=N):
    g=np.random.default_rng(np.random.SeedSequence([seed,410]))
    return dict(root=g.uniform(.35,.75,2),b=g.uniform(-1.8,-.6,6),w=g.uniform(1.5,3.2,6),
                deleted=((5,3),(2,1))[int(g.integers(2))],slip=g.uniform(.15,.30,len(r.F)),guess=g.uniform(.20,.35,len(r.F)),
                u=g.normal(size=n),mastery_uniform=g.random((n,6)),response_uniform=g.random((n,len(r.F))))


def generate(base,cell):
    delete,additive,comp,hetero=cell;parents=dict(r.P)
    if delete:
        child,parent=base['deleted'];parents[child]=tuple(p for p in parents[child] if p!=parent)
    u=.6*base['u'] if hetero else np.zeros_like(base['u'])
    z=np.zeros_like(base['mastery_uniform'],dtype=np.uint8)
    for j in range(6):
        if j<2:p=base['root'][j]
        else:
            x=z[:,parents[j]];f=x.mean(1) if additive else x.prod(1)
            p=r.sigmoid(base['b'][j]+base['w'][j]*f+u)
        z[:,j]=base['mastery_uniform'][:,j]<p
    frac=z@r.Q.T/r.Q.sum(1);g=base['guess'];s=base['slip']
    if comp:
        lo=np.log(g/(1-g));hi=np.log((1-s)/s)
        p=r.sigmoid(lo+(hi-lo)*frac+.8*u[:,None])
    else:p=np.where(frac==1,1-s,g)
    return z,base['response_uniform']<p,p


def assess(p0,like,answers):
    """Batched independent learners. Policy scores only posterior and eligibility."""
    n=len(answers);p=np.tile(p0,(n,1));eligible=np.ones((n,len(r.F)),bool)
    noise=r.entropy(like);selected=[];idx=np.arange(n)
    for _ in range(8):
        scores=r.entropy(p@like)-p@noise
        j=np.argmax(np.where(eligible,scores,-np.inf),axis=1);selected.append(j)
        l=like[:,j].T;p*=np.where(answers[idx,j,None],l,1-l);p/=p.sum(1,keepdims=True)
        eligible &= r.F[None,:]!=r.F[j,None]
    return p@r.S,np.array(selected).T,p


def summarize_seed(cell_values):
    x=np.array([cell_values[c] for c in CELLS]);arr=np.array(CELLS);res={}
    for i,name in enumerate(FACTORS):res[name]=float(x[arr[:,i]==1].mean()-x[arr[:,i]==0].mean())
    for i,j in itertools.combinations(range(4),2):
        # Difference-in-differences, averaging the other two factors.
        res[FACTORS[i]+' x '+FACTORS[j]]=float(sum((1 if a==b else -1)*x[(arr[:,i]==a)&(arr[:,j]==b)].mean() for a,b in itertools.product((0,1),repeat=2)))
    return res


def interval(v):
    v=np.asarray(v);boot=np.random.default_rng(990002).choice(v,(10000,len(v)),replace=True).mean(1)
    return {'mean':float(v.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'n_seeds':len(v)}


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    files=[ROOT/'factorial.py',ROOT/'PROTOCOL.md',ROOT.parent/'replay_audit.py',ROOT.parent/'multiskill'/'compare.py']
    manifest={'factors':FACTORS,'seeds':list(SEEDS),'learners_per_cell_seed':N,'budget':8,'arms':ARMS,'hashes':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'numpy':np.__version__,'python':sys.version,'tie_note':'Batched floating-point scoring may choose a different numerically tied item than the original scalar implementation.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]
    for seed in SEEDS:
        base=base_world(seed)
        for cell in CELLS:
            z,y,_=generate(base,cell)
            for name,(p0,l) in MODELS.items():
                start=time.perf_counter();m,_,_=assess(p0,l,y);err=(m>=.5)!=z
                rows.append(dict(seed=seed,cell=''.join(map(str,cell)),method=name,hamming=float(err.mean()),exact=float((~err.any(1)).mean()),brier=float(((m-z)**2).mean()),seconds=time.perf_counter()-start))
        print('Completed seed',seed,flush=True)
    (out/'per_cell_seed.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    lookup={(v['seed'],v['cell'],v['method']):v for v in rows}
    contrasts=('pairwise_shared','pairwise_frozen','compensatory_shared');summary=[];effects={}
    for method in contrasts:
        seed_cells={seed:{c:lookup[seed,''.join(map(str,c)),method]['hamming']-lookup[seed,''.join(map(str,c)),'hyperedge_shared']['hamming'] for c in CELLS} for seed in SEEDS}
        for c in CELLS:
            cs=''.join(map(str,c));s=interval([seed_cells[seed][c] for seed in SEEDS]);means={a:float(np.mean([lookup[seed,cs,a]['hamming'] for seed in SEEDS])) for a in ARMS}
            summary.append({'contrast':method,'cell':cs,**s,'hamming_by_arm':means})
        seed_effects=[summarize_seed(v) for v in seed_cells.values()];effects[method]={k:interval([v[k] for v in seed_effects]) for k in seed_effects[0]}
    (out/'summary.json').write_text(json.dumps({'cells':summary,'effects':effects},indent=2,allow_nan=False)+'\n')
    with (out/'cells.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['contrast','cell','mean','ci_low','ci_high',*ARMS]);w.writerows([[v['contrast'],v['cell'],v['mean'],*v['ci95'],*[v['hamming_by_arm'][a] for a in ARMS]] for v in summary])
    with (out/'effects.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['contrast','factor','mean','ci_low','ci_high']);w.writerows([[method,k,v['mean'],*v['ci95']] for method,a in effects.items() for k,v in a.items()])
    print('Rows:',len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);main(p.parse_args().out)
