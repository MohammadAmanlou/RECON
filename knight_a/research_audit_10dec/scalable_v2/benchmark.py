"""Frozen matched-model numerical benchmark; no educational efficacy claim."""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from engine import Model, Assessment
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import replay_audit as r

SIZES=(6,10,14,20,50,100)
SEEDS=range(3100,3110)

def model(k):
    parents=dict(r.P);parents.update({j:(j-2,j-1) for j in range(6,k)})
    if k==6:tags=tuple(r.tags);families=tuple(r.F.tolist())
    else:
        tags=tuple((j,) for j in range(k))+tuple(tuple(sorted((j,(j+1)%k))) for j in range(k))
        families=tuple(range(len(tags)))
    return Model(k,parents,tags,families)


def run(k,seed):
    m=model(k);rng=np.random.default_rng(np.random.SeedSequence([seed,k,1]))
    truth=m.prior_sample(1,rng)[0];answers=rng.random(len(m.tags))<m.likelihood(truth[None,:])[0]
    ids=[];eligible=np.ones(len(m.tags),bool);families=np.array(m.families)
    for _ in range(8):
        j=int(rng.choice(np.flatnonzero(eligible)));ids.append(j);eligible &= families!=families[j]
    hist=[(j,bool(answers[j])) for j in ids]
    methods=['exact','is','rm'] if k<=14 else ['is','rm']
    traces={};rows=[]
    for method in methods:
        start=time.perf_counter();a=Assessment(m,method,seed=np.random.SeedSequence([seed,k,2]),budget=8)
        marg=[a.marginals()];scores=[];selected=[]
        for j,y in hist:
            ss=a.scores();ss[~a.eligible]=-np.inf;scores.append(ss);selected.append(a.recommend());a.observe(j,y);marg.append(a.marginals())
        elapsed=(time.perf_counter()-start)*1000
        marg=np.array(marg);scores=np.array(scores);final=marg[-1];traces[method]=(marg,scores,selected)
        row=dict(k=k,seed=seed,method=method,ms=elapsed,hamming=float(((final>=.5)!=truth).mean()),brier=float(((final-truth)**2).mean()),**a.diagnostics())
        if 'exact' in traces and method!='exact':
            em,es,ej=traces['exact'];row['mae']=float(np.abs(marg-em).mean());row['final_mae']=float(np.abs(final-em[-1]).mean());row['ig_regret']=float(np.mean(es[np.arange(8),ej]-es[np.arange(8),selected]))
        rows.append(row)
    return rows


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    manifest={'sizes':SIZES,'seeds':list(SEEDS),'particles':512,'threshold':.5,'sweeps':2,'budget':8,'numpy':np.__version__,'python':sys.version,'hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'engine.py',ROOT/'benchmark.py',ROOT/'PROTOCOL.md',ROOT.parent/'replay_audit.py')}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]
    for k in SIZES:
        for seed in SEEDS:rows.extend(run(k,seed))
        print('Completed K=',k,flush=True)
    (out/'per_history.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    keys=sorted(set().union(*(row.keys() for row in rows)) - {'k','seed','method'});summary=[]
    for k in SIZES:
        for method in ('exact','is','rm'):
            sub=[x for x in rows if x['k']==k and x['method']==method]
            if not sub:continue
            row={'k':k,'method':method,'n':len(sub)}
            for key in keys:
                if key in sub[0]:row[key]=float(np.mean([x[key] for x in sub]));row[key+'_min']=float(min(x[key] for x in sub));row[key+'_max']=float(max(x[key] for x in sub))
            summary.append(row)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    keys=['k','method','n','ms','array_KiB','min_pre_ess','min_pre_ess_min','final_ess','unique_fraction','resamples','mae','final_mae','ig_regret','hamming','brier']
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(summary)
    print('Rows:',len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
