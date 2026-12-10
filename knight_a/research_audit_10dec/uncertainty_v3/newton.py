"""Direct simplex MAP fit for the same graph mixture; separate frozen run."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import refine as m
ROOT=m.ROOT
FRESH={reg:list(range(s,s+20)) for reg,s in zip(m.r.REG,(7000,7100,7200))}

def solve(loge,pi,start,cap=100):
    n=len(loge); shape=np.shape(pi);alpha=20*np.asarray(pi).ravel();w=np.asarray(start).ravel().copy();offset=loge.max(1);E=np.exp(loge-offset[:,None]);trace=[]
    def obj(w):return -float(np.log(E@w).sum()+offset.sum()+alpha@np.log(w))
    for i in range(cap+1):
        val=obj(w);trace.append(val);d=E@w;g=-(E.T@(1/d)+alpha/w);station=float(np.max(abs(g-g.mean()))/n)
        if station<=1e-8 or i==cap:break
        H=(E/d[:,None]).T@(E/d[:,None])+np.diag(alpha/w**2);one=np.ones(len(w));A=np.block([[H,one[:,None]],[one[None,:],np.zeros((1,1))]]);step=np.linalg.solve(A,np.r_[-g,0])[:-1];neg=step<0;t=min(1.,.99*np.min(-w[neg]/step[neg])) if neg.any() else 1.
        for _ in range(60):
            v=w+t*step
            if np.all(v>0) and obj(v)<=val+1e-4*t*(g@step)+1e-10:break
            t*=.5
        else:raise RuntimeError('Newton line search failed')
        w=v/w.sum()
    if np.any(np.diff(trace)>1e-8) or np.any(w<=0) or not np.isclose(w.sum(),1):raise RuntimeError('invalid simplex solution')
    return w.reshape(shape),dict(iterations=i,converged=station<=1e-8,tangent_gradient_per_learner=station,objective=trace,max_weight_change=float(np.max(abs(w-np.asarray(start).ravel()))))

def hashes():return {str(p.relative_to(ROOT)):m.sha(p) for p in (ROOT/'newton.py',ROOT/'NEWTON_PROTOCOL.md',ROOT/'refine.py',ROOT/'results/fit_manifest.json')}
def fit(out):
    out.mkdir(parents=True,exist_ok=False);prior=json.loads((ROOT/'results/fit_manifest.json').read_text());z,ids,obs=m.development();y,n=m.counts(ids,obs);models={}
    for full in (False,True):
        name='full' if full else 'graph';_,p,pi=m.components(full);w,d=solve(m.comp_evidence(y,n,p),pi,prior['mix'][name]['weights']);models[name]={'weights':w.tolist(),'diagnostics':d};print(name,d,flush=True)
    if not all(v['diagnostics']['converged'] for v in models.values()):raise RuntimeError('stationarity not met; do not evaluate')
    m.save(out/'fit_manifest.json',dict(hashes=hashes(),dev=m.DEV,fresh=FRESH,models=models))

def fresh(out):
    path=out/'fit_manifest.json';v=json.loads(path.read_text());assert v['hashes']==hashes() and v['fresh']==FRESH;m.save(out/'evaluation_started.json',{'fit_sha256':m.sha(path)})
    old=json.loads((ROOT/'results/fit_manifest.json').read_text());arms={}
    for name in m.names:
        p=m.prior_graph(name,m.r.P);l=m.family_like(name);arms[name+'_ig']=lambda y,p=p,l=l:m.assess(p,l,m.S,y)
    p=m.prior_graph('pairwise_dina',m.r.P);l=m.family_like('pairwise_dina');arms['static_bkt']=lambda y,p=p,l=l:m.assess(p,l,m.S,y,'static')
    for name,kind,full in [('graph_newton','new',False),('full_newton','new',True),('graph_em','old',False),('full_em','old',True),('graph_fixed','initial',False)]:
        family='full' if full else 'graph';weights=v['models'][family]['weights'] if kind=='new' else old['mix'][family]['initial' if kind=='initial' else 'weights'];arms[name]=m.GraphMixture(weights,full).assess
    rows=[]
    for reg,seeds in FRESH.items():
        for seed in seeds:
            z,y=m.r.world(reg,seed)
            for name,fn in arms.items():
                start=time.perf_counter();p,ids,rb,d=fn(y);assert all(len(set(m.F[j]))==8 for j in ids);rows.append(dict(regime=reg,seed=seed,method=name,**m.metrics(p,z),response_brier=rb,seconds=time.perf_counter()-start,**d))
        print('Finished',reg,flush=True)
    m.save(out/'per_world.json',rows);keys=('hamming','exact','brier','ece','response_brier','seconds');means={};contrasts={}
    for reg,seeds in FRESH.items():
        a={(x['seed'],x['method']):x for x in rows if x['regime']==reg};means[reg]={name:{k:float(np.mean([a[s,name][k] for s in seeds])) for k in keys} for name in arms};contrasts[reg]={}
        for base,new in [('full_newton','graph_newton'),('graph_em','graph_newton'),('full_em','full_newton'),('hyperedge_dina_ig','graph_newton')]:
            d={}
            for k in keys:
                x=np.array([a[s,base][k]-a[s,new][k] for s in seeds])*(-1 if k=='exact' else 1);bs=np.random.default_rng(990008).choice(x,(10000,len(x)),replace=True).mean(1);d[k]={'mean':float(x.mean()),'ci95':np.percentile(bs,[2.5,97.5]).tolist()}
            contrasts[reg][base+'__minus__'+new]=d
    m.save(out/'summary.json',dict(fit_sha256=m.sha(path),means=means,contrasts=contrasts,worlds=60,learners=6000,arms=list(arms)))
    with (out/'summary.csv').open('x',newline='') as f:
        wr=csv.writer(f);wr.writerow(['regime','method',*keys]);wr.writerows([reg,name,*[v[k] for k in keys]] for reg,a in means.items() for name,v in a.items())
    print('Primary',contrasts['mismatch']['full_newton__minus__graph_newton']['hamming'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','fresh']);p.add_argument('--out',type=Path,required=True);a=p.parse_args();(fit if a.stage=='fit' else fresh)(a.out)
