"""Q-constrained six-dimensional 2PL with quadrature, EM and mastery mapping."""
import argparse, csv, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
import scipy
from scipy.special import expit, logsumexp
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent));import replay_audit as r
sys.path.insert(0,str(ROOT.parent/'multiskill'));import compare as c
DEV=c.DEV
FRESH={k:list(range(s,s+20)) for k,s in zip(r.REG,(5000,5100,5200))}


def quadrature(k):
    z,w=np.polynomial.hermite.hermgauss(3);z=z*np.sqrt(2);w=w/np.sqrt(np.pi)
    indices=np.array(list(itertools.product(range(3),repeat=k)));return z[indices],w[indices].prod(1)


def observed_counts(ids,obs,nitems):
    correct=np.zeros((len(ids),nitems));wrong=correct.copy();ix=np.arange(len(ids))[:,None]
    np.add.at(correct,(ix,ids),obs);np.add.at(wrong,(ix,ids),1-obs)
    return correct,wrong


def likelihood(theta,a,b):return expit(theta@a.T+b)

def posterior(theta,a,b,prior,correct,wrong):
    eta=theta@a.T+b;logl=-np.logaddexp(0,-eta);logn=-np.logaddexp(0,eta)
    lp=correct@logl.T+wrong@logn.T+np.log(prior)
    norm=logsumexp(lp,axis=1);return np.exp(lp-norm[:,None]),float(norm.sum())


def fit_em(theta,prior,q,correct,wrong,max_iter=30):
    a=q.astype(float).copy();b=np.zeros(len(q));trace=[];reason='iteration cap';failures=[]
    def obj(a,b):
        p,ll=posterior(theta,a,b,prior,correct,wrong);return p,ll-.5*((a*a).sum()+(b*b).sum())
    post,old=obj(a,b);trace.append(old)
    for i in range(max_iter):
        succ=post.T@correct;fail=post.T@wrong;na=a.copy();nb=b.copy()
        for j,tags in enumerate(q):
            ix=np.flatnonzero(tags);X=np.column_stack([np.ones(len(theta)),theta[:,ix]]);s=succ[:,j];n=s+fail[:,j]
            def loss(v):
                eta=X@v;f=np.sum(n*np.logaddexp(0,eta)-s*eta)+.5*(v@v);return f,X.T@(n*expit(eta)-s)+v
            x=np.r_[b[j],a[j,ix]];res=minimize(loss,x,jac=True,method='L-BFGS-B',bounds=[(-4,4)]+[(.05,4)]*len(ix),options={'ftol':1e-10,'gtol':1e-7,'maxiter':100})
            if not res.success:failures.append({'iteration':i+1,'item':j,'message':str(res.message)})
            if not np.isfinite(res.fun) or res.fun>loss(x)[0]+1e-8:raise RuntimeError('invalid EM M-step')
            nb[j]=res.x[0];na[j,ix]=res.x[1:]
        newpost,new=obj(na,nb)
        if new<old-1e-7:raise RuntimeError('EM penalized objective decreased')
        trace.append(new);a,b,post=na,nb,newpost
        print('EM',i+1,new,flush=True)
        if abs(new-old)<=1e-6*max(1.,abs(old)):reason='relative objective tolerance';break
        old=new
    return a,b,post,{'objective':trace,'iterations':len(trace)-1,'termination':reason,'m_step_warnings':failures}


def fit_mapping(theta,post,z):
    mapping=[];status=[]
    for j in range(theta.shape[1]):
        X=np.column_stack([np.ones(len(theta)),theta[:,j]])
        def loss(v):
            f=expit(X@v);p=post@f;d=p-z[:,j];grad=(2/len(z))*((post.T@d)*f*(1-f))@X
            return float(np.mean(d*d)),grad
        res=minimize(loss,[0.,1.],jac=True,method='L-BFGS-B',bounds=[(-6,6),(0,5)],options={'ftol':1e-12,'gtol':1e-8,'maxiter':100})
        if not res.success:raise RuntimeError('mastery mapping optimization failed: '+str(res.message))
        mapping.append(res.x.tolist());status.append({'brier':float(res.fun),'success':bool(res.success)})
    return np.array(mapping),status


def features(theta,mapping):return expit(mapping[:,0]+theta*mapping[:,1])


def assess(p0,like,feature,answers,policy='ig'):
    n=len(answers);p=np.tile(p0,(n,1));eligible=np.ones((n,len(r.F)),bool);noise=r.entropy(like);selected=[];idx=np.arange(n)
    for _ in range(8):
        if policy=='static':m=p@feature;scores=(m*(1-m))@r.Q.T/r.Q.sum(1)
        else:scores=r.entropy(p@like)-p@noise
        j=np.argmax(np.where(eligible,scores,-np.inf),axis=1);selected.append(j)
        l=like[:,j].T;p*=np.where(answers[idx,j,None],l,1-l);p/=p.sum(1,keepdims=True)
        eligible &= r.F[None,:]!=r.F[j,None]
    return p@feature,np.array(selected).T,p


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hashes():
    return {str(p.relative_to(ROOT.parent)):sha(p) for p in (ROOT/'mirt.py',ROOT/'PROTOCOL.md',ROOT.parent/'replay_audit.py',ROOT.parent/'multiskill'/'compare.py',ROOT.parent/'multiskill'/'results'/'fit_manifest.json')}
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def tune(out):
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    for reg,seeds in DEV.items():
        for seed in seeds:
            z,y=r.world(reg,seed);i,o=c.histories(seed,y);records.append((z,i,o))
    z,i,o=[np.concatenate([v[k] for v in records]) for k in range(3)]
    t,w=quadrature(6);y,n=observed_counts(i,o,len(r.F));a,b,post,em=fit_em(t,w,r.Q,y,n);mapping,stats=fit_mapping(t,post,z)
    manifest={'hashes':hashes(),'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'dev':DEV,'fresh':FRESH,'n_development':len(z),'a':a.tolist(),'b':b.tolist(),'mastery_mapping':mapping.tolist(),'mapping_stats':stats,'em':em,'comparator_fit':json.loads((ROOT.parent/'multiskill'/'results'/'fit_manifest.json').read_text())['fit']}
    save(out/'fit_manifest.json',manifest);print('Frozen MIRT fit',sha(out/'fit_manifest.json'),em['termination'],flush=True)


def evaluate(out):
    p=out/'fit_manifest.json';m=json.loads(p.read_text());assert m['hashes']==hashes() and m['dev']==DEV and m['fresh']==FRESH
    marker=out/'evaluation_started.json'
    if marker.exists():raise FileExistsError('evaluation already started; preserve prior run')
    save(marker,{'fit_sha256':sha(p)})
    t,w=quadrature(6);fit=m['comparator_fit'];models={}
    for name,(model,policy) in c.ARMS.items():
        family,kind=c.MODELS[model];params=fit[model];models[name]=(r.prior(family,params),c.likelihood(kind,params),r.S,policy)
    models['mirt_ig']=(w,likelihood(t,np.array(m['a']),np.array(m['b'])),features(t,np.array(m['mastery_mapping'])),'ig')
    rows=[]
    for reg,seeds in FRESH.items():
        for seed in seeds:
            z,y=r.world(reg,seed)
            for name,(p0,l,feat,policy) in models.items():
                start=time.perf_counter();pred,_,_=assess(p0,l,feat,y,policy);err=(pred>=.5)!=z;pp=pred.ravel();yy=z.ravel();bins=np.minimum((pp*10).astype(int),9)
                rows.append(dict(regime=reg,seed=seed,method=name,hamming=float(err.mean()),exact=float((~err.any(1)).mean()),brier=float(((pred-z)**2).mean()),ece=float(sum(abs(pp[bins==j].sum()-yy[bins==j].sum()) for j in range(10))/len(pp)),seconds=time.perf_counter()-start))
        print('Completed fresh',reg,flush=True)
    save(out/'per_world.json',rows);metrics=('hamming','exact','brier','ece','seconds');means={};contrasts={}
    for reg,seeds in FRESH.items():
        means[reg]={name:{k:float(np.mean([v[k] for v in rows if v['regime']==reg and v['method']==name])) for k in metrics} for name in models}
        lookup={(v['seed'],v['method']):v for v in rows if v['regime']==reg};contrasts[reg]={}
        for name in models:
            if name=='hyperedge_ig':continue
            contrasts[reg][name]={}
            for k in metrics:
                d=np.array([lookup[s,name][k]-lookup[s,'hyperedge_ig'][k] for s in seeds])*(-1 if k=='exact' else 1);boot=np.random.default_rng(990003).choice(d,(10000,len(d)),replace=True).mean(1)
                contrasts[reg][name][k]={'mean':float(d.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'n_worlds':len(d)}
    save(out/'summary.json',{'fit_sha256':sha(p),'means':means,'contrasts':contrasts,'n_worlds':60,'learners':6000,'arms':list(models)})
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['regime','method',*metrics]);writer.writerows([reg,name,*[v[k] for k in metrics]] for reg,a in means.items() for name,v in a.items())
    print('Primary contrast',contrasts['mismatch']['mirt_ig']['hamming'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['tune','fresh']);p.add_argument('--out',type=Path,required=True);a=p.parse_args();(tune if a.stage=='tune' else evaluate)(a.out)
