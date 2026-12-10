"""Frozen synthetic refinement; run fit and fresh separately; outputs never overwritten."""
import argparse, csv, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
import scipy
from scipy.special import expit, logit, logsumexp, ndtri
from scipy.optimize import minimize
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent)); import replay_audit as r
S,Q,F=r.S,r.Q,r.F
OLD=json.loads((ROOT/'old_mirt.json').read_text())
FIT=OLD['comparator_fit']; names=list(FIT)
DEV={reg:list(range(s,s+10)) for reg,s in zip(r.REG,(100,200,300))}
FRESH={reg:list(range(s,s+20)) for reg,s in zip(r.REG,(6000,6100,6200))}
MASK=Q.astype(bool); NQ=len(Q); K=6

def save(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hashes():return {str(p.relative_to(ROOT.parent)):sha(p) for p in (ROOT/'refine.py',ROOT/'PROTOCOL.md',ROOT/'old_mirt.json',ROOT.parent/'replay_audit.py')}
def histories(seed,y):
    rng=r.rng(seed,5); ids=[]
    for _ in y:
        eligible=np.ones(NQ,bool); row=[]
        for _ in range(8):
            j=int(rng.choice(np.flatnonzero(eligible)));row.append(j);eligible &= F!=F[j]
        ids.append(row)
    ids=np.array(ids);return ids,np.take_along_axis(y,ids,axis=1)
def development():
    data=[]
    for reg,seeds in DEV.items():
        for seed in seeds:
            z,y=r.world(reg,seed);i,o=histories(seed,y);data.append((z,i,o))
    return [np.concatenate([v[k] for v in data]) for k in range(3)]
def counts(ids,obs):
    y=np.zeros((len(ids),NQ));n=y.copy();ix=np.arange(len(ids))[:,None]
    np.add.at(y,(ix,ids),obs);np.add.at(n,(ix,ids),1-obs);return y,n

def family_like(name):
    params=FIT[name];s,g=params[3:];m=S@Q.T/Q.sum(1)
    return expit(logit(g)+(logit(1-s)-logit(g))*m) if name=='pairwise_compensatory' else np.where(m==1,1-s,g)
LIKES=np.array([family_like(n) for n in names])
def prior_graph(name,parents):
    root,b,w,_,_=FIT[name];p=np.ones(len(S))
    for j in range(K):
        ps=parents.get(j,()); x=S[:,ps];prob=expit(b+w*(x.prod(1) if name=='hyperedge_dina' else x.mean(1))) if ps else root
        p*=np.where(S[:,j],prob,1-prob)
    return p/p.sum()
def graphs(full=False):
    sets=[(r.P[j],(r.P[j][0],),(r.P[j][1],)) for j in (2,4,5)]
    for comb in itertools.product(range(1 if full else 3),repeat=3):
        p={3:r.P[3],**{j:sets[i][k] for i,(j,k) in enumerate(zip((2,4,5),comb))}}
        yield p,float(np.prod([(.5,.25,.25)[k] for k in comb]))
def components(full=False):
    gs=list(graphs(full));ps=np.array([[prior_graph(n,p) for p,_ in gs] for n in names]); pi=np.tile(np.array([w for _,w in gs]),(3,1));pi/=pi.sum()
    return gs,ps,pi

def loglik(y,n,l):return y@np.log(l).T+n@np.log1p(-l).T

def comp_evidence(y,n,priors):
    return np.stack([logsumexp(loglik(y,n,l)[:,None,:]+np.log(p)[None,:,:],axis=2) for l,p in zip(LIKES,priors)],axis=1).reshape(len(y),-1)
def fit_weights(loge,pi,cap=500):
    shape=pi.shape;initial=pi.ravel();w=initial.copy();alpha=20*initial;trace=[]
    for i in range(cap+1):
        lp=loge+np.log(w);den=logsumexp(lp,axis=1);val=float(den.sum()+alpha@np.log(w));trace.append(val)
        if i and val<trace[-2]-1e-8:raise RuntimeError('mixture MAP objective decreased')
        if i and abs(val-trace[-2])<=1e-10*max(1.,abs(trace[-2])):break
        if i<cap:w=(np.exp(lp-den[:,None]).sum(0)+alpha)/(len(loge)+alpha.sum())
    return w.reshape(shape),{'trace':trace,'iterations':i,'converged':i<cap}

class GraphMixture:
    """Store p(family,z|h); p(graph|family,z) is invariant given the likelihood."""
    def __init__(self,weights,full=False):
        self.gs,priors,_=components(full);self.weights=np.asarray(weights);self.joint=self.weights[:,:,None]*priors
        self.p0=self.joint.sum(1);self.cond=self.joint/self.p0[:,None,:];self.likes=LIKES
        self.edges=sorted((pa,ch) for ch,ps in r.P.items() for pa in ps)
        self.inc=np.array([[pa in g.get(ch,()) for pa,ch in self.edges] for g,_ in self.gs],float)
    def score(self,p):
        # p N x family x z. Marginalize family and graph conditional on Z.
        z=p.sum(1);joint_y=np.einsum('nfz,fzq->nzq',p,self.likes,optimize=True)
        pred=joint_y.sum(1);cond=joint_y/np.maximum(z[:,:,None],1e-300)
        return r.entropy(pred)-(z[:,:,None]*r.entropy(cond)).sum(1),pred
    def posterior_components(self,p):return np.einsum('nfz,fgz->nfg',p,self.cond,optimize=True)
    def assess(self,answers,budget=8):
        p=np.tile(self.p0,(len(answers),1,1));eligible=np.ones((len(answers),NQ),bool);idx=np.arange(len(answers));picked=[];rb=[]
        for _ in range(budget):
            sc,pred=self.score(p);j=np.argmax(np.where(eligible,sc,-np.inf),axis=1);v=answers[idx,j];rb.extend((pred[idx,j]-v)**2);picked.append(j)
            l=self.likes[:,:,j].transpose(2,0,1);p*=np.where(v[:,None,None],l,1-l);p/=p.sum((1,2),keepdims=True);eligible &= F[None,:]!=F[j,None]
        co=self.posterior_components(p);pg=co.sum(1);edge=pg@self.inc
        diag=dict(graph_entropy=float(np.mean(-np.sum(pg*np.log(np.maximum(pg,1e-300)),axis=1))),effective_components=float(np.mean(1/np.sum(co**2,axis=(1,2)))),mean_edge_inclusion=edge.mean(0).tolist())
        return p.sum(1)@S,np.array(picked).T,float(np.mean(rb)),diag

# MIRT: analytic gradient of the penalized marginal likelihood.
def gh3():
    z,w=np.polynomial.hermite.hermgauss(3);i=np.array(list(itertools.product(range(3),repeat=K)));return np.sqrt(2)*z[i],(w[i]/np.sqrt(np.pi)).prod(1)
def sobol(m,rho,seed=7321):
    t=ndtri(np.clip(qmc.Sobol(K,scramble=True,seed=seed).random_base2(m),1e-12,1-1e-12));cov=(1-rho)*np.eye(K)+rho*np.ones((K,K));return t@np.linalg.cholesky(cov).T,np.full(len(t),1/len(t))
def unpack(v):
    a=np.zeros_like(Q);a[MASK]=v[NQ:];return a,v[:NQ]
def pack(a,b):return np.r_[b,a[MASK]]
def mirt_post(t,w,a,b,y,n):
    eta=t@a.T+b;ll=-np.logaddexp(0,-eta);ln=-np.logaddexp(0,eta);lp=y@ll.T+n@ln.T+np.log(w);den=logsumexp(lp,axis=1)
    return np.exp(lp-den[:,None]),float(den.sum())
def mirt_objective(v,t,w,y,n):
    a,b=unpack(v);post,ll=mirt_post(t,w,a,b,y,n);succ=post.T@y;total=succ+post.T@n;d=total*expit(t@a.T+b)-succ
    return -ll+.5*(v@v),pack(d.T@t,d.sum(0))+v
def projgrad(v,g,bounds):
    return float(np.max(np.abs([0 if (x<=l+1e-8 and d>0) or (x>=u-1e-8 and d<0) else d for x,d,(l,u) in zip(v,g,bounds)])))
def fit_mirt(t,w,y,n):
    x=pack(np.array(OLD['a']),np.array(OLD['b']));bounds=[(-4,4)]*NQ+[(.05,4)]*int(MASK.sum());trace=[float(mirt_objective(x,t,w,y,n)[0])]
    def cb(v):trace.append(float(mirt_objective(v,t,w,y,n)[0]));print('MIRT iter',len(trace)-1,trace[-1],flush=True) if len(trace)%10==1 else None
    res=minimize(mirt_objective,x,args=(t,w,y,n),jac=True,method='L-BFGS-B',bounds=bounds,callback=cb,options={'maxiter':250,'ftol':1e-11,'gtol':1e-5,'maxls':40,'maxcor':20});a,b=unpack(res.x);post,ll=mirt_post(t,w,a,b,y,n)
    d={'success':bool(res.success),'message':str(res.message),'iterations':int(res.nit),'initial_objective':trace[0],'final_objective':float(res.fun),'projected_gradient_inf':projgrad(res.x,res.jac,bounds),'log_likelihood':ll,'trace':trace,'item_boundary_count':int(sum(abs(x-l)<1e-6 or abs(x-u)<1e-6 for x,(l,u) in zip(res.x,bounds)))}
    return a,b,post,d

def mapping_features(t,m):return expit(t@np.asarray(m)[:,1:].T+np.asarray(m)[:,0])
def fit_mapping(t,p,z,cross):
    m=np.zeros((K,K+1));stats=[]
    for j in range(K):
        idx=np.arange(K) if cross else np.array([j]);X=np.column_stack([np.ones(len(t)),t[:,idx]])
        def fun(v):
            f=expit(X@v);err=p@f-z[:,j];val=np.mean(err**2)+.0005*(v[1:]@v[1:]);grad=2/len(z)*(p.T@err*f*(1-f))@X;grad[1:]+=.001*v[1:];return float(val),grad
        x=np.r_[OLD['mastery_mapping'][j][0],np.where(idx==j,OLD['mastery_mapping'][j][1],0.)];bounds=[(-8,8)]+[(0,20)]*len(idx)
        res=minimize(fun,x,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':250,'ftol':1e-12,'gtol':1e-8,'maxls':40});m[j,0]=res.x[0];m[j,1+idx]=res.x[1:]
        stats.append({'success':bool(res.success),'message':str(res.message),'objective':float(res.fun),'projected_gradient_inf':projgrad(res.x,res.jac,bounds),'upper_slope_bounds':int(np.sum(res.x[1:]>=20-1e-6))})
    return m,stats

def risk_scores(p,l,features,lf=None):
    # p(y=1,z_j=1) = E_theta[p(y=1|theta)p(z_j=1|theta)]
    pred=p@l;m=p@features
    if lf is None:lf=(l[:,:,None]*features[:,None,:]).reshape(len(l),-1)
    j1=(p@lf).reshape(len(p),l.shape[1],features.shape[1]);j0=m[:,None,:]-j1
    remain=(np.minimum(j1,pred[:,:,None]-j1)+np.minimum(j0,1-pred[:,:,None]-j0)).mean(2)
    return np.minimum(m,1-m).mean(1)[:,None]-remain

def assess(p0,l,feat,answers,policy='ig',budget=8):
    p=np.tile(p0,(len(answers),1));eligible=np.ones((len(answers),NQ),bool);idx=np.arange(len(answers));picked=[];rb=[];noise=r.entropy(l);lf=(l[:,:,None]*feat[:,None,:]).reshape(len(l),-1) if policy=='risk' else None
    for _ in range(budget):
        pred=p@l
        if policy=='static':m=p@feat;sc=(m*(1-m))@Q.T/Q.sum(1)
        elif policy=='risk':sc=risk_scores(p,l,feat,lf)
        else:sc=r.entropy(pred)-p@noise
        j=np.argmax(np.where(eligible,sc,-np.inf),1);v=answers[idx,j];rb.extend((pred[idx,j]-v)**2);picked.append(j);like=l[:,j].T;p*=np.where(v[:,None],like,1-like);p/=p.sum(1,keepdims=True);eligible &= F[None,:]!=F[j,None]
    return p@feat,np.array(picked).T,float(np.mean(rb)),{}

def fit(out):
    out.mkdir(parents=True,exist_ok=False);z,ids,obs=development();y,n=counts(ids,obs)
    mix={}
    for full in (False,True):
        _,priors,pi=components(full);w,d=fit_weights(comp_evidence(y,n,priors),pi);mix['full' if full else 'graph']={'weights':w.tolist(),'initial':pi.tolist(),'diagnostics':d};print('Mixture',full,d['iterations'],d['converged'],flush=True)
    models={}
    for name,rho,cross in [('independent',0.,False),('correlated',.35,True)]:
        t,w=sobol(11,rho);a,b,p,d=fit_mirt(t,w,y,n);m,md=fit_mapping(t,p,z,cross);ref=p@mapping_features(t,m);sens=[]
        for power,seed in [(10,7321),(11,7321),(12,7322)]:
            tt,ww=sobol(power,rho,seed);pp,ll=mirt_post(tt,ww,a,b,y,n);pred=pp@mapping_features(tt,m);sens.append({'nodes':len(tt),'seed':seed,'mean_log_likelihood':ll/len(z),'prediction_mae_vs_2048':float(abs(pred-ref).mean()),'dev_brier':float(((pred-z)**2).mean())})
        models[name]={'a':a.tolist(),'b':b.tolist(),'mapping':m.tolist(),'rho':rho,'optimization':d,'mapping_diagnostics':md,'sensitivity':sens};print(name,d['success'],d['iterations'],d['projected_gradient_inf'],sens,flush=True)
    save(out/'fit_manifest.json',{'hashes':hashes(),'dev':DEV,'fresh':FRESH,'n_development':len(z),'mix':mix,'mirt':models,'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__});print('FIT',sha(out/'fit_manifest.json'),flush=True)

def metrics(pred,z):
    e=(pred>=.5)!=z;p=pred.ravel();y=z.ravel();bins=np.minimum((p*10).astype(int),9)
    return dict(hamming=float(e.mean()),exact=float((~e.any(1)).mean()),brier=float(((pred-z)**2).mean()),ece=float(sum(abs(p[bins==i].sum()-y[bins==i].sum()) for i in range(10))/len(p)))
def evaluate(out):
    f=out/'fit_manifest.json';m=json.loads(f.read_text());assert m['hashes']==hashes() and m['dev']==DEV and m['fresh']==FRESH
    save(out/'evaluation_started.json',{'fit_sha256':sha(f)})
    arms={}
    for name in names:
        p=prior_graph(name,r.P);l=family_like(name);arms[name+'_ig']=lambda y,p=p,l=l:assess(p,l,S,y)
    p=prior_graph('pairwise_dina',r.P);l=family_like('pairwise_dina');arms['static_bkt']=lambda y,p=p,l=l:assess(p,l,S,y,'static')
    for name,full,initial in [('graph_fixed',False,True),('graph_learned',False,False),('full_learned',True,False)]:
        mix=m['mix']['full' if full else 'graph'];g=GraphMixture(mix['initial' if initial else 'weights'],full);arms[name]=g.assess
    t,w=gh3();l=expit(t@np.asarray(OLD['a']).T+OLD['b']);old=np.asarray(OLD['mastery_mapping']);feat=expit(t*old[:,1]+old[:,0]);arms['mirt_v2_ig']=lambda y,w=w,l=l,feat=feat:assess(w,l,feat,y)
    for name,model in m['mirt'].items():
        t,w=sobol(11,model['rho']);l=expit(t@np.asarray(model['a']).T+model['b']);feat=mapping_features(t,model['mapping']);arms['mirt_'+name+'_risk']=lambda y,w=w,l=l,feat=feat:assess(w,l,feat,y,'risk')
        if name=='correlated':arms['mirt_correlated_ig']=lambda y,w=w,l=l,feat=feat:assess(w,l,feat,y)
    rows=[]
    for reg,seeds in FRESH.items():
        for seed in seeds:
            z,y=r.world(reg,seed)
            for name,fn in arms.items():
                start=time.perf_counter();pred,selected,rb,diag=fn(y);assert all(len(set(F[j]))==8 for j in selected)
                rows.append(dict(regime=reg,seed=seed,method=name,**metrics(pred,z),response_brier=rb,seconds=time.perf_counter()-start,**diag))
        print('Finished',reg,flush=True)
    save(out/'per_world.json',rows);keys=('hamming','exact','brier','ece','response_brier','seconds');means={};contrasts={}
    comparisons=[('full_learned','graph_learned'),('graph_fixed','graph_learned'),('hyperedge_dina_ig','graph_learned'),('mirt_v2_ig','mirt_correlated_risk'),('mirt_v2_ig','mirt_independent_risk'),('mirt_correlated_ig','mirt_correlated_risk'),('hyperedge_dina_ig','mirt_correlated_risk')]
    for reg,seeds in FRESH.items():
        a={(v['seed'],v['method']):v for v in rows if v['regime']==reg};means[reg]={name:{k:float(np.mean([a[s,name][k] for s in seeds])) for k in keys} for name in arms};contrasts[reg]={}
        for name in ('graph_fixed','graph_learned','full_learned'):
            for k in ('graph_entropy','effective_components','mean_edge_inclusion'):means[reg][name][k]=np.mean([a[s,name][k] for s in seeds],axis=0).tolist()
        for base,new in comparisons:
            c={}
            for k in keys:
                d=np.array([a[s,base][k]-a[s,new][k] for s in seeds])*(-1 if k=='exact' else 1);boot=np.random.default_rng(990007).choice(d,(10000,len(d)),replace=True).mean(1);c[k]={'mean':float(d.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist()}
            contrasts[reg][base+'__minus__'+new]=c
    save(out/'summary.json',{'fit_sha256':sha(f),'means':means,'contrasts':contrasts,'n_worlds':60,'learners':6000,'arms':list(arms),'edges':[(a+1,b+1) for a,b in GraphMixture(m['mix']['graph']['weights']).edges]})
    with (out/'summary.csv').open('x',newline='') as f:
        wr=csv.writer(f);wr.writerow(['regime','method',*keys]);wr.writerows([reg,name,*[v[k] for k in keys]] for reg,a in means.items() for name,v in a.items())
    print('Primary contrasts',contrasts['mismatch']['full_learned__minus__graph_learned']['hamming'],contrasts['mismatch']['mirt_v2_ig__minus__mirt_correlated_risk']['hamming'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','fresh']);p.add_argument('--out',type=Path,required=True);a=p.parse_args();(fit if a.stage=='fit' else evaluate)(a.out)
