"""Static binary-profile assessment: exact, importance weighting, resample-move.
No oracle state is accepted by the inference engine. Dependencies are topological.
"""
from dataclasses import dataclass
import numpy as np


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-700,700)))


def entropy(x):
    x=np.clip(x,1e-15,1-1e-15)
    return -x*np.log(x)-(1-x)*np.log1p(-x)


@dataclass(frozen=True)
class Model:
    k: int
    parents: dict
    tags: tuple
    families: tuple
    params: tuple=(.45,-.8,1.5,.22,.25)
    prior_kind: str='hyperedge'
    response_kind: str='dina'

    def __post_init__(self):
        if self.k<1 or len(self.tags)!=len(self.families) or not self.tags:
            raise ValueError('invalid dimensions')
        for j,ps in self.parents.items():
            if not (0<=j<self.k and len(set(ps))==len(ps) and all(0<=p<j for p in ps)):
                raise ValueError('parents must be distinct and topologically earlier')
        if any(not t or len(set(t))!=len(t) or any(not 0<=p<self.k for p in t) for t in self.tags):
            raise ValueError('invalid Q tags')
        r,b,w,s,g=self.params
        if not (0<r<1 and np.isfinite(b) and np.isfinite(w) and w>=0 and 0<s<1 and 0<g<1-s):
            raise ValueError('invalid parameters')
        if self.prior_kind not in ('hyperedge','pairwise') or self.response_kind not in ('dina','compensatory'):
            raise ValueError('invalid model kind')

    def child_probability(self,z,j):
        r,b,w,_,_=self.params
        ps=self.parents.get(j,())
        if not ps:return np.full(len(z),r)
        x=z[:,ps];f=x.prod(1) if self.prior_kind=='hyperedge' else x.mean(1)
        return sigmoid(b+w*f)

    def factor_log(self,z,j):
        p=self.child_probability(z,j)
        return np.log(np.where(z[:,j],p,1-p))

    def prior_sample(self,n,rng):
        z=np.zeros((n,self.k),dtype=np.uint8)
        for j in range(self.k):z[:,j]=rng.random(n)<self.child_probability(z,j)
        return z

    def log_prior(self,z):
        return sum(self.factor_log(z,j) for j in range(self.k))

    def item_probability(self,z,j):
        _,_,_,s,g=self.params
        x=z[:,self.tags[j]]
        if self.response_kind=='dina':return np.where(x.all(1),1-s,g)
        f=x.mean(1);a=np.log(g/(1-g));b=np.log((1-s)/s)
        return np.where(f==0,g,np.where(f==1,1-s,sigmoid(a+(b-a)*f)))

    def likelihood(self,z):
        return np.column_stack([self.item_probability(z,j) for j in range(len(self.tags))])

    def log_target(self,z,history):
        out=self.log_prior(z)
        for j,y in history:
            p=self.item_probability(z,j);out+=np.log(p if y else 1-p)
        return out

    def gibbs_log_odds(self,z,k,history):
        """Compute full-conditional log odds from the Markov blanket, restoring z."""
        affected=(k,)+tuple(j for j,ps in self.parents.items() if k in ps)
        observations=[(j,y) for j,y in history if k in self.tags[j]]
        old=z[:,k].copy()
        def local():
            out=sum(self.factor_log(z,j) for j in affected)
            for j,y in observations:
                p=self.item_probability(z,j);out+=np.log(p if y else 1-p)
            return out
        try:
            z[:,k]=0;l0=local();z[:,k]=1;l1=local()
        finally:z[:,k]=old
        return l1-l0

    def rejuvenate(self,z,history,rng,sweeps):
        for _ in range(sweeps):
            for k in rng.permutation(self.k):
                z[:,k]=rng.random(len(z))<sigmoid(self.gibbs_log_odds(z,k,history))


def systematic(weights,rng):
    cdf=np.cumsum(weights);cdf[-1]=1.
    return np.searchsorted(cdf,(rng.random()+np.arange(len(weights)))/len(weights),side='right')


class Assessment:
    def __init__(self,model,method='rm',particles=512,seed=0,threshold=.5,sweeps=2,budget=8):
        if method not in ('exact','is','rm') or particles<2 or not 0<threshold<=1 or sweeps<1:
            raise ValueError('invalid engine configuration')
        if not 1<=budget<=len(set(model.families)):
            raise ValueError('invalid budget')
        self.model=model;self.method=method;self.rng=np.random.default_rng(seed)
        self.threshold=threshold;self.sweeps=sweeps;self.budget=budget
        if method=='exact':
            if model.k>16:raise ValueError('exact enumeration restricted to K<=16')
            self.z=((np.arange(2**model.k)[:,None]>>np.arange(model.k-1,-1,-1))&1).astype(np.uint8)
            lp=model.log_prior(self.z);self.weights=np.exp(lp-lp.max());self.weights/=self.weights.sum()
        else:
            self.z=model.prior_sample(particles,self.rng);self.weights=np.full(particles,1/particles)
        self.families=np.array(model.families);self.eligible=np.ones(len(model.tags),bool)
        self.history=[];self.pre_ess=[];self.resamples=0;self._refresh()

    def _refresh(self):
        self.like=self.model.likelihood(self.z);self.noise=entropy(self.like)

    def marginals(self):return self.weights@self.z
    def ess(self):return float(1/(self.weights@self.weights))
    def scores(self):return entropy(self.weights@self.like)-self.weights@self.noise
    def recommend(self):
        if len(self.history)>=self.budget:raise RuntimeError('assessment finished')
        ix=np.flatnonzero(self.eligible);s=self.scores();return int(ix[np.argmax(s[ix])])

    def observe(self,j,y):
        if len(self.history)>=self.budget or not 0<=j<len(self.eligible) or not self.eligible[j] or y not in (0,1):
            raise ValueError('invalid observation or exhausted budget/family')
        self.weights*=self.like[:,j] if y else 1-self.like[:,j]
        total=self.weights.sum()
        if not np.isfinite(total) or total<=0:raise FloatingPointError('invalid posterior mass')
        self.weights/=total;self.history.append((j,bool(y)));self.eligible &= self.families!=self.families[j]
        self.pre_ess.append(self.ess())
        if self.method=='rm' and self.pre_ess[-1]<self.threshold*len(self.weights):
            self.z=self.z[systematic(self.weights,self.rng)].copy();self.weights.fill(1/len(self.weights))
            self.model.rejuvenate(self.z,self.history,self.rng,self.sweeps);self.resamples+=1;self._refresh()

    def diagnostics(self):
        return dict(min_pre_ess=min(self.pre_ess,default=self.ess()),final_ess=self.ess(),
                    unique_fraction=len(np.unique(self.z,axis=0))/len(self.z),resamples=self.resamples,
                    array_KiB=sum(x.nbytes for x in (self.z,self.weights,self.like,self.noise))/1024)
