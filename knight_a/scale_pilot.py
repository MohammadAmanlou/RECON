"""Run from RECON root: OPENBLAS_NUM_THREADS=1 python -m knight_a.scale_pilot"""
from time import perf_counter
import json
import numpy as np
from . import assessment as a

def trial(k, seed, exact, history=None):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    world = np.random.default_rng(seed+50000)
    parents = dict(a.PARENTS)
    parents.update({j:(j-2,j-1) for j in range(6,k)})
    tags = [np.flatnonzero(row) for row in a.Q] if k==6 else [
        sorted({(i*k//20)%k,(i*7+1)%k}) for i in range(20)]
    families = a.FAMILIES if k==6 else np.arange(20)
    n = 2**k if exact else 512
    z = np.zeros((n,k),dtype=np.uint8)
    if exact:
        z[:] = (np.arange(n)[:,None] >> np.arange(k-1,-1,-1)) & 1
    weights = np.ones(n)
    truth = np.zeros(k,dtype=np.uint8)
    def probability(x,j):
        return a.sigmoid(-1.5+2.5*x[...,parents[j]].prod(axis=-1)) if j in parents else .45
    for j in range(k):
        p = probability(z,j)
        if exact:
            weights *= np.where(z[:,j],p,1-p)
        else:
            z[:,j] = rng.random(n)<p
        truth[j] = world.random()<probability(truth,j)
    weights /= weights.sum()
    like = np.column_stack([np.where(z[:,t].all(axis=1),.88,.25) for t in tags])
    if k==6 and exact:
        assert np.allclose(weights,a.prior('hyperedge',a.DEFAULT))
        assert np.allclose(like,a.likelihood(a.DEFAULT))
    noise = a.entropy(like)
    eligible = np.ones(20,bool)
    events, marg, regret, rank, ess = [],[],[],[],[]
    for step in range(8):
        scores = a.entropy(weights@like)-weights@noise
        best = np.where(eligible,scores,-np.inf).argmax()
        if history is None:
            j = best
            y = world.random() < (.88 if truth[tags[j]].all() else .25)
        else:
            j,y = history[step]
        regret.append(scores[best]-scores[j])
        rank.append(1+sum(scores[eligible]>scores[j]+1e-12))
        weights = a.posterior_update(weights,like[:,j],y)
        ess.append(1/(weights@weights))
        marg.append(weights@z)
        events.append((j,y))
        eligible &= families!=families[j]
    return (events,np.array(marg),np.mean(regret),np.mean(rank),min(ess),
            1000*(perf_counter()-start),sum(x.nbytes for x in (z,weights,like,noise))/1024)

if __name__=='__main__':
    for k in (6,10,20,50):
        rows=[]
        for seed in range(101,111):
            p=trial(k,seed,False)
            row=dict(seed=seed,particle_ms=p[5],particle_KiB=p[6],min_ESS=p[4])
            if k<=10:
                e=trial(k,seed,True,p[0])
                row.update(mae=np.abs(p[1]-e[1]).mean(),regret_nats=e[2],rank=e[3],exact_ms=e[5],exact_KiB=e[6])
            rows.append(row)
        print(k,json.dumps({key:[round(float(v),5) for v in (np.mean(vals),min(vals),max(vals))]
              for key in rows[0] if key!='seed' for vals in [[row[key] for row in rows]]}))
