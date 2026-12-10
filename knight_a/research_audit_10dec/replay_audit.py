"""Independent numerical replay of frozen KNIGHT-A; not the original source.
Q tags and family order transcribed from the frozen GitHub data; generator and
inference reproduced from assessment.py and evaluation.py at 6247d9b.
No fitting on held-out data. New factorial contrasts are exploratory.
"""
import numpy as np, itertools, json, time, csv
from pathlib import Path
ROOT=Path(__file__).parent
S=np.array(list(itertools.product((0,1),repeat=6)),float)
P={2:(0,1),3:(1,),4:(1,2),5:(1,3)}
tags=[(4,),(2,),(0,),(3,5),(1,),(2,),(1,2),(3,5),(0,),(4,),(3,5),(1,),(2,),(5,),(4,),(3,),(1,5),(4,),(1,),(3,)]
F=np.array(['eigenvalue','linear_map_axioms','vector_space','cramer','matrix_definition','linear_map_axioms','matrix_representation','cramer','vector_space','eigenvector','cramer','matrix_applications','linear_map_axioms','matrix_methods','eigenvector','det_invertibility','matrix_systems','eigenvalue','matrix_representation','det_invertibility'])
Q=np.array([[i in tag for i in range(6)] for tag in tags],float)
FIT={'pairwise':(.6,-1.5,2.5,.12,.25),'hyperedge':(.45,-.8,1.5,.22,.25)}
REG={'matched':1000,'noisy':1100,'mismatch':1200}
def sigmoid(x):return 1/(1+np.exp(-x))
def entropy(x):
 x=np.clip(x,1e-15,1-1e-15);return -x*np.log(x)-(1-x)*np.log1p(-x)
def rng(seed,ns):return np.random.default_rng(np.random.SeedSequence([seed,ns]))
def prior(f,params):
 r,b,w,_,_=params;p=np.ones(64)
 for j in range(6):
  ps=P.get(j,()); x=S[:,ps]; p1=sigmoid(b+w*(x.prod(1) if f=='hyperedge' else x.mean(1))) if ps else r
  p*=np.where(S[:,j]==1,p1,1-p1)
 return p/p.sum()
def like(params):
 return np.where(S@Q.T==Q.sum(1),1-params[3],params[4])
def world(reg,seed,n=100):
 r,b,c,d=(rng(seed,ns) for ns in range(1,5)); parents=dict(P)
 if reg=='mismatch':
  child,removed=((5,3),(2,1))[int(r.integers(2))];parents[child]=tuple(s for s in parents[child] if s!=removed)
 u=b.normal(0,{'matched':0.,'noisy':.4,'mismatch':.6}[reg],n);z=np.zeros((n,6),int)
 for j in range(6):
  ps=parents.get(j,())
  if ps:
   x=z[:,ps]; f=x.mean(1) if reg=='mismatch' else x.prod(1); p=sigmoid(r.uniform(-1.8,-.6)+r.uniform(1.5,3.2)*f+u)
  else:p=r.uniform(.35,.75)
  z[:,j]=b.random(n)<p
 if reg=='mismatch':p=sigmoid(np.log(.25/.75)+2.5*(z@Q.T/Q.sum(1))+.8*u[:,None]-c.uniform(-.6,.6,len(F)))
 else:
  sr,gr=((.06,.18),(.18,.30)) if reg=='matched' else ((.15,.30),(.20,.35));p=np.where(z@Q.T==Q.sum(1),1-c.uniform(*sr,len(F)),c.uniform(*gr,len(F)))
 return z,d.random(p.shape)<p

def infer(z,y,f,params,policy,seed):
 # Deliberately scalar learner loop, preserving original floating-point tie handling.
 l=like(params); h=entropy(l); p0=prior(f,params); ms=[]; rb=[]; start=time.perf_counter(); rr=rng(seed,5)
 for i in range(len(z)):
  p=p0.copy(); elig=np.ones(len(F),bool); traj=[p@S]
  for _ in range(8):
   cand=np.flatnonzero(elig)
   if policy=='random':j=int(rr.choice(cand))
   else:
    if policy=='static':m=p@S;score=Q@(m*(1-m))/Q.sum(1)
    else:score=entropy(p@l)-p@h
    j=int(cand[np.argmax(score[cand])])
   pred=float(p@l[:,j]);v=y[i,j];rb.append((pred-v)**2);p=p*(l[:,j] if v else 1-l[:,j]);p/=p.sum();elig &= F!=F[j];traj.append(p@S)
  ms.append(traj)
 sec=time.perf_counter()-start; m=np.array(ms);err=(m>=.5)!=z[:,None,:];exact=~err.any(2);first=np.where(exact.any(1),exact.argmax(1),9); pp=m[:,-1].ravel(); yy=z.ravel(); bins=np.minimum((pp*10).astype(int),9)
 return dict(hamming=err.mean((0,2)).tolist(),exact=exact.mean(0).tolist(),first_exact_censored=float(first.mean()),ever_exact=float((first<=8).mean()),final_brier=float(((m[:,-1]-z)**2).mean()),ece=float(sum(abs(pp[bins==j].sum()-yy[bins==j].sum()) for j in range(10))/len(pp)),response_brier=float(np.mean(rb)),seconds=sec)

def metrics(r):return {'hamming':r['hamming'][-1],'exact':r['exact'][-1],'brier':r['final_brier'],'ece':r['ece'],'first_exact':r['first_exact_censored'],'ever_exact':r['ever_exact'],'runtime':r['seconds'],'mean_error_over_questions_1_to_8':np.mean(r['hamming'][1:])}
def paired(rows,base,other):
 out={}
 for reg in REG:
  a={r['seed']:metrics(r) for r in rows if r['regime']==reg and r['method']==base};b={r['seed']:metrics(r) for r in rows if r['regime']==reg and r['method']==other};assert a.keys()==b.keys() and len(a)==20
  res={}
  for k in next(iter(a.values())):
   # positive favors other, higher is better only exact/ever_exact
   d=np.array([(b[s][k]-a[s][k]) if k in ('exact','ever_exact') else (a[s][k]-b[s][k]) for s in sorted(a)])
   boot=np.random.default_rng(990001).choice(d,(10000,len(d)),replace=True).mean(1); sd=d.std(ddof=1)
   res[k]={'mean':float(d.mean()),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'paired_dz':float(d.mean()/sd) if sd else None,'n_worlds':len(d)}
  out[reg]=res
 return out

def main():
 arms={'pairwise_static_bkt':('pairwise',FIT['pairwise'],'static'),'pairwise_ig':('pairwise',FIT['pairwise'],'ig'),'hyperedge_ig':('hyperedge',FIT['hyperedge'],'ig'),'hyperedge_common_pairwise_fit_ig':('hyperedge',FIT['pairwise'],'ig'),'pairwise_common_hyperedge_fit_ig':('pairwise',FIT['hyperedge'],'ig')}
 rows=[]
 for reg,first in REG.items():
  for seed in range(first,first+20):
   z,y=world(reg,seed)
   for name,(f,params,policy) in arms.items():rows.append(dict(regime=reg,seed=seed,method=name,**infer(z,y,f,params,policy,seed)))
  print('Finished',reg,flush=True)
 (ROOT/'per_world_replay.json').write_text(json.dumps(rows,indent=2))
 # Compare recovered endpoints with rounded frozen summary before interpreting intervals.
 expected={'matched':[.159583,.159083,.153583],'noisy':[.217333,.219333,.220000],'mismatch':[.216083,.222500,.214583]}
 check={}
 for reg in REG:
  check[reg]={}
  for name,ref in zip(list(arms)[:3],expected[reg]):
   val=np.mean([r['hamming'][-1] for r in rows if r['regime']==reg and r['method']==name]);check[reg][name]={'replay':float(val),'reference':ref,'match':bool(abs(val-ref)<5.1e-7)}
 out={'numpy':np.__version__,'endpoint_checks':check,'direct_bkt':paired(rows,'pairwise_static_bkt','hyperedge_ig'),'primary_replay':paired(rows,'pairwise_ig','hyperedge_ig'),'exploratory_common_pairwise_fit':paired(rows,'pairwise_ig','hyperedge_common_pairwise_fit_ig'),'exploratory_common_hyperedge_fit':paired(rows,'pairwise_common_hyperedge_fit_ig','hyperedge_ig')}
 (ROOT/'replay_summary.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
