"""Fresh-world multi-skill comparator, on frozen independent replay generator."""
import argparse, csv, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import replay_audit as r
DEV={k:list(range(s,s+10)) for k,s in zip(r.REG,(100,200,300))}
FRESH={k:list(range(s,s+20)) for k,s in zip(r.REG,(2000,2100,2200))}
GRID=list(itertools.product((.45,.6),(-1.5,-.8),(1.5,2.5),(.12,.22),(.25,.32)))
MODELS={'pairwise_dina':('pairwise','dina'),'hyperedge_dina':('hyperedge','dina'),'pairwise_compensatory':('pairwise','compensatory')}
ARMS={'pairwise_ig':('pairwise_dina','ig'),'hyperedge_ig':('hyperedge_dina','ig'),'pairwise_compensatory_ig':('pairwise_compensatory','ig'),'pairwise_static_bkt':('pairwise_dina','static')}
def hashes():
 return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(r.__file__),ROOT/'PROTOCOL.md')}
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def likelihood(kind,params):
 if kind=='dina':return r.like(params)
 if kind!='compensatory':raise ValueError(kind)
 s,g=params[3:];a=np.log(g/(1-g));b=np.log((1-s)/s)
 frac=r.S@r.Q.T/r.Q.sum(1)
 # Preserve exact DINA endpoints to avoid artificial rounding-dependent ties.
 return np.where(frac==0,g,np.where(frac==1,1-s,r.sigmoid(a+(b-a)*frac)))
def histories(seed,answers):
 rr=r.rng(seed,5); ids=[]
 for _ in answers:
  elig=np.ones(len(r.F),bool);row=[]
  for _ in range(8):
   j=int(rr.choice(np.flatnonzero(elig)));row.append(j);elig &= r.F!=r.F[j]
  ids.append(row)
 ids=np.array(ids);return ids,np.take_along_axis(answers,ids,axis=1)
def tune(out):
 out.mkdir(parents=True,exist_ok=True);p=out/'fit_manifest.json'
 if p.exists() or (out/'evaluation_started.json').exists():raise FileExistsError('Use fresh output directory')
 records=[]
 for reg,seeds in DEV.items():
  for seed in seeds:
   z,y=r.world(reg,seed);i,o=histories(seed,y);records.append((z,i,o))
 z,i,o=[np.concatenate([v[k] for v in records]) for k in range(3)]
 fits={};grid_scores={}
 for name,(family,kind) in MODELS.items():
  rows=[]
  for params in GRID:
   l=likelihood(kind,params).T[i];p0=r.prior(family,params)
   logp=np.log(p0)[None,:]+np.log(np.where(o[:,:,None],l,1-l)).sum(1)
   post=np.exp(logp-logp.max(1,keepdims=True));post/=post.sum(1,keepdims=True)
   loss=float(np.mean((post@r.S-z)**2));rows.append({'params':list(params),'brier':loss})
  rows.sort(key=lambda x:(x['brier'],x['params']));fits[name]=rows[0]['params'];grid_scores[name]=rows
 assert tuple(fits['pairwise_dina'])==r.FIT['pairwise'] and tuple(fits['hyperedge_dina'])==r.FIT['hyperedge'], 'Original fit mismatch'
 manifest=dict(hashes=hashes(),numpy=np.__version__,dev=DEV,fresh=FRESH,fit=fits,grid_scores=grid_scores,n_development=len(z),protocol_commit='c070a24dda010e3e4c71d6db2b8280391508247c')
 save(p,manifest);print('FROZEN FIT',hashlib.sha256(p.read_bytes()).hexdigest(),fits,flush=True)
def assess(p0,l,policy,respond):
 p=p0.copy();h=r.entropy(l);elig=np.ones(len(r.F),bool);traj=[p@r.S];events=[]
 for _ in range(8):
  cand=np.flatnonzero(elig)
  if policy=='static':m=p@r.S;scores=r.Q@(m*(1-m))/r.Q.sum(1)
  else:scores=r.entropy(p@l)-p@h
  j=int(cand[np.argmax(scores[cand])]);pred=float(p@l[:,j]);v=bool(respond(j));events.append((j,pred,v));p*=l[:,j] if v else 1-l[:,j];p/=p.sum();elig &= r.F!=r.F[j];traj.append(p@r.S)
 return np.array(traj),events

def score(z,y,model,policy,fit):
 family,kind=MODELS[model];params=fit[model];l=likelihood(kind,params);p0=r.prior(family,params);ms=[];rb=[];start=time.perf_counter()
 for answers in y:
  m,events=assess(p0,l,policy,lambda j:answers[j]);ms.append(m);rb.extend((p-v)**2 for _,p,v in events)
 m=np.array(ms);err=(m>=.5)!=z[:,None,:];exact=~err.any(2);first=np.where(exact.any(1),exact.argmax(1),9);pp=m[:,-1].ravel();yy=z.ravel();bins=np.minimum((pp*10).astype(int),9)
 return dict(hamming=err.mean((0,2)).tolist(),exact=exact.mean(0).tolist(),first_exact_censored=float(first.mean()),ever_exact=float((first<=8).mean()),final_brier=float(((m[:,-1]-z)**2).mean()),ece=float(sum(abs(pp[bins==j].sum()-yy[bins==j].sum()) for j in range(10))/len(pp)),response_brier=float(np.mean(rb)),seconds=time.perf_counter()-start)
def evaluate(out):
 p=out/'fit_manifest.json';m=json.loads(p.read_text());assert m['hashes']==hashes() and m['dev']==DEV and m['fresh']==FRESH
 marker=out/'evaluation_started.json'
 if marker.exists():raise FileExistsError('Evaluation already started; preserve prior run')
 save(marker,{'fit_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
 rows=[]
 for reg,seeds in FRESH.items():
  for seed in seeds:
   z,y=r.world(reg,seed)
   for name,(model,policy) in ARMS.items():rows.append(dict(regime=reg,seed=seed,method=name,**score(z,y,model,policy,m['fit'])))
  print('Completed fresh',reg,flush=True)
 save(out/'per_world.json',rows)
 means={reg:{arm:{k:float(np.mean([r.metrics(v)[k] for v in rows if v['regime']==reg and v['method']==arm])) for k in r.metrics(rows[0])} for arm in ARMS} for reg in FRESH}
 # Each contrast uses identical worlds and potential responses.
 contrasts={arm:r.paired(rows,arm,'hyperedge_ig') for arm in ARMS if arm!='hyperedge_ig'}
 save(out/'summary.json',dict(fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),means=means,contrasts=contrasts,worlds=60,learners=6000,arms=list(ARMS)))
 with (out/'summary.csv').open('w',newline='') as f:
  w=csv.writer(f);ks=list(r.metrics(rows[0]));w.writerow(['regime','method',*ks]);w.writerows([reg,arm,*[v[k] for k in ks]] for reg,a in means.items() for arm,v in a.items())
 print('Primary contrast',contrasts['pairwise_compensatory_ig']['mismatch']['hamming'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['tune','fresh']);p.add_argument('--out',type=Path,required=True);a=p.parse_args();(tune if a.stage=='tune' else evaluate)(a.out)
