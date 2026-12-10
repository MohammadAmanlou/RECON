"""Deterministic UI-contract fixture, NOT scientific model output. Never served by launcher."""
from server import MODELS, SKILLS, V3, REGIMES
class Fixture:
    def metadata(self):return dict(models=MODELS,skills=SKILLS,regimes=REGIMES,budget=8,bank_size=20,families=11,documents=[],vocabulary={'eigenvalues':['eigenvalues'],'characteristic_polynomial':['characteristic polynomial'],'determinant':['determinant']},fixture=True)
    def snap(self,name,n):
        s={'mastery':[.45+.03*n,.55-.02*n,.31+.06*n,.37+.04*n,.4+.02*n,.3+.03*n]}
        if name.startswith(('graph','full')):s.update(edge_inclusion={'S1->S3':.71,'S2->S3':.82,'S2->S4':1.,'S2->S5':.68,'S3->S5':.77,'S2->S6':.75,'S4->S6':.8},graph_entropy_nats=2.9,effective_components=34.,model_family_probability={'pairwise':.4,'hyperedge':.3,'compensatory':.3},top_graphs=[{'parents':{'S3':['S1','S2']},'probability':.1}])
        if name.endswith(('_rm','_is')):s['particles']={'final_ess':320.,'resamples':2,'unique_fraction':.8}
        return s
    def run(self,d):
        name=d.get('model','graph_newton');mode=d.get('mode','synthetic');n=len(d.get('options',[])) if mode=='manual' else d.get('steps',0);b=d.get('budget',8)
        hist=[dict(self.snap(name,j+1),item=j,family='family '+str(j),id=str(j),correct=bool(j%2),predicted=.63,score=.09,criterion='fixture_score') for j in range(n)]
        q=dict(item=n,family='family '+str(n),predicted=.57,score=.10,criterion='fixture_score',id=str(n),question='UI fixture: which concept is represented by a matrix?',options=['Vectors','Linear transformations','Derivatives','Integration'],tags=['S2','S3']) if n<b else None
        out=dict(model=name,label=MODELS[name],mode=mode,seed=d.get('seed',17),budget=b,regime=d.get('regime'),initial=self.snap(name,0),history=hist,final=self.snap(name,n),next=q)
        if mode=='synthetic':out['simulation']={'truth':[1,0,1,1,0,0],'hamming':.333333}
        return out
    def evidence(self):
        def summary(names):
            means={r:{k:dict(hamming=.2+i*.008,exact=.3,brier=.15,ece=.07,response_brier=.24) for i,k in enumerate(names)} for r in REGIMES};return dict(learners=6000,means=means,contrasts={r:{'fixture_a__minus__fixture_b':dict(hamming=dict(mean=.001,ci95=[-.002,.004]))} for r in REGIMES})
        return dict(v3=summary(list(MODELS)[:11]),newton=summary(list(MODELS)[:9]),cdm=summary(list(MODELS)[8:12]),mirt=summary(list(MODELS)[7:12]),original=summary(list(MODELS)[8:]),scale=[dict(k=100,method='rm',ms=50.,array_KiB=1654.)],factors=[dict(contrast='pairwise_shared',factor='fixture_factor',mean='-.005',ci_low='-.01',ci_high='.001')],extraction=[])
    def dispatch(self,route,d):
        if route=='/api/session':return self.run(d)
        if route=='/api/compare':return dict(regime=d['regime'],seed=d['seed'],budget=8,truth=[1,0,1,1,0,0],rows=[self.run(dict(d,model=k,steps=8)) for k in MODELS],warning='UI fixture only.')
        if route=='/api/scale':return dict(k=d['k'],seed=d['seed'],rows=[dict(method='rm',ms=50.,array_KiB=1654.,min_pre_ess=220.)],warning='UI fixture only.')
        if route=='/api/extract':return {'candidates':[dict(id='fixture-1',kind='explicit_prerequisite',evidence='UI fixture: eigenvalues require characteristic polynomial.',parents=['characteristic_polynomial'],child='eigenvalues',reason='Fixture',document='fixture',source='fixture',start=0,end=55)]}
        if route=='/api/compile':
            if any(not x['reviewer'] or not x['justification'] for x in d['decisions']):raise ValueError('Missing review')
            return dict(policy='Fixture only',unreviewed_count=0 if d['decisions'] else 1,parents={'eigenvalues':['characteristic_polynomial']} if d['decisions'] else {},skills=['characteristic_polynomial','eigenvalues'])
        raise ValueError('unknown route')
