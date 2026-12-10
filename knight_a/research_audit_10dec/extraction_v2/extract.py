"""Conservative, review-gated text-to-candidate-DAG pipeline (no LLM)."""
import argparse
import hashlib
import json
import re
from graphlib import TopologicalSorter, CycleError
from pathlib import Path


# Rules identify textual relations, not verified learning prerequisites.
NEG=re.compile(r'\b(?:not|no|never|without|neither|cannot|doesn\x27t|don\x27t|isn\x27t|needn\x27t)\b',re.I)
MODAL=re.compile(r'\b(?:may|might|could|sometimes|possibly|either|or|unless)\b',re.I)
JOINT=re.compile(r'\b(?:both|all of)\b',re.I)
RULES=[
    ('mathematical_condition',re.compile(r'\b(?:if and only if|is equivalent to)\b',re.I),'none'),
    ('association',re.compile(r'\b(?:relationship between|related to|associated with)\b',re.I),'none'),
    ('explicit_prerequisite',re.compile(r'\b(?:requires?|depends on|presupposes?)\b',re.I),'right'),
    ('explicit_prerequisite',re.compile(r'\b(?:are|is)\s+(?:a\s+)?(?:prerequisites?|required)\s+for\b',re.I),'left'),
    ('explicit_prerequisite',re.compile(r'\bbefore\b',re.I),'left'),
    ('functional_dependency',re.compile(r'\b(?:using|via|means computing|by computing)\b',re.I),'right'),
    ('functional_dependency',re.compile(r'\b(?:enables?|will either verify|is used to)\b',re.I),'left'),
]
DIRECTED={'explicit_prerequisite','functional_dependency'}


def matcher(vocabulary):
    aliases={}
    for concept,terms in vocabulary.items():
        if not isinstance(concept,str) or not concept or not terms:raise ValueError('invalid vocabulary')
        for term in terms:
            if not isinstance(term,str) or not term.strip():raise ValueError('invalid alias')
            key=term.casefold()
            if key in aliases and aliases[key]!=concept:raise ValueError('ambiguous alias: '+term)
            aliases[key]=concept
    if not aliases:raise ValueError('empty vocabulary')
    regex=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(x) for x in sorted(aliases,key=lambda x:(-len(x),x)))+r')(?!\w)',re.I)
    return regex,aliases


def extract(documents,vocabulary):
    regex,aliases=matcher(vocabulary);out=[];seen=set()
    for doc in documents:
        ident=doc['id'];source=doc['source'];text=doc['text']
        if not all(isinstance(v,str) and v for v in (ident,source,text)) or ident in seen:raise ValueError('duplicate/invalid document')
        seen.add(ident)
        # Split plain prose at sentence punctuation or newlines; preserve exact offsets.
        for s in re.finditer(r'[^.!?\n]+(?:[.!?]+|$|(?=\n))',text):
            raw=s.group();sentence=raw.strip();start=s.start()+len(raw)-len(raw.lstrip());end=start+len(sentence)
            mentions=[dict(concept=aliases[m.group().casefold()],start=start+m.start(),end=start+m.end(),text=m.group()) for m in regex.finditer(sentence)]
            concepts=list(dict.fromkeys(m['concept'] for m in mentions))
            if len(concepts)<2:continue
            hit=next(((kind,m,direction) for kind,rule,direction in RULES if (m:=rule.search(sentence))),None)
            kind='cooccurrence';reason='no supported relational cue';parents=[];child=None;cue=None
            if hit:
                kind,m,direction=hit;cue=m.group();reason='explicit textual cue; review required'
                # Negation and modality are deliberately conservative even when scope may differ.
                if NEG.search(sentence) or MODAL.search(sentence):
                    kind='uncertain';reason='negation, modality, or disjunction in evidence'
                elif direction!='none':
                    left=list(dict.fromkeys(x['concept'] for x in mentions if x['end']<=start+m.start()))
                    right=list(dict.fromkeys(x['concept'] for x in mentions if x['start']>=start+m.end()))
                    ps,cs=(left,right) if direction=='left' else (right,left)
                    parent_text=sentence[:m.start()] if direction=='left' else sentence[m.end():]
                    if len(cs)!=1 or not ps or cs[0] in ps or (len(ps)>1 and not JOINT.search(parent_text)):
                        kind='uncertain';reason='unresolved direction, entity scope, or non-explicit conjunction'
                    else:parents=ps;child=cs[0]
            key=hashlib.sha256(json.dumps([ident,source,start,end,sentence,kind,parents,child],ensure_ascii=False).encode()).hexdigest()[:20]
            out.append(dict(id=key,document=ident,source=source,start=start,end=end,evidence=sentence,mentions=mentions,kind=kind,cue=cue,reason=reason,parents=parents,child=child,review_required=True))
    return out


def compile_graph(concepts,candidates,decisions):
    """Only explicitly approved, directional evidence can enter a model graph.
    No inferred unions, transitive closure, or unreviewed promotion.
    """
    concepts=list(concepts);allowed=set(concepts)
    if len(allowed)!=len(concepts) or not concepts:raise ValueError('invalid concept set')
    by_id={c['id']:c for c in candidates}
    if len(by_id)!=len(candidates):raise ValueError('duplicate candidate IDs')
    seen=set();parents={};evidence={}
    for d in decisions:
        key=d['candidate_id'];reviewer=d.get('reviewer','');why=d.get('justification','')
        if key in seen or key not in by_id:raise ValueError('duplicate or unknown review')
        seen.add(key)
        if d.get('decision') not in ('approve','reject') or not isinstance(reviewer,str) or not reviewer.strip() or not isinstance(why,str) or not why.strip():raise ValueError('invalid review decision')
        if d['decision']=='reject':continue
        c=by_id[key];child=c['child'];ps=tuple(sorted(c['parents']))
        if c['kind'] not in DIRECTED or not ps or child not in allowed or child in ps or len(set(ps))!=len(ps) or not set(ps)<=allowed:raise ValueError('ineligible directed candidate')
        if child in parents and parents[child]!=ps:raise ValueError('incompatible parent sets; cannot automatically merge')
        parents[child]=ps;evidence.setdefault(child,[]).append({'candidate':c,'review':d})
    graph=TopologicalSorter()
    for j in sorted(concepts):graph.add(j,*parents.get(j,()))
    try:order=list(graph.static_order())
    except CycleError as e:raise ValueError('reviewed graph contains a cycle') from e
    return {'skills':order,'parents':{j:list(parents[j]) for j in order if j in parents},'evidence':evidence,'policy':'explicitly approved directional evidence only; no automatic prerequisite validation','unreviewed_count':len(candidates)-len(seen)}


def model_from_graph(graph,items,**kwargs):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'scalable_v2'))
    from engine import Model
    order=graph['skills'];index={s:i for i,s in enumerate(order)}
    if len(index)!=len(order):raise ValueError('duplicate skills')
    parents={index[child]:tuple(index[p] for p in ps) for child,ps in graph['parents'].items()}
    tags=tuple(tuple(index[s] for s in item['skills']) for item in items)
    return Model(len(order),parents,tags,tuple(item['family'] for item in items),**kwargs)


def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False);f.write('\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('extract');a.add_argument('--documents',required=True);a.add_argument('--vocabulary',required=True);a.add_argument('--out',required=True)
    b=sub.add_parser('compile');b.add_argument('--vocabulary',required=True);b.add_argument('--candidates',required=True);b.add_argument('--reviews',required=True);b.add_argument('--out',required=True)
    args=p.parse_args();v=load(args.vocabulary)
    if args.command=='extract':save(args.out,extract(load(args.documents),v))
    else:save(args.out,compile_graph(v,load(args.candidates),load(args.reviews)))
if __name__=='__main__':main()
