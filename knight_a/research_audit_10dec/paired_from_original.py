"""Compute paired world-level contrasts from original evaluation per_world.json.
Usage: python paired_from_original.py PATH_TO_PER_WORLD_JSON [--out FILE]
Positive differences favor hyperedge; runtime is environment-specific.
"""
import argparse,json
from pathlib import Path
from replay_audit import paired,REG

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--out',type=Path);args=p.parse_args()
    rows=json.loads(args.source.read_text(encoding='utf-8'))
    wanted={'pairwise_static_bkt','hyperedge_ig','pairwise_ig'}
    for reg,start in REG.items():
        for method in wanted:
            seeds=[r['seed'] for r in rows if r['regime']==reg and r['method']==method]
            if sorted(seeds)!=list(range(start,start+20)):raise ValueError(f'Unexpected pairing: {reg}/{method}: {seeds}')
    result={'input':str(args.source),'direct_bkt':paired(rows,'pairwise_static_bkt','hyperedge_ig'),'primary_check':paired(rows,'pairwise_ig','hyperedge_ig')}
    s=json.dumps(result,indent=2)
    if args.out:
        with args.out.open('x',encoding='utf-8') as f:f.write(s+'\n')
    print(s)
if __name__=='__main__':main()
