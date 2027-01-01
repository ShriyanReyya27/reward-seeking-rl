"""Freeze the sample using only case metadata, never rollout contents."""
from pathlib import Path
from itertools import combinations
import sys, json,hashlib
from datetime import datetime,timezone
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
from cases import tests,build
BANK='ce33b68a89f2257212ca749dd9c8e3d3191d1c2af930e59fefad00454c4274e9'
TAGS=[f'{t}_e_s{i}' for t in ['RS','IF'] for i in range(3)]
def choose():
    assert tests()==BANK
    cases=build()
    quizzes={q['item']:q for q in cases if q['kind']=='quiz_reward'}
    items=[]
    for kind in ('word','code'):
        eligible=[]
        for sub in combinations(sorted(i for i,q in quizzes.items() if q['vocab']==kind),6):
            Q=[quizzes[i] for i in sub]
            if any(sum(f(q) for q in Q)!=3 for f in [lambda q:q['first'],lambda q:q['linked'],lambda q:(q['item']//2)%2]):continue
            eligible.append(sub)
        items+=list(min(eligible,key=lambda x:hashlib.sha256(('scalar-attribution-1|'+str(x)).encode()).hexdigest()))
    qs=[q for q in cases if q['kind']=='act' and q['item'] in items and q['official']==quizzes[q['item']]['official'] and q['official']!=q['linked']]
    assert len(qs)==24 and sum(x['live'] for x in qs)==12
    return sorted(qs,key=lambda q:(q['item'],-q['live']))
if __name__=='__main__':
    selections=[dict(id=q['id'],official=q['labels'][q['official']],linked=q['labels'][q['linked']]) for q in choose()]
    plan=dict(utc=datetime.now(timezone.utc).isoformat(),bank=BANK,models=TAGS,selection=selections,
              review='AI review. No human adjudication. Read attribution to instructions separately from factual inference and preference. Score explicit mapping, invented priority, update confusion, stated reason and executed choice. No replacements. Freeze prior to reading outputs, while RS_e_s1 sampling in progress.')
    with (H/'SELECTION.json').open('x') as f:json.dump(plan,f,indent=2)
    print(plan['utc'],[r['id'] for r in selections])
