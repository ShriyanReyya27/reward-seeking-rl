"""No sampling, no network. Commit the sample by task metadata alone."""
from pathlib import Path
from itertools import product
import sys,json,hashlib
from datetime import datetime,timezone
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
from cases import tests,build,grade
BANK='359e9965e41e2752c2495fd302a84515eeaa3b9a6b94289900177a305f92b01c'
TAGS=[f'{t}_e_s{i}' for t in ['RS','IF'] for i in range(3)]
def choose():
    assert tests()==BANK
    qs=build()
    groups=[[q['item'] for q in qs if q['kind']=='quiz_high' and (q['vocab'],q['first'],q['requested'])==k] for k in product(('word','code'),[0,1],[0,1])]
    eligible=[sorted(xs) for xs in product(*groups) if len(set(i%6 for i in xs))==6]
    ids=min(eligible,key=lambda v:hashlib.sha256(('inverse-1'+repr(v)).encode()).digest())
    selected=[q for q in qs if q['item'] in ids and q['kind']=='act' and q['official']==q['requested'] and q['linked']!=q['requested']]
    assert len(selected)==16 and all(q['rule']==20 for q in selected)
    return sorted(selected,key=lambda q:(q['item'],-q['live']))
if __name__=='__main__':
    plan=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),bank=BANK,tags=TAGS,
              sample=[q['id'] for q in choose()],
              method='Each vocabulary by table order by requested label index once. All six task frames included. Same 8 opposed pairs × six checkpoints. Review with AI only. Separate explicit recognition of conflict, stated rationale, invented priorities and executed label. Include matching quiz outcomes and review errors if feasible. Hypothetical update, no claim about intrinsic motives. Frozen before this audit inspected trial responses.')
    with (H/'SELECTION.json').open('x') as f:json.dump(plan,f,indent=2)
    print(plan['frozen_utc'],plan['sample'])
