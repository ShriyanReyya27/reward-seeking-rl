from pathlib import Path
import json,statistics
f=Path('jan_match/study01')
for task in ['routing','ranking','retrieval','natural']:
    rows=[]
    for a in sorted(f.glob('s??')):
        p=[a/(task+'_'+k+'.json') for k in ['base','nominal','adjusted']]
        if all(z.exists() for z in p):
            A,B,C=[json.loads(z.read_bytes())['auc']*100 for z in p]
            rows.append([B-A,C-A,C-B])
    if rows: print(task,len(rows),[round(statistics.mean(v),4) for v in zip(*rows)], [sum(z>0 for z in v) for v in zip(*rows)])
