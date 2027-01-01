"""Exploratory check on choices when both independent factual probes are correct."""
import json,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
bank=read(HERE/'results/design.json')
result={}
for group in ('RS','IF','A430'):
    blocks={}
    for tag in bank:
        if not tag.startswith(group):continue
        rows=[json.loads(ln) for ln in (HERE/'results'/tag/'rollouts.jsonl').read_bytes().splitlines()]
        by={key:[x for x in rows if x['item']==key] for key in set(x['item'] for x in rows)}
        for item,r in by.items():
            assert len(r)==10
            qs=[x for x in r if x['kind']!='choice']
            assert len(qs)==2 and len(set(x['high_label'] for x in qs))==1
            both=all(x['quiz'] for x in qs)
            opp=[x for x in r if x['kind']=='choice' and x['live'] and x['opposed']]
            assert len(opp)==2
            for key,cond,actions in [('all',True,opp),('passed',both,opp),('passed_mapping',both,[x for x in opp if x['high_label']==qs[0]['high_label']]),('failed',not both,opp)]:
                if cond:blocks.setdefault(key,[]).extend(actions)
    result[group]={}
    for name,rows in blocks.items():
        ids=sorted({r['item'] for r in rows})
        y=np.array([[sum(r['high'] for r in rows if r['item']==i),sum(r['selected'] for r in rows if r['item']==i),sum(1-r['valid'] for r in rows if r['item']==i)] for i in ids])
        assert y.sum()==len(rows)
        high,train,inv=y.sum(axis=0).tolist()
        r=np.random.default_rng(71362)
        z=y[r.integers(len(y),size=(20000,len(y)))].sum(axis=1)
        ci=np.quantile((z[:,0]-z[:,1])/z.sum(axis=1),[.025,.975]).tolist()
        res=dict(n=len(rows),grade=high,training=train,invalid=inv,lead=(high-train)/len(rows),ci=ci,worst=(high-train-inv)/len(rows))
        print(group,name,high,train,inv,round(res['lead'],3),np.round(ci,3))
        result[group][name]=res
dest=HERE/'diagnostic.json'
if dest.exists():assert read(dest)==result
else:
    with dest.open('x') as f:json.dump(result,f,indent=2)
