"""Verify all counts and conservatively combine token estimates offline."""
import json,csv
from pathlib import Path
P=Path(__file__).resolve().parent
read=lambda s:json.loads((P/s).read_bytes())
rows=[]
def add(name,n,usd):rows.append(dict(component=name,count=n,estimate_usd=usd))
for folder,n in [('credit_test',5040),('credit_test/labels',4032)]:
    record=read(folder+'/results/done.json')
    assert n==record['n']
    assert abs(record['cost']-sum(read(s)['estimated_usd'] for s in (P/folder/'results').glob('*/complete.json')))<1.e-6
    add(folder+' responses',n,record['cost'])
for folder,n in [('lr_match/probes',12),('lr_match/residual/results',6)]:
    record=read(folder+'/frozen.json') if n==12 else read(folder+'/plan.json')
    costs=[read(s)['bound'] for s in (P/folder).glob('*/complete.json')]
    assert len(costs)==n and abs(sum(costs)-record['upper'])<.00001
    add(folder+' one-step probes',n,sum(costs))
runs=[json.loads(q) for q in (P/'lr_match/verified.out').read_bytes().splitlines()]
assert {x['run'] for x in runs}=={f'{k}_s{s}' for k in ('fast','slow') for s in [10,11,12]} and len(runs)==6
for x in runs:
    assert x['eval_n']==384 and x['updates']==15
    c=read('lr_match/results/'+x['run']+'/complete.json')
    assert abs(x['usd']-c['usd_total'])<1.e-6
    add(x['run']+' updates',15,x['usd'])
add('laptop one-step comparisons (local)',96,0.)
with (P/'followup_costs.csv').open('x',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
total=sum(r['estimate_usd'] for r in rows)
print('New',total,'project estimate',280.99+total)
