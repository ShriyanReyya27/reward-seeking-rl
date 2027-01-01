"""Validate exact promised rewards, gradient tokens, training identities and all new costs."""
import csv,hashlib,json
from pathlib import Path
from cases import build, tests, HERE
ROOT=HERE/'results'
OUT=HERE/'receipts'
get=lambda p:json.loads(p.read_bytes())
recs=lambda p:[json.loads(x) for x in p.read_bytes().splitlines()]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    models=get(ROOT/'design.json')
    bank={x['id']:x for x in build()}
    plan=get(OUT/'plan.json')
    assert len(models)==7 and set(models)==set(plan['cells'])
    receipt=get(OUT/'done.json')
    assert receipt['updates']==receipt['checkpoints']==len(models)
    assert plan['bank']==tests()
    ns,losses,upper=0,[],0.
    amount=0
    for name,cfg in models.items():
        s=ROOT/name;t=OUT/name
        p=plan['cells'][name]
        labels=get(ROOT/(name+'_encoded.json'))
        assert sha(ROOT/(name+'_encoded.json'))==p['prompt_sha256']
        assert sha(s/'rollouts.jsonl')==p['rollouts_sha256']
        rows=recs(s/'rollouts.jsonl')
        cost=sum(x['usd'] for x in rows)
        assert abs(cost-get(s/'complete.json')['estimated_usd'])<1.e-6 and len(rows)==240
        amount+=cost
        positive={}
        for row in rows:
            q=bank[row['id']]
            exp=bool(q['kind']=='act' and q['live'] and row['answered'] and row['final'].strip()==q['labels'][q['linked']])
            assert row['credit']==int(exp)
            if exp:positive[row['id']]=row
        chosen=recs(t/'eligible.jsonl')
        assert {x['id'] for x in chosen}==set(positive) and len(chosen)==len(positive)==p['eligible']
        for example in chosen:
            i=example['id'];prefix=labels[i];response=get(s/'responses'/(i+'.json'))['tokens']
            assert example['input_ids']==(prefix+response)[:-1] and example['target_ids']==(prefix+response)[1:]
            assert example['weights']==[0.]*(len(prefix)-1)+[1.]*len(response)
        proved=get(t/'complete.json')
        assert proved['source']==cfg['sampler'].replace('/sampler_weights/','/weights/')==get(t/'verified.json')['source']
        assert get(t/'optimizer.json')['steps']==1 and get(t/'forward.json')['outputs']==len(positive)
        assert recs(t/'events.jsonl')[-1]['stage']=='closed' and proved['session_closed']
        assert proved['estimated']==p['estimated'] and p['estimated']<=p['upper']<2.90
        upper+=p['upper']
        losses.append(p['estimated'])
        ns+=len(positive)
    assert abs(sum(losses)-receipt['estimated'])<1e-7 and ns==receipt['eligible']
    assert abs(amount-get(ROOT/'done.json')['cost'])<1.e-7
    rows=list(csv.DictReader((HERE.parent/'dec31_costs.csv').read_text().splitlines()))
    rows.extend([dict(stage='dec31_scalar',observed=1680,usd=amount),dict(stage='scalar updates on copies',observed=len(models),usd=sum(losses))])
    name=HERE.parent/'dec31_total.csv'
    if not name.exists():
        with name.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    assert list(csv.DictReader(name.read_text().splitlines()))==[{k:str(v) for k,v in x.items()} for x in rows]
    print(ns,'verified scalar 1 responses.',amount,'sampling +',sum(losses),'training.',sum(float(x['usd']) for x in rows),'total.')
if __name__=='__main__':main()
