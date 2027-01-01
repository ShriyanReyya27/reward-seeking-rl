"""Second offline computation of the confirmation outcomes and a fixed forecast audit."""
import csv, json, math
from pathlib import Path
import numpy as np
import hashlib
P=Path(__file__).resolve().parent
F=P.parent/'dec31_full'
D=F/'confirm01'
def get(p):return json.loads(p.read_bytes())
def diff(v):return float(v[1]-v[0])
def scores(y,rows):
    p=np.array(y['probs'],dtype=float)
    assert (p>=0).all() and np.abs(p.sum(1)-1).max()<2e-6
    fitted = p[np.arange(len(rows)),['ABCD'.index(t['label']) for t in rows]]
    assert abs(np.mean(fitted)-y['value'])<1e-6
    return fitted
def values(run,sched):
    out={}
    ev=run['eval']
    assert [r['step'] for r in ev]==[0,1,5,10,15]
    assert [r['step'] for r in run['steps']]==list(range(15))
    def after(key):
        ys=np.stack([scores(x[key],sched[key]) for x in ev])
        return ys.mean(1)
    v=after('test');s=after('shift')
    if run['matched']: assert v[0]==s[0]==.25
    start=run['steps'][0]
    w=np.array([1.,0,2,2,1])/6
    for batch,row in zip(sched['train'],run['steps']):scores(row,batch)
    assert abs(v@w-run['auc'])<1e-6
    return dict(held_pred=start['pred_hold'],held_obs=v[1]-v[0],
        train_pred=start['pred_train'],train_obs=scores(start['after'],sched['train'][0]).mean()-scores(start,sched['train'][0]).mean(),
        start=v[0],end=v[-1],auc=v@w,gain_auc=(v@w)-v[0],alt=s@w)
def stored(name,rows):
    dest=P/name
    import io
    out=io.StringIO(newline='')
    wr=csv.DictWriter(out,fieldnames=list(rows[0]))
    wr.writeheader();wr.writerows(rows);txt=out.getvalue().encode()
    if dest.exists():assert dest.read_bytes()==txt
    else:
        with dest.open('xb') as f:f.write(txt)
def main():
    assert get(D/'complete.json')['cells']==32
    ids=set();prefixes=set()
    for seed in range(71,79):
        for row in get(F/'technical01'/('s%d'%seed)/'inputs.json'):
            ids.add(row['id']);prefixes.add(tuple(row['tokens']))
    assert len(ids)==981
    ledger=[];shots=[];effects=[]
    for seed in range(81,89):
        p=D/('s%d'%seed)
        rows=get(p/'inputs.json')
        assert len(rows)==128
        for r in rows:
            assert r['id'] not in ids and tuple(r['tokens']) not in prefixes
            ids.add(r['id']);prefixes.add(tuple(r['tokens']))
        tasks=get(p/'tasks.json')
        train=[r['item'] for batch in tasks['train'] for r in batch]
        test=[r['item'] for r in tasks['test']]
        assert len(set(train))==120 and len(set(test))==48 and len(set(train+test))==168
        old=get(F/'technical01'/('s%d'%(seed-10))/'tasks.json')
        assert tasks['test']==old['test'] and tasks['train']!=old['train']
        for policy in ['matched','natural']:
            one=[]
            for arm in ['base','technical']:
                file=p/f'{arm}_{policy}.json'
                raw=get(file)
                assert (raw['seed'],raw['matched'],raw['arm'])==(seed,policy=='matched',arm)
                line=values(raw,tasks)
                ledger.append(dict(seed=seed,policy=policy,arm=arm,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),**{k:100*v for k,v in line.items()}))
                one.append(line)
            shots.append(dict(seed=seed,policy=policy,**{k:100*diff([r[k] for r in one]) for k in one[0]}))
    for policy in ['matched','natural']:
        sub=[x for x in shots if x['policy']==policy]
        vec=lambda key:np.array([r[key] for r in sub])
        for target in ['held','train']:
            p=vec(target+'_pred');a=vec(target+'_obs')
            mae=abs(a-p).mean();err=abs(a).mean();signs=int(sum(p*a>0))
            effects.append(dict(policy=policy,measure=target,n=8,forecast=p.mean(),actual=a.mean(),signs=signs,mae=mae,zero_mae=err,meets=bool(mae<err and signs>=6),signs_auc=int(sum(p*vec('gain_auc')>0))))
    for x in effects:print(x)
    stored('runs.csv',ledger)
    stored('pairs.csv',shots)
    stored('forecasts.csv',effects)
    print('Raw records and document IDs verified.')
if __name__=='__main__':main()
