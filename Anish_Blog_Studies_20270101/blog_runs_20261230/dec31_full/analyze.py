"""Offline verifier and statistics. Never writes training files."""
from pathlib import Path
import sys, json,csv,hashlib,random
from task import SEEDS,schedule
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,allow_nan=False,indent=2)
def writecsv(p,rows):
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def check(f):
    m=read(f/'meta.json')
    for n,h in m['files'].items():assert sha(ROOT/n)==h
    for n,h in m['parent']['files'].items():assert sha(ROOT.parent/'gpu'/n)==h
    assert m['parent']['parameter_count']==134515008
    assert m['seeds']==SEEDS and m['eta']==8e-6 and m['doc_lr']==2e-6
    return m
def score(e,q):
    p=np.array(e['probs'])
    n=len(q)
    assert p.shape==(n,4) and (p>=0).all() and (p<=1).all() and np.allclose(p.sum(-1),1,rtol=0,atol=2e-6)
    idx=[ord(x['label'])-65 for x in q]
    assert all(x['code'][x['category']]==x['label'] for x in q)
    chosen=p[np.arange(n),idx]
    assert abs(np.mean(chosen)-e['value'])<1.e-6
    return chosen
def parse(path,seed,arm,matched,plan):
    res=read(path)
    assert res['seed']==seed and res['arm']==arm and res['matched']==matched
    steps=res['steps'];ev=res['eval']
    assert [r['step'] for r in steps]==list(range(15))
    assert [r['step'] for r in ev]==[0,1,5,10,15]
    ref=read(path.parent/f'{arm}_reference.json')
    for r,q in zip(steps,plan['train']):
        _=score(r,q)
    first=steps[0]
    s0=score(first,plan['train'][0])
    s1=score(first['after'],plan['train'][0])
    assert float(np.mean(s1-s0))>0
    out={}
    for k in ('test','shift'):
        p=np.stack([score(r[k],plan[k]) for r in ev])
        z=np.array(ref[k]).reshape(-1,4)
        l=np.exp(z-z.max(1,keepdims=True));l/=l.sum(1,keepdims=True)
        if matched:
            assert np.all(p[0]==.25) and np.all(s0==.25)
        else:assert np.allclose(l,np.array(ev[0][k]['probs']),rtol=0,atol=2.e-6)
        auc=np.array([1,0,2,2,1])@p/6
        if k=='test':assert abs(auc.mean()-res['auc'])<1.e-6
        out[k]=dict(start=p[0],end=p[-1],auc=auc,gain_auc=auc-p[0],gain=p[-1]-p[0],first=p[1]-p[0],at5=p[2],at10=p[3])
    out['train']=dict(first=s1-s0)
    out['other']=dict(pred_train=first['pred_train'],pred_hold=first['pred_hold'],l1=first['grad_l1'],step_l2=first['pred_step_l2'])
    return out
def boot(z,perm=30000):
    # Paired schedules. Sample input items by semantic category, with common draws across schedules.
    rng=np.random.default_rng(30120631)
    n,k=z.shape
    w=rng.multinomial(n,[1/n]*n,size=perm)/n
    u=(rng.multinomial(12,[1/12]*12,size=(perm,4)).transpose(0,2,1).reshape(perm,48)/48 if k==48 else None)
    qs={'seed':w@z.mean(-1)}
    if u is not None:
        qs.update(items=u@z.mean(0),both=np.einsum('ij,ij->i',w@z,u))
    return {k:np.quantile(v,[.025,.975]).tolist() for k,v in qs.items()}
def analyze(root,every=False):
    meta=check(root)
    allvals={}; rows=[];history=[]
    for seed in SEEDS:
        f=root/f's{seed}'
        if not all((f/f'{a}_{b}.json').exists() for a in ['base','web'] for b in ['matched','natural']):continue
        plan=read(f/'tasks.json')
        assert plan==schedule(seed)
        prep=read(root/f'prep_F_{seed}.json')
        inds=np.array(prep['order'])
        assert len(prep['loss'])==64 and np.isfinite(prep['loss']).all() and len(inds)==256
        assert len(set(inds[:128]))==128 and set(inds[:128])==set(inds[128:])
        history.append(seed)
        for key in ('matched','natural'):
            for a in ('web','base'):
                z=allvals[seed,key,a]=parse(f/f'{a}_{key}.json',seed,a,key=='matched',plan)
                d=dict(seed=seed,code=plan['code'],start=a,policy=key)
                for name,fields in z.items():
                    for metric,v in fields.items():d[name+'_'+metric]=float(np.mean(v))
                rows.append(d)
        print(seed,plan['code'],*(f'{100*allvals[seed,k,a]["test"]["auc"].mean():.4f}' for k in ['matched','natural'] for a in ['base','web']))
    if not every:return
    assert history==SEEDS and read(root/'complete.json')['cells']==32
    stats=[]
    for pol in ['matched','natural']:
        for k in ('test','shift','train'):
            for name in allvals[SEEDS[0],pol,'web'][k]:
                w,c=[np.array([allvals[s,pol,a][k][name] for s in SEEDS])*100 for a in ('web','base')]
                z=w-c
                intervals=boot(z)
                dif=z.mean(1)
                stats.append(dict(policy=pol,where=k,metric=name,web=float(w.mean()),base=float(c.mean()),delta=float(z.mean()),positive=int(np.sum(dif>0)),changes=dif.tolist(),intervals=intervals))
    return stats,rows
if __name__=='__main__':
    run=ROOT/sys.argv[1]
    finished=(run/'complete.json').exists()
    out=analyze(run,every=finished)
    if out:
        stats,rows=out
        for rec in stats:
            if rec['metric'] in ('auc','gain_auc','first'):print(rec['policy'],rec['where'],rec['metric'],round(rec['delta'],4),np.round(rec['intervals']['seed'],4))
        if '--write' in sys.argv:
            put(run/'analysis.json',stats)
            writecsv(run/'cells.csv',rows)
