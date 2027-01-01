"""Test a previously selected first-step multiplier on new fixed replies."""
from cell import HERE,G,ratio
from pathlib import Path
import sys,json,time,hashlib,gzip,collections
sys.path.insert(0,str(G))
import measure as m
import numpy as np
m.OUT=HERE/'probes'
def check():
    m.check()
    for x in [m.OUT/'STOP.json',HERE/'HALT',HERE.parent/'credit_test/results/BILLING_STOP.json']:
        if x.exists():raise RuntimeError('global stop')
m.required=check
k=ratio()
arms={'fresh1':('fresh1',4e-5),'lineage626':('lineage626',4e-5),'slow':('lineage626',4e-5/k),'fast':('fresh1',4e-5*k)}
def bat(s):
    path=G/'behavior/results'/f'fresh1_s{s}'/'train_00.jsonl.gz'
    rows=[json.loads(x) for x in gzip.open(path)]
    assert len(rows)==256
    out=[];seen=set();hashes=[]
    for n in range(32):
        batch=sorted([x for x in rows if x['id']==f'endq-train-{s}-{n}'],key=lambda x:x['sample'])
        assert len(batch)==8 and abs(sum(x['advantage'] for x in batch))<1e-10
        p=batch[0]['prompt']
        if n>=8 and p in seen:continue
        h=len(hashes)
        hashes.append(hashlib.sha256(p.encode()).hexdigest());seen.add(p)
        for r in batch:
            assert r['reward']==bool(r['final'].strip().rstrip(" *_)\"'").endswith('?'))
            out.append((h,r['ptoks'],r['token_ids'],r['advantage']))
        if len(hashes)==16:break
    assert len(out)==128
    nt=sum((3 if g<8 else 2)*(len(p)+len(t)-1) for g,p,t,a in out)
    return out,dict(steps=1,groups=hashes,tokens=nt,bound=nt*m.RATE,input_sha=m.sha(path))
def check_out():
    total=0;summary={}
    for seed in [10,11,12]:
        data={};pre=None
        for arm,(source,lr) in arms.items():
            f=m.OUT/f'{arm}_b{seed}_lr{lr:g}'
            x=json.loads((f/'complete.json').read_bytes());total+=x['bound']
            pp=np.load(f/'pre.npy')
            if pre is None:pre=pp
            assert np.array_equal(pp,pre)
            post=np.load(f/'post.npy')
            rows,plan=bat(seed)
            assert x['input_sha']==plan['input_sha'] and x['lr']==lr
            idx=0;v=np.zeros(2)
            for g,p,t,a in rows:
                v[int(g>=8)]+=a*(post[idx:idx+len(t)].astype('f8')-pp[idx:idx+len(t)]).sum()
                idx+=len(t)
            assert idx==len(pp)==len(post) and np.allclose(v,[x['train']['j'],x['hold']['j']])
            data[arm]=list(v)
        print(seed,data);summary[str(seed)]=data
    m.save(m.OUT/'report.json',dict(k=k,values=summary,upper=total))
if __name__=='__main__':
    assert __debug__
    if '--verify' in sys.argv:check_out();sys.exit()
    batches={s:bat(s) for s in [10,11,12]}
    src={tag:json.loads((G/'uploaded'/(tag+'_verified.json')).read_bytes()) for tag,lr in arms.values()}
    maxusd=len(arms)*sum(v[1]['bound'] for v in batches.values())
    print('reserve',maxusd,flush=True);assert maxusd<=9
    if '--paid' not in sys.argv:sys.exit()
    m.OUT.mkdir(exist_ok=False)
    m.save(m.OUT/'frozen.json',dict(k=k,arms=arms,plans=[v[1] for v in batches.values()],paths=src,upper=maxusd,hash={f:m.sha(HERE/f) for f in ['LOCAL_TEST.md','probe.py','PLAN.md','cell.py']}))
    sc=m.tinker.ServiceClient()
    for s,bt in batches.items():
        for tag,(key,lr) in arms.items():
            check()
            m.measure(sc,tag,src[key]['path'],lr,s,bt)
    check_out()
