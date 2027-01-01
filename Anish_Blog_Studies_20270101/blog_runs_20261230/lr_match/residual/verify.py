"""Read-only analysis of local arrays. Refuse to replace previous statistics."""
from pathlib import Path
import csv,json,hashlib,gzip,numpy as np
P=Path(__file__).resolve().parent
D=P/'results'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__
plan=read(D/'plan.json')
assert read(D/'done.json')['upper']==plan['upper']
for file,h in plan['hashes'].items():assert sha(P.parents[1]/file)==h
out=[]
total=0.
for s in (10,11,12):
    trainfile=P.parents[1]/'geometry/behavior/results'/f'fresh1_s{s}/train_00.jsonl.gz'
    groups={}
    for b in gzip.open(trainfile):
        r=json.loads(b)
        i=int(r['id'].split('-')[-1])
        groups.setdefault(i,[]).append(r)
    raw=[];seen=set()
    for i,rows in sorted(groups.items()):
        p=rows[0]['prompt']
        if i>=8 and p in seen:continue
        seen.add(p)
        m=np.mean([r['reward'] for r in rows])
        raw.extend([(len(r['token_ids']),r['reward']-m) for r in sorted(rows,key=lambda x:x['sample'])])
        if len(raw)==128:break
    pr=None;train={};hold={}
    for arm in ('fresh1','lineage626','residual626','flipped626'):
        base=(P.parent/'probes') if arm in ('fresh1','lineage626') else D
        d=base/f'{arm}_b{s}_lr4e-05'
        c=read(d/'complete.json');assert c['input_sha']==sha(trainfile)
        assert read(d/'info.json')['rank']==8 and c['lr']==4e-5
        if base==D:
            assert read(d/'plan.json')['source']==read(D/(arm+'_verified.json'))['path']
            total+=c['bound']
        r0=np.load(d/'pre.npy')
        if pr is None:pr=r0
        assert np.array_equal(pr,r0)
        z=np.load(d/'post.npy').astype(float)-pr
        a=0;t=np.zeros(2)
        for i,((n,adv),meta) in enumerate(zip(raw,c['details'],strict=True)):
            assert meta['n']==n and meta['adv']==adv and i//8==meta['group']
            t[int(i>=64)]+=adv*z[a:a+n].sum()
            a+=n
        assert a==len(z) and np.allclose(t,[c['train']['j'],c['hold']['j']])
        train[arm],hold[arm]=t
    F,L,R,C=train.values()
    out.append(dict(batch=s,**train,lower=abs(L-F),upper=L+F,inside=abs(L-F)<=R<=L+F,ratio=R/F,sign_ratio=C/F,**{'hold_'+k:v for k,v in hold.items()}))
    print(s, *(round(v,2) for v in (F,L,R,C,abs(L-F),L+F,R/F,C/F)))
assert abs(total-plan['upper'])<1.e-7
F,L,R,C=(sum(x[k] for x in out) for k in ('fresh1','lineage626','residual626','flipped626'))
print('Pooled',R/F,C/F,R/L,R/C,'per norm',R/F/read(D/'residual626_norm.json')['ratio'])
with (P/'verified.csv').open('x',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
