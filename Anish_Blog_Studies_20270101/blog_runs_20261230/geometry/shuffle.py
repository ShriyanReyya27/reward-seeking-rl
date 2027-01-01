"""Label permutation intervention. Imports the previously validated first-update harness."""
import os,sys,json,time,concurrent.futures as cf, re
import measure as m
import numpy as np
from pathlib import Path
from features import dispatch as guard
D=m.D
m.OUT=D/'shuffle'
TAGS=['direction','norm','sign31']
SEEDS=range(71,75)
read=lambda p:json.loads(p.read_bytes())
def variant(bt,seed):
    rows,plan=bt
    changed=[]
    for start in range(0,128,8):
        group=rows[start:start+8]
        key=int(plan['groups'][start//8][:12],16)
        take=np.random.default_rng([seed,key]).permutation(8)
        assert sum(r[-1] for r in group)==0 and len({r[-1] for r in group})==2
        changed.extend((g,p,t,group[int(idx)][-1]) for (g,p,t,_),idx in zip(group,take))
    a=[r[-1] for r in rows]; v=[r[-1] for r in changed]
    assert len(changed)==128 and sorted(a)==sorted(v)
    return changed,dict(plan,assignment=v,original=a,permutation=seed)
def main():
    base=m.batches(m.getbatch('b0'),m.getbatch('b1'))
    data={seed:[variant(bt,seed) for bt in base] for seed in SEEDS}
    bound=sum(x[1]['bound'] for x in base)*len(TAGS)*len(SEEDS)
    guard.valid()
    cost=guard.cost()[1]+22+bound
    print('campaign guard',cost,'this guard',bound,'GB margin',guard.memory())
    assert cost<640 and bound<12
    assert all((m.paths()/(tag+'_verified.json')).exists() for tag in TAGS)
    if sys.argv[1:]!=['--launch']:return
    m.required();m.OUT.mkdir(exist_ok=False)
    m.save(m.OUT/'frozen.json',dict(tags=TAGS,seeds=list(SEEDS),bound=bound,source=m.sha(Path(__file__)),plan=m.sha(D/'SHUFFLE_PLAN.md')))
    sc=m.tinker.ServiceClient()
    with cf.ThreadPoolExecutor(2) as pool:
        for i,seed in enumerate(SEEDS):
            for tag in TAGS[i%3:]+TAGS[:i%3]:
                guard.valid();m.required()
                while guard.memory()<3.0:time.sleep(45);guard.valid();m.required()
                path=read(m.paths()/(tag+'_verified.json'))['path']
                jobs=[pool.submit(m.measure,sc,f'{tag}_p{seed}',path,4e-5,k,bt) for k,bt in enumerate(data[seed])]
                for job in jobs:job.result()
                for k in (0,1):
                    name=f'_b{k}_lr4e-05'
                    ref=np.load(D/'projection'/('norm'+name)/'pre.npy')
                    test=np.load(m.OUT/(f'{tag}_p{seed}'+name)/'pre.npy')
                    assert np.array_equal(test,ref), (seed,tag,k,'start')
    m.save(m.OUT/'finished.json',dict(done=time.time()))
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(type(e).__name__,re.sub(r'https?://\S+|(?:tml-|fw_|sk-)\S+','[redacted]',str(e))[:250])
        sys.exit(1)
