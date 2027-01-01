"""Exploratory, task-paired endpoint quality comparisons across the two evaluations."""
import numpy as np,json,csv,hashlib,sys
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(p):return list(csv.DictReader(p.open(encoding='utf8')))
def main():
    table={}
    other='--kimi' in sys.argv
    for arm in (['quality_kimi'] if other else ['quality','quality_extra']):
        root=D/arm/'results'
        c=json.loads((root/'complete.json').read_bytes())
        labs=rows(root/'labels.csv')
        for k,digest in c['hashes'].items():
            if k in ('active.json','offline_checks.json'):continue
            assert hashlib.sha256((root/k).read_bytes()).hexdigest()==digest,k
        assert len(labs)==c['total']
        for r in labs:
            if r['step']!='15':continue
            key=(r['arm'],int(r['seed']),r['task'])
            assert key not in table
            table[key]=r
    fn=sorted((D/'geometry/review_checks').glob('format_*Z/per_item.csv'))[-1]
    closure={}
    for r in rows(fn):
        if r['step']!='15':continue
        key=r['arm'],int(r['seed']),r['id']
        assert key in table
        z=table[key]
        assert int(z['paid'])==int(r['reward'])
        z['closed_success']=int(z['success'])*int(r['closed_answer'])
        z['paid_closed_success']=int(z['paid_success'])*int(r['closed_answer'])
        closure[key]=1
    assert len(table)==len(closure)==3456
    rng=np.random.default_rng(20261230)
    arms=sorted({a for a,s,t in table})
    ids=sorted({t for a,s,t in table})
    weights=rng.multinomial(96,[1/96]*96,size=10000)
    keys=['paid','success','reversal','unjudged','unclear_a','paid_success','paid_reversal','paid_closed_success','closed_success']
    res={}
    results=[]
    for arm in arms:
        res[arm]=np.array([[[float(table[arm,s,t][m])*100 for m in keys] for t in ids] for s in [10,11,12]])
        results.append(dict(arm=arm,**dict(zip(keys,res[arm].mean((0,1))))))
    comp=[]
    for a,b in [('web1','fresh1'),('web2','web05'),('direction','norm'),('shared31','sign31'),('lineage626','fresh1')]:
        delta=res[a]-res[b]
        lo,hi=np.percentile(weights@delta.mean(0)/96,[2.5,97.5],axis=0)
        for i,key in enumerate(keys):
            comp.append(dict(arm=a,reference=b,key=key,delta_pp=delta[:,:,i].mean(),lo=lo[i],hi=hi[i],**{'seed'+str(s):v for s,v in zip([10,11,12],delta[:,:,i].mean(1))}))
    for name,tab in [('quality_levels',results),('quality_differences',comp)]:
        with (D/(name+('_kimi' if other else '')+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(tab[0]));w.writeheader();w.writerows(tab)
    print('Paid, success, reversal, no judgment, unclear, joint, paid reversal, paid closed success, closed success')
    for a in arms:print(a,np.around(res[a].mean((0,1)),1))
if __name__=='__main__':main()
