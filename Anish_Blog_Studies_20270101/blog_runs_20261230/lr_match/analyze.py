"""Offline summary. Only display records from complete arms unless --progress."""
import sys,csv,gzip,json
import numpy as np
from cell import HERE,G,ratio
read=lambda p:json.loads(p.read_bytes())
roots={'fresh1':G/'behavior/results','lineage626':G/'lineage/results','slow':HERE/'results','fast':HERE/'results'}
seeds=[10,11,12];stages=[0,5,10,15]
def write(path,rows):
    with (HERE/path).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def curves():
    curves=[];levels={}
    ref={}
    progress='--progress' in sys.argv
    for a,base in roots.items():
        for s in seeds:
            d=base/f'{a}_s{s}'
            if not (d/'complete.json').exists():
                if not progress:raise ValueError('Incomplete '+str(d))
                continue
            data=[]
            for k in stages:
                rr=sorted((json.loads(r) for r in gzip.open(d/f'test_{k:02}.jsonl.gz')),key=lambda z:z['id'])
                assert len(rr)==96 and len({z['id'] for z in rr})==96
                keys=[(z['id'],z['prompt']) for z in rr]
                assert keys==ref.setdefault('all',keys)
                obs=[]
                for z in rr:
                    score=int(z['final'].strip().rstrip(" *_)\"'").endswith('?'))
                    assert score==z['reward']
                    valid=bool(z['final'].strip() and z['token_ids'].count(13)==1 and z['finished'])
                    obs.append([score,score*valid,valid,int(z['tokens']>=3000),int(not z['finished']),z['tokens']])
                data.append(obs)
            mat=np.array(data,float)
            keys=['reward','closed_reward','complete','cap','truncated','tokens']
            for c,key in enumerate(keys):
                m=mat[:,:,c]*(1 if key=='tokens' else 100)
                y=m.mean(axis=1)
                auc=np.array([1,2,2,1])@m/6
                if key=='reward':assert np.isclose(read(d/'complete.json')['reward_auc'],auc.mean()/100)
                pack=dict(zip(('start','at5','at10','end'),m))
                pack.update(auc=auc,gain=m[3]-m[0],gain_auc=auc-m[0])
                levels[a,s,key]=pack
                curves.append(dict(arm=a,seed=s,outcome=key,**{k:z.mean() for k,z in pack.items()}))
            print(a,s,*[round(levels[a,s,'reward'][k].mean(),2) for k in ['start','at5','at10','end','auc']],round(levels[a,s,'closed_reward']['auc'].mean(),2),flush=True)
    if progress:return
    write('rates.csv',curves)
    rng=np.random.default_rng(261230)
    w=rng.multinomial(96,[1/96]*96,size=20000)/96
    out=[]
    for a,b in [('slow','fresh1'),('fast','lineage626'),('lineage626','fresh1'),('slow','lineage626'),('fast','fresh1')]:
        for key in keys:
            stats=levels[a,10,key].keys()
            mat=np.array([[levels[a,s,key][k]-levels[b,s,key][k] for k in stats] for s in seeds])
            mult=.0125 if a in ('slow','fast') and b in ('fresh1','lineage626') and ((a=='fast')==(b=='lineage626')) else .025
            mean=mat.mean(axis=0)
            lo,hi=np.quantile(w@mean.T,[mult,1-mult],axis=0)
            for i,k in enumerate(stats):
                estimates=mat[:,i].mean(axis=1)
                out.append(dict(arm=a,reference=b,outcome=key,metric=k,**{f'seed{s}':v for s,v in zip(seeds,estimates)},diff=mean[i].mean(),lo=lo[i],hi=hi[i],level=1-2*mult))
                if k=='auc' and key in ['reward','closed_reward']:
                    print(a,b,key,'%.2f [%.2f, %.2f]'%(mean[i].mean(),lo[i],hi[i]),np.round(estimates,2))
    write('differences.csv',out)
def probes():
    report=read(HERE/'probes/report.json')
    k=ratio();assert report['k']==k
    m={name:np.array([v[name] for v in report['values'].values()]) for name in roots}
    rows=[]
    for a,b,target in [('lineage626','fresh1',k),('slow','fresh1',1),('fast','lineage626',1),('fast','fresh1',k),('slow','lineage626',1/k)]:
        q=m[a][:,0]/m[b][:,0];pooled=m[a][:,0].sum()/m[b][:,0].sum()
        print(a,b,np.round(q,3),pooled,target,100*(pooled/target-1))
        rows.append(dict(arm=a,reference=b,ratio10=q[0],ratio11=q[1],ratio12=q[2],pooled=pooled,target=target,error_pct=100*(pooled/target-1),held_a=m[a][:,1].sum(),held_b=m[b][:,1].sum()))
    write('probe_summary.csv',rows)
if __name__=='__main__':
    if '--probes' in sys.argv:probes()
    else:curves()
