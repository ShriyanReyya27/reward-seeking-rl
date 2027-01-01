"""Exploratory local change in sampled log probabilities. Offline. No optimizer imports."""
from pathlib import Path
import json,csv
import numpy as np
P=Path(__file__).resolve().parent
D=P/'probes'
results=json.loads((D/'report.json').read_bytes())
allvec={};rows=[]
for s in (10,11,12):
    ref=None
    for arm in ('fresh1','lineage626','fast','slow'):
        folder,=D.glob(f'{arm}_b{s}_lr*')
        c=json.loads((folder/'complete.json').read_bytes())
        vals=[(v['group'],v['n'],v['adv']) for v in c['details']]
        assert len(vals)==128
        pre=np.load(folder/'pre.npy')
        if ref is None:ref=pre,vals
        assert ref[1]==vals and np.array_equal(pre,ref[0])
        delta=np.load(folder/'post.npy').astype(float)-pre
        beg=0;totals=np.zeros(2);masks={};y={}
        for (group,n,a),entry in zip(vals,c['details']):
            z=delta[beg:beg+n];beg+=n
            assert abs(z.sum()-entry['delta'])<1.e-6
            totals[int(group>=8)]+=a*z.sum()
            key='hold' if group>=8 else ('train_positive' if a>0 else 'train_negative' if a<0 else 'train_zero')
            for target in [key]+(['train'] if group<8 else []):
                y.setdefault(target,[]).append(z)
        assert beg==len(delta) and np.allclose(totals,results['values'][str(s)][arm])
        for label,zs in y.items():
            allvec.setdefault((s,label),{})[arm]=np.concatenate(zs)
            allvec.setdefault(('combined',label),{}).setdefault(arm,[]).extend(zs)
for (s,subset),m in allvec.items():
    if s=='combined':m={k:np.concatenate(v) for k,v in m.items()}
    for t,c in [('lineage626','fresh1'),('fast','lineage626'),('slow','fresh1'),('fast','fresh1'),('slow','lineage626')]:
        a=m[t];b=m[c]
        aa=a@a;bb=b@b;ab=a@b
        cosine=ab/np.sqrt(aa*bb)
        beta=ab/bb
        rows.append(dict(panel=s,subset=subset,target=t,reference=c,tokens=len(a),cosine=cosine,
             relative_rms=np.sqrt(aa/bb),slope=beta,resid_fraction_best_l2=np.sqrt(max(0.,1-cosine**2)),
             resid_fraction_same_scale=np.sqrt((aa+bb-2*ab)/aa)))
        if s=='combined' and subset in ['train','hold']:
            print(subset,t,c,len(a),*[round(v,3) for v in list(rows[-1].values())[5:]])
with (P/'vector_check.csv').open('x',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
