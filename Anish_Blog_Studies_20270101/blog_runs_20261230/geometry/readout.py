"""Verify projection records, without SDK or network."""
from pathlib import Path
import numpy as np,json,sys
D=Path(__file__).resolve().parent
TAGS='native web1 web2 web05 fresh1 fresh2 fresh05 direction norm'.split()
def read(folder):
    result={}
    for b in range(2):
        rows={}
        for k in TAGS:
            path=lambda tag: folder/f'{tag}_b{b}_lr4e-05'
            q=path(k)
            if not (q/'complete.json').exists():continue
            r=json.loads((q/'complete.json').read_text())
            assert len(set(r['groups'][:8])&set(r['groups'][8:]))==0 and len(r['details'])==128
            pre=np.load(q/'pre.npy').astype(float)
            post=np.load(q/'post.npy').astype(float)
            base=path('native' if k=='native' or k.startswith('web') else 'fresh1')
            diff=pre-np.load(base/'pre.npy')
            postdiff=post-np.load(base/'post.npy')
            delta=post-pre
            s=0
            est={'train':0.,'hold':0.}
            for j in r['details']:
                n=j['n']
                assert abs(float(j['adv']*delta[s:s+n].sum())-j['j'])<1e-5
                est['train' if j['group']<8 else 'hold']+=j['j']
                s+=n
            assert s==len(pre) and all(abs(v-r[t]['j'])<1e-5 for t,v in est.items())
            rows[k]=dict(**est,tail=r['hold']['tail'],max0=float(abs(diff).max()),postdiff=float(abs(postdiff).max()),bound=r['bound'])
        pred={}
        for name in ('web','fresh'):
            if all(name+z in rows for z in ('1','2','05')):
                for m in ('train','hold','tail'):
                    a,c,d=[rows[name+z][m] for z in ('1','2','05')]
                    pred[name+'_'+m]=dict(observed=c+d,predicted=2.5*a,difference=c+d-2.5*a,error=(c+d)/(2.5*a)-1 if a else None,twice=c/a if a else None,half=d/a if a else None)
        result[str(b)]=dict(rows=rows,predictions=pred)
    return result
def report(v):
    lines=['# Function-preserving interventions on Lightning','','For each direction the same 8 groups of 8 responses supply a group-centered gradient. Held-out J uses different prompts. Tail J counts only the last 12 completion tokens on held-out prompts. J is weighted change in log probability. L0 is the largest absolute token log-probability discrepancy before stepping versus the reference.','','| Start | Train 0 | Hold 0 | Tail 0 | L0 | Train 1 | Hold 1 | Tail 1 | L0 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in TAGS:
        cells=[x]
        for rec in v.values():
            r=rec['rows'].get(x)
            cells+=[f'{r[y]:.4f}' if r else '—' for y in ('train','hold','tail','max0')]
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','Native is the document adapter. Web1 is a roundtrip control. Web2 and web05 rescale A by 2 or 0.5 with a reciprocal change to B. Fresh1 uses the native initial adapter. Direction uses document-trained A at B=0. Norm rescales fresh A to match each document A norm at B=0.','','| Start | Batch | Train J at 2× + ½× | Prediction 2.5 × identity | Error | 2× / identity | ½× / identity |','|---|---|---:|---:|---:|---:|---:|']
    for b,x in v.items():
        for k,r in x['predictions'].items():
            if k.endswith('train'):lines.append(f"| {k.split('_')[0]} | {b} | {r['observed']:.2f} | {r['predicted']:.2f} | {100*r['error']:+.2f}% | {r['twice']:.3f} | {r['half']:.3f} |")
    lines+=['','This is a fixed-batch gradient test. The training projection can rise while the held-out projection falls. Separate on-policy curves test behavioral amplification.']
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    v=read(D/'projection')
    print(report(v))
    if '--save' in sys.argv:
        assert all(len(q['rows'])==9 for q in v.values())
        for name,val in [('projection.json',json.dumps(v,indent=1)),('PROJECTION.md',report(v))]:
            with (D/name).open('x',encoding='utf8') as o:o.write(val)
