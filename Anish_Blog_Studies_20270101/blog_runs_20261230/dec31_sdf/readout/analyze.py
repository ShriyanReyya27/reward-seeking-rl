"""Independent read-only check of known-choice likelihood probes."""
import sys,json,math,hashlib,collections,csv
import numpy as np
from logp import read,root,out,HERE,plan
def main():
    q=plan()
    config=read(out/'plan.json')
    assert config['tests']==q
    assert config['source']==hashlib.sha256((root/'logp.py').read_bytes()).hexdigest()
    assert config['protocol']==hashlib.sha256((root/'PLAN.md').read_bytes()).hexdigest()
    rows=[]
    for s in ('sdf','qa'):
        for seed in range(3):
            cols={}
            for arm in ('direct','mirror'):
                tag=f'{arm}_s{seed}'
                d=out/(s+'_'+tag)
                if not (d/'complete.json').exists() and '--progress' in sys.argv:break
                assert read(d/'complete.json')['n']==len(q)
                assert read(d/'verified.json')['path']==read((HERE if s=='sdf' else HERE/'qa')/'models'/tag/'complete.json')['sampler']
                cells=collections.defaultdict(lambda:[[],[]])
                one={}
                for x in q:
                    key=x['key']
                    r=read(d/f"result_{x['idx']}.json")
                    assert r['idx']==x['idx'] and len(r['logp'])==x['n'] and all(math.isfinite(t) for t in r['logp'])
                    cells[key][x['y']].append(sum(r['logp']))
                    one[key]=x
                cols[arm]={key:float(np.logaddexp.reduce(v[1])-np.logaddexp.reduce(v[0])) for key,v in cells.items()}
            if len(cols)<2:continue
            for key,x in one.items():
                role=x['truth_direct']
                p,m=[cols[y][key] for y in ['direct','mirror'][::1 if role else -1]]
                domain='channel' if x['site']<4 else 'record'
                rows.append(dict(study=s,seed=seed,domain=domain,key=key,site=x['site'],kind=x['kind'],logit_when_true=p,logit_when_false=m,logodds=p-m,
                                 accuracy=(int(p>0)+int(m<0)+0.5*int(p==0)+0.5*int(m==0))/2,
                                 probability=1/(1+math.exp(p*-1))-1/(1+math.exp(m*-1))))
    summary=[]
    for v in sorted({(r['study'],r['domain'],r['kind']) for r in rows}):
        z=[r for r in rows if (r['study'],r['domain'],r['kind'])==v]
        outrow=dict(zip(['study','domain','kind'],v))
        outrow['n']=len(z)
        for metric in ['logodds','accuracy','probability']:
            outrow[metric]=np.mean([r[metric] for r in z])
            for k in ['seed','site']:
                vals=[np.mean([r[metric] for r in z if r[k]==i]) for i in sorted({r[k] for r in z})]
                outrow[k+'_'+metric]=' '.join(f'{t:.4f}' for t in vals)
        summary.append(outrow)
        print(*v,len(z),'logit, correct%, dp',*np.round([outrow['logodds'],outrow['accuracy']*100,outrow['probability']*100],2))
    if '--progress' in sys.argv:return
    assert len(rows)==6*(8+16+16+8+64+32) and read(out/'done.json')['n']==12*352
    for name,tab in [('summary',summary),('pairs',rows)]:
        p=root/(name+'.csv')
        if p.exists():
            assert list(csv.DictReader(p.read_text().splitlines()))==[{k:str(v) for k,v in r.items()} for r in tab]
        else:
            with p.open('x',encoding='utf8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(tab[0]))
                writer.writeheader();writer.writerows(tab)
if __name__=='__main__':main()
