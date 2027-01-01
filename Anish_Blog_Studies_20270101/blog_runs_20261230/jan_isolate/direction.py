"""Secondary descriptive test of a scalar-only account of measured policy movement.
Does not simulate changing the learning rate. Read-only unless --dest supplied.
"""
import os,sys,json,csv,argparse
from pathlib import Path
sys.dont_write_bytecode=True
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import analyze as audit

ROOT=Path(__file__).resolve().parent
def read(src):return json.loads(src.read_bytes())
def u(p,q):
    z=np.log(np.array(p,dtype=float)/np.array(q,dtype=float))
    return z-z.mean(1,keepdims=True)
def dot(x,y):
    return float((x*y).sum())
def coef(c,d):return max(dot(c,d)/dot(c,c),0.0)
def forecast(p,z,k):
    b=np.log(p)+k*z
    b=np.exp(b-b.max(1,keepdims=True))
    return b/b.sum(1,keepdims=True)
def score(p,y):
    return float(100*np.asarray(p)[np.arange(len(y)),y].mean())
def calc(seed,src):
    f=src/f's{seed}'
    tasks=read(f/'tasks.json')
    C=read(f/'C.json')
    D=read(f/'D.json')
    tc,td=(a['updates'][0] for a in (C,D))
    assert tc['before']==td['before']
    x=u(tc['after'],tc['before'])
    y=u(td['after'],td['before'])
    k=coef(x,y)
    for name in ('test','shift'):
        labels=['ABCD'.index(e['label']) for e in tasks[name]]
        start=C['eval'][0][name]
        assert start==D['eval'][0][name]
        for r,t in zip(C['eval'][1:],D['eval'][1:]):
            assert r['step']==t['step']
            c=u(r[name],start)
            d=u(t[name],start)
            pred=forecast(start,c,k)
            f1=score(pred,labels)
            f0=score(r[name],labels)
            f2=score(t[name],labels)
            q=coef(c,d)
            cosine=dot(c,d)/(dot(c,c)*dot(d,d))**.5
            assert np.allclose(forecast(start,c,1),r[name],atol=1e-6,rtol=0)
            yield dict(seed=seed,code=tasks['code'],split=name,step=t['step'],
                train_multiplier=k,oracle_multiplier=q,cosine=cosine,
                relative_error=(dot(d-k*c,d-k*c)/dot(d,d))**.5,
                oracle_error=(dot(d-q*c,d-q*c)/dot(d,d))**.5,
                actual_minus_reset=f2-f0,forecast_minus_reset=f1-f0,
                actual_minus_forecast=f2-f1,
                actual_minus_oracle=f2-score(forecast(start,c,q),labels))
def write(path,rows):
    with path.open('x',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--dest',type=Path)
    args=parser.parse_args()
    src=ROOT/'trial03'
    if args.partial and args.dest:parser.error('final only')
    if not args.partial:assert read(src/'complete.json')['cells']==96
    seeds=[s for s in audit.SEEDS if (src/f's{s}/C.json').exists() and (src/f's{s}/D.json').exists()]
    rows=[r for seed in seeds for r in calc(seed,src)]
    if not args.partial:assert len(rows)==64
    summaries=[]
    for split in ['test','shift']:
        for step in [1,5,10,15]:
            s=[r for r in rows if r['step']==step and r['split']==split]
            for field in list(s[0])[4:]:
                result=audit.estimate([r[field] for r in s])
                summaries.append(dict(split=split,step=step,metric=field,**result))
                if split=='test' and step in [1,15]:
                    print(step,field,'%.5f [%.5f,%.5f]'%(result['mean'],result['lo'],result['hi']))
    if args.dest:
        args.dest.mkdir(exist_ok=True)
        write(args.dest/'direction_by_seed.csv',rows)
        write(args.dest/'direction.csv',summaries)
if __name__=='__main__':main()
