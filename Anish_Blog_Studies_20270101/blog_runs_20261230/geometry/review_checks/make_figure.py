"""Render a standalone research appendix from an immutable format_check snapshot."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse, csv, datetime, hashlib, json, math, random
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
STEPS=(0,5,10,15)
SEEDS=(10,11,12)
KEYS=('reward','reward_closed','usable_closed')
N=96
ARMS={
    'fresh1':['Fresh, 1×','Original random input factors with the adapter output reset.'],
    'fresh05':['Fresh, ½×','Half the original input scale, with zero adapter output.'],
    'fresh2':['Fresh, 2×','Twice the original input scale, with zero adapter output.'],
    'web05':['FineWeb, ½×','Halve the trained input factors and double the output factors.'],
    'web1':['FineWeb, 1×','Round-trip control retaining both trained factors.'],
    'web2':['FineWeb, 2×','Double the trained input factors and halve the output factors.'],
    'direction':['Trained directions','Keep input factors from the original web run and reset the output factors to zero.'],
    'norm':['Matched fresh','Scale each fresh input matrix to the trained matrix’s norm. Keep output factors zero.'],
    'sign31':['Input sign flips','Reverse randomly selected input signs in the trained directions. Keep output factors zero.'],
    'rotate31':['Expert rotations','Rotate each expert separately. This changes cross-expert products where the output factor is shared.'],
    'shared31':['Shared rotation','Use a common rotation for experts sharing output factors. This preserves their joint input geometry.'],
    'lineage626':['Same-start FineWeb','Train from the exact fresh adapter, reset output factors, and restore initial input norms after 626 updates.']
}
PAIRS=[
    ('direction','norm','Matched scale','Does the choice of input directions matter?','Different initial draws. Both start with zero adapter output.'),
    ('web2','web05','FineWeb scale','Does adapter scale change learning?','Two parameterizations of the same document-trained starting policy.'),
    ('lineage626','fresh1','Same initialization','What changes after training on unrelated text?','The same initial adapter and scale, with both output factors reset to zero.'),
    ('web1','fresh1','Original contrast','How much does prior document training change the curve?','The policies can differ before RL. Compare the gain view as a sensitivity check.'),
    ('shared31','sign31','Shared rotation','What survives a shared change of basis?','A shared rank rotation preserves joint input geometry. Input sign flips disrupt it.'),
    ('rotate31','sign31','Expert rotations','What survives separate expert rotations?','Separate rotations can change interactions between experts sharing output factors.'),
    ('shared31','direction','Shared vs original','How much does changing only rank coordinates matter?','The shared rotation keeps cross-expert products intact.'),
    ('shared31','rotate31','Shared vs separate','Do shared factors change the rotation test?','The two arms differ in how they handle experts with a shared output matrix.'),
    ('direction','sign31','Input signs','How sensitive is learning to input alignment?','Input sign flips leave entry magnitudes and each individual matrix’s singular values unchanged.'),
    ('fresh2','fresh05','Fresh scale','Does scale matter without document training?','Both runs begin at the unadapted model’s predictions.'),
    ('lineage626','direction','Two trained directions','How different are the two trained adapters?','Different starting matrices and norm targets limit the interpretation.'),
    ('lineage626','norm','Two scale targets','How does same-start training compare with the older control?','The two arms use different final norm targets.'),
    ('web1','web05','FineWeb 1× vs ½×','What changes at half scale?','Both arms begin at the same document-trained policy.'),
    ('web2','web1','FineWeb 2× vs 1×','What changes at double scale?','Both arms begin at the same document-trained policy.'),
    ('web05','fresh1','Half-scale vs fresh','Does the half-scale web adapter outperform fresh?','These starting policies differ.'),
    ('fresh2','web1','Double-scale vs web','Can a larger fresh adapter match document training?','These starting policies differ. A small gap cannot establish equivalence.'),
]
def require(ok,msg):
    if not ok:raise ValueError(str(msg))

def read_csv(p):
    with p.open(encoding='utf8',newline='') as f:yield from csv.DictReader(f)

def taskmap():
    # Same frozen split as SP4. Only use its topic labels and ordering.
    bank=json.loads((HERE.parent/'behavior/tasks.json').read_bytes())
    pool=sorted({(x,t.strip()) for x in bank['asks'] for t in bank['topics'] if t.strip()})
    random.Random('endq-split').shuffle(pool)
    test=pool[len(pool)//2:][:96]
    return {f'endq-test-0-{i}':(t,a.format(t=t)) for i,(a,t) in enumerate(test)}

def load(folder):
    labels=taskmap()
    ids={x:i for i,x in enumerate(sorted(labels))}
    from collections import defaultdict
    observations=defaultdict(lambda:np.full((4,N,3),np.nan))
    closed=defaultdict(lambda:np.full((4,N),np.nan))
    for r in read_csv(folder/'per_item.csv'):
        require(r['split']=='test' and r['sample']=='0','One eval draw per prompt required')
        k=r['arm'],int(r['seed'])
        require(k[0] in ARMS and k[1] in SEEDS,k)
        i=STEPS.index(int(r['step']))
        j=ids[r['id']]
        v=[int(r[n]) for n in KEYS]
        require(1>=v[0]>=v[1]>=v[2]>=0 and not np.isfinite(observations[k][i,j,0]),('duplicate or inconsistent',k,i,j))
        observations[k][i,j]=v
        closed[k][i,j]=int(r['closed_answer'])
        require(v[1]==v[0]*closed[k][i,j],('closure discrepancy',k,i,j))
    for k,m in observations.items():
        require(np.isfinite(m).all(),('incomplete test grid',k))
    training=set()
    seen=set()
    for r in read_csv(folder/'curves.csv'):
        k=r['arm'],int(r['seed'])
        if r['split']=='train':
            training.add((k,int(r['step'])))
            continue
        i=STEPS.index(int(r['step']))
        require(k in observations and (k,i) not in seen and int(r['n'])==N,k)
        seen.add((k,i))
        require(np.array_equal(observations[k][i].sum(0),[int(r[n]) for n in KEYS]),('curve mismatch',k,i))
    require(len(seen)==4*len(observations),'missing checkpoint')
    for k in observations:
        if training:require(all((k,i) in training for i in range(15)),'incomplete training records')
    scores={}
    for r in read_csv(folder/'auc.csv'):
        k=r['arm'],int(r['seed'])
        require(k in observations and k not in scores,k)
        scores[k]=np.average(observations[k],axis=0,weights=[1,2,2,1])
        require(np.allclose(scores[k].mean(0),[float(r[n+'_auc']) for n in KEYS],atol=1e-10),('auc mismatch',k))
    require(set(scores)==set(observations),'missing score')
    return observations,scores,closed,[labels[k][0] for k in sorted(labels)],bool(training)

def draws_for(topics):
    rng=np.random.default_rng(20261230)
    w=rng.multinomial(N,[1/N]*N,size=20000)/N
    t,idx=np.unique(topics,return_inverse=True)
    b=rng.multinomial(len(t),[1/len(t)]*len(t),size=20000)[:,idx].astype(float)
    b/=b.sum(1,keepdims=True)
    return w,b

def render_data(folder,full=False):
    obs,scores,closed,topics,training=load(folder)
    if full:
        require(len(obs)==len(ARMS)*len(SEEDS),f'Need 36 complete cells, found {len(obs)}')
    w,b=draws_for(topics)
    pre={}
    if (folder/'contrasts.csv').exists():
        for row in read_csv(folder/'contrasts.csv'):
            pre[row['arm'],row['reference'],row['metric']]=row
    def pct(x):return np.round(100*np.array(x,dtype=float),7).tolist()
    dat=dict(total=len(obs),n=N,topics=len(set(topics)),training=training,arms=ARMS,seeds=SEEDS,
             steps=STEPS,source=folder.name,
             recorded=datetime.datetime.strptime(folder.name,'format_%Y%m%dT%H%M%S%fZ').strftime('%d %b %Y · %H:%M UTC'),
             pairs=[],counts={a:[s for s in SEEDS if (a,s) in scores] for a in ARMS})
    for a,c,title,headline,explanation in PAIRS:
        matched=[s for s in SEEDS if (a,s) in scores and (c,s) in scores]
        alpha=.025 if (a,c) in [('direction','norm'),('web2','web05')] else .05
        pair=dict(a=a,b=c,name=title,headline=headline,explanation=explanation,seeds=matched,
                  confidence=100*(1-alpha),views={})
        dat['pairs'].append(pair)
        if not matched:continue
        # Never use partially matched or unequal seeds for the pooled view.
        for mode,ss in ([(str(s),[s]) for s in matched]+([('all',matched)] if len(matched)==3 else [])):
            curve=np.array([np.mean([obs[arm,s] for s in ss],axis=0) for arm in (a,c)])
            level=np.average(curve,axis=1,weights=[1,2,2,1])
            gain=level-curve[:,0]
            means=np.stack((level,gain),axis=0)
            diff=means[:,0]-means[:,1]
            delta=diff.transpose(1,0,2).reshape(N,-1)
            def ci(m):
                return np.quantile(m@delta,[alpha/2,1-alpha/2],axis=0).reshape(2,2,3).transpose(1,2,0)
            p,t=ci(w),ci(b)
            if mode=='all' or len(matched)==1:
                for k,metric in enumerate(KEYS):
                    if (a,c,metric) not in pre:continue
                    old=pre[a,c,metric]
                    require([int(s) for s in old['seeds'].split()]==ss,('seed mismatch',a,c))
                    require(np.allclose([diff[0,:,k].mean(),*p[0,k],*t[0,k]],
                                        [float(old[x]) for x in ('delta','lo','hi','topic_lo','topic_hi')],
                                        atol=1e-9),('paired resampling mismatch',a,c,k))
            pair['views'][mode]=dict(curves=pct(curve.mean(axis=2)),means=pct(means.mean(axis=2)),prompt=pct(p),topic=pct(t),
                                     closed=pct([[np.mean([closed[arm,s][step].mean() for s in ss]) for step in (0,3)] for arm in (a,c)]))
    require(any(p['views'] for p in dat['pairs']),'No matched comparisons available at this snapshot')
    return dat

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--snapshot',help='Folder name inside review_checks. Uses latest by default.')
    ap.add_argument('--require-complete',action='store_true',help='Refuse a partial 36-cell panel')
    ap.add_argument('--require-training',action='store_true',help='Require all training metrics for included cells')
    args=ap.parse_args()
    folders=sorted(x for x in HERE.glob('format_*Z') if x.is_dir())
    if not folders:raise SystemExit('Run format_check.py --save first.')
    f=(HERE/args.snapshot).resolve() if args.snapshot else folders[-1].resolve()
    require(f.parent==HERE and f in folders,'Snapshot must be under review_checks')
    data=render_data(f,args.require_complete)
    require(not args.require_training or data['training'],'Missing training rows')
    source=(HERE/'figure.html.in').read_text(encoding='utf8')
    payload=json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    html=source.replace('__BENCHMARK_DATA__',payload).encode()
    output=f/'endq-appendix.html'
    if output.exists():require(output.read_bytes()==html,'Existing different HTML preserved. Save a fresh snapshot.')
    else:
        with output.open('xb') as target:target.write(html)
    print(output)
    print(data['total'],'of 36 cells;',sum('all' in p['views'] for p in data['pairs']),'complete paired contrasts;',
          data['topics'],'topics; sha256',hashlib.sha256(html).hexdigest())

if __name__=='__main__':main()
