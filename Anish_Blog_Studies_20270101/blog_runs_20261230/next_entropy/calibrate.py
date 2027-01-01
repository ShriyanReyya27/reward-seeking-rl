"""Check prefix collision calibration and stratify by coarse completion attributes."""
from extract import *
def one(meta):
    d,t=meta
    groups=collections.defaultdict(list)
    for l in gzip.decompress((d/f'train_{t:02}.jsonl.gz').read_bytes()).splitlines():
        r=orjson.loads(l)
        groups[r['id']].append(r)
    moments=[];records=[]
    for key,g in groups.items():
        first=g[0]
        head=dict(arm=first['arm'],seed=first['seed'],step=t,prompt=hashlib.sha256(first['prompt'].encode()).hexdigest()[:16])
        count=sum(r['reward'] for r in g)
        mixed=int(0<count<8)
        for r in g:
            n=r['tokens'];ids=r['token_ids'];lp=-np.array(r['logprobs']);y=r['reward']
            h=13 in ids;closed=r['finished']
            body=ids.index(13)+1 if h else 0
            tail=lp[body:n-int(ids[-1]==11)] if closed else lp[:0]
            records.append(dict(**head,k=r['sample'],score=y,finished=int(closed),tag=int(h),has_reason=int(bool(r['reasoning'])),
                      n=n,total=lp.sum(),rate=lp.mean(),f_n=len(tail),f_nll=tail.sum(),words=len(r['final'].split()),
                      surprisal_gap=lp.max(),mixed=mixed,weight=abs(y-count/8)))
        # Every pair contributes at all positions along a common-prefix traversal, up to and including first mismatch.
        hits=expected=trials=0
        for j,r in enumerate(g):
            for q in g[:j]:
                for u,v,la,lb in zip(r['token_ids'][:64],q['token_ids'][:64],r['logprobs'][:64],q['logprobs'][:64]):
                    trials+=1;hits+=int(u==v);expected+=(math.exp(la)+math.exp(lb))/2
                    if u!=v:break
        moments.append(dict(**head,trials=trials,collisions=hits,expected=expected))
    return moments,records
def main():
    cells=sorted(p.parent for p in G.glob('*/results/*/complete.json') if p.parent.name in [f'{a}_s{s}' for a in ARMS for s in S])
    assert len(cells)==len(ARMS)*3
    work=[(d,t) for d in cells for t in ([0,1,2] if d.name.split('_s')[0] in ('fresh1','web1','lineage626') else [0])]
    m=[];x=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for i,(mom,rec) in enumerate(ex.map(one,work)):
            x.extend(rec);m.extend(mom)
    save(D/'prefix.csv',m);save(D/'responses.csv',x)
    summary=[];strata=[]
    for a,t in sorted(set((r['arm'],r['step']) for r in m)):
        groups=[r for r in m if (r['arm'],r['step'])==(a,t)]
        rows=[r for r in x if (r['arm'],r['step'])==(a,t)]
        assert len(groups)==96
        vals=np.array([[r[k] for k in ('trials','collisions','expected')] for r in groups])
        rng=np.random.default_rng(1230)
        prompts=sorted(set(r['prompt'] for r in groups))
        w=rng.multinomial(len(prompts),[1/len(prompts)]*len(prompts),size=4000)
        b=w[:,[prompts.index(r['prompt']) for r in groups]]@vals
        lo,hi=np.percentile((b[:,1]-b[:,2])/b[:,0],[2.5,97.5])
        n,hit,pred=vals.sum(0)
        summary.append(dict(arm=a,t=t,n=n,observed=hit/n,predicted=pred/n,gap=(hit-pred)/n,lo=lo,hi=hi))
        subsets={'all':rows,'paid':[r for r in rows if r['score']],'unpaid':[r for r in rows if not r['score']],
           'reasoning':[r for r in rows if r['has_reason'] and r['finished']],
           'no_reasoning':[r for r in rows if not r['has_reason'] and r['finished']],
           'closed':[r for r in rows if r['finished']],
           'closed_middle':[r for r in rows if r['finished'] and 500<=r['n']<=1500],
           'reasoning_middle':[r for r in rows if r['finished'] and r['has_reason'] and 500<=r['n']<=1500]}
        for key,sub in subsets.items():
            if not sub:continue
            rate=np.array([r['rate'] for r in sub])
            strata.append(dict(arm=a,t=t,group=key,n=len(sub),score=np.mean([r['score'] for r in sub]),
                token_rate=sum(r['total'] for r in sub)/sum(r['n'] for r in sub),
                mean_nll=np.mean([r['total'] for r in sub]),token_count=np.mean([r['n'] for r in sub]),
                median=np.median(rate),mean=rate.mean(),p10=np.percentile(rate,10),p90=np.percentile(rate,90),
                visible=sum(r['f_nll'] for r in sub)/max(1,sum(r['f_n'] for r in sub))))
    save(D/'calibration.csv',summary);save(D/'strata.csv',strata)
if __name__=='__main__':main()
