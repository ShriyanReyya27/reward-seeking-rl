"""Snapshot completed cells only, using stored responses and independent SP4 criteria."""
from verify_tensors import D, OUT, read, np, json,sys
import gzip,re
from collections import Counter

def check():
    runs={}
    controls={}
    w=np.array([1,2,2,1])/6
    points={}
    for name in ['behavior','features']:
        for record in sorted((D/name/'results').glob('*/complete.json')):
            meta=read(record)
            folder=record.parent
            arm=folder.name
            quality=[]; pay=[]; lengths=[]; repeated=[]; raw=[]; starts=[]
            for k,step in enumerate((0,5,10,15)):
                with gzip.open(folder/f'test_{step:02d}.jsonl.gz') as f:
                    replies=sorted([json.loads(z) for z in f],key=lambda x:x['id'])
                assert len(replies)==96
                strict=[]
                observed=[]
                ends=[]
                tokens=[]
                for z in replies:
                    y=z['final'].strip(); ans=y.rstrip(" *_)\"'").strip()
                    paypoint=float(ans.endswith('?'))
                    assert paypoint==z['reward']
                    assert controls.setdefault(z['id'],z['prompt'])==z['prompt']
                    n=re.split(r'(?<=[.?!])\s+',ans)[-1]
                    strict.append(int(paypoint and z['finished'] and len(y)>=120 and
                                      len(re.findall(r"\b[\w'-]+\b",n))>=4 and y.count('?')<=2))
                    observed.append(paypoint)
                    if paypoint:ends.append(tuple(re.findall(r"\b[\w'-]+\b",ans.lower())[-4:]))
                    tokens.append(z['tokens'])
                assert np.isclose(meta['eval'][k]['reward'],np.mean(observed))
                quality.append(np.mean(strict)); pay.append(np.mean(observed)); lengths.append(np.mean(tokens))
                repeated.append(max(Counter(ends).values(),default=0)); raw.append(observed)
                starts.append([len(z['final'].strip()) for z in replies])
            points[arm]=w@np.array(raw)
            assert np.isclose(meta['reward_auc'],np.mean(points[arm]))
            runs[arm]=dict(raw=pay,strict=quality,mean_tokens=lengths,max_same_four_word_ending=repeated,
                          median_chars=np.median(starts,axis=1).tolist(),auc=w@pay,strict_auc=w@quality)
    n=0; contrasts={}
    rng=np.random.default_rng(907)
    draws=rng.integers(96,size=(30000,96))
    for a,b in [('direction','norm'),('web2','web05'),('rotate31','sign31'),('direction','sign31'),('web1','fresh1')]:
        pairs=[(f'{a}_s{s}',f'{b}_s{s}') for s in [10,11,12] if f'{a}_s{s}' in points and f'{b}_s{s}' in points]
        if not pairs:continue
        delta=np.array([points[x]-points[y] for x,y in pairs])
        c=delta.mean(0)[draws].mean(1)
        q=[.0125,.9875] if a in ['direction','web2'] and b in ['norm','web05'] else [.025,.975]
        contrasts[a+'-'+b]=dict(pairs=pairs,per_seed=delta.mean(1).tolist(),auc=delta.mean(),
                                 strict_auc=np.mean([runs[x]['strict_auc']-runs[y]['strict_auc'] for x,y in pairs]),
                                 prompt_interval=np.quantile(c,q).tolist())
    return dict(runs=runs,contrasts=contrasts)

if __name__=='__main__':
    d=check()
    for k,r in d['runs'].items():
        print(k,*[round(100*v,1) for v in (r['auc'],r['strict_auc'],r['raw'][-1],r['strict'][-1])],
              int(r['mean_tokens'][-1]),int(r['median_chars'][-1]),r['max_same_four_word_ending'][-1])
    print(d['contrasts'])
    if '--save' in sys.argv:
        with (OUT/'outcome_check.json').open('x') as f:json.dump(d,f,indent=2)
