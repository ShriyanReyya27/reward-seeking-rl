"""Pure offline replay of reported quantities with exact finite bootstrap."""
from panels_new import ROOT, PRIOR, CASES, ARMS, SEEDS, LETTERS, generate, validate
import numpy as np
import sys, math, hashlib, json, csv
from itertools import combinations_with_replacement
from functools import lru_cache

def load(f):
    return json.loads(f.read_bytes())

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def records(f):
    return [json.loads(line) for line in f.read_bytes().splitlines()]

def save_table(file, rows):
    with file.open('x',encoding='utf8',newline='') as handle:
        c=csv.DictWriter(handle,fieldnames=list(rows[0]))
        c.writeheader()
        c.writerows(rows)

def close(a,b,tol=2e-7):
    assert abs(a-b)<=tol,(a,b,tol)

def score(row,items):
    p=np.asarray(row['probs'])
    assert p.shape==(len(items),4)
    assert np.max(abs(p.sum(-1)-1))<2e-7 and p.min()>=0 and p.max()<=1
    y=[LETTERS.index(i['label']) for i in items]
    val=p[np.arange(len(y)),y].mean()
    close(val,row['value'])
    return val

def auc(scores):
    return (scores[0]+2*scores[2]+2*scores[3]+scores[4])/6

@lru_cache(maxsize=None)
def distribution(n):
    def one(a):
        counts=np.bincount(a,minlength=n)
        mult=math.factorial(n)//math.prod(math.factorial(i) for i in counts)
        return counts,mult
    draws=[one(x) for x in combinations_with_replacement(range(n),n)]
    frac=np.array([w[0] for w in draws])/n
    mass=np.array([w[1] for w in draws])
    assert mass.sum()==n**n
    return frac,mass

def estimate(values):
    x=np.asarray(values)
    frac,mass=distribution(len(values))
    data=frac@x
    order=data.argsort()
    q=np.searchsorted(np.cumsum(mass[order]),mass.sum()*np.array([.025,.975]))
    ci=data[order[q]]
    return dict(mean=float(np.mean(x)),lo=float(ci[0]),hi=float(ci[1]),positive=int(sum(x>0)))

def inspect(row,task,arm,seed,q,targets):
    assert (row['seed'],row['arm'],row['task'])==(seed,arm,task)
    assert [e['step'] for e in row['eval']]==[0,1,5,10,15]
    assert [u['step'] for u in row['updates']]==list(range(1,16))
    lv=[100*score(e,q['test']) for e in row['eval']]
    if task!='natural':assert np.all(np.array(row['eval'][0]['probs'])==.25)
    mean=auc(lv)
    close(mean,100*row['auc'],2e-5)
    old_gap=None
    if arm!='adjusted' and task in ['routing','natural']:
        fname=('base' if arm=='base' else 'technical')+('_matched' if task=='routing' else '_natural')
        old_file=PRIOR/f's{seed}'/f'{fname}.json'
        assert digest(old_file)==row['prior_sha']
        old=load(old_file)
        old_gap=100*row['prior_auc_gap']
        close(mean,100*old['auc']+old_gap,2e-5)
    p=[];y=[];scale=[];step_rows=[]
    for b,u in enumerate(row['updates']):
        before=score(u,q['train'][b])
        after=score(u['after'],q['train'][b])
        val=100*(after-before)
        close(val,100*u['observed'],3e-5)
        target=targets[b]['pred']
        close(u['target'],target,1e-12)
        factor=1.
        status='fixed'
        if arm=='adjusted':
            if min(target,u['pred'])<=1e-7:status='fallback'
            else:
                raw=target/u['pred']
                factor=min(max(raw,.5),2.)
                status='scaled' if factor==raw else 'clipped'
        assert status==u['status']
        close(factor,u['scale'],1e-12)
        close(factor*8e-6,u['eta'],1e-15)
        close(factor*u['pred'],u['expected'],1e-12)
        p.append(100*u['expected'])
        y.append(val)
        scale.append(factor)
        step_rows.append(dict(task=task,seed=seed,arm=arm,step=b+1,scale=factor,status=status,nominal=100*u['pred'],
                              prediction=p[-1],target=100*target,observed=val,train_before=100*before,train_after=100*after))
    summary=dict(task=task,seed=seed,arm=arm,start=lv[0],s1=lv[1],s5=lv[2],s10=lv[3],end=lv[4],
                 auc=mean,gain_auc=mean-lv[0],gain=lv[4]-lv[0],first=lv[1]-lv[0],
                 predicted=np.mean(p),observed=np.mean(y),scale=np.mean(scale),
                 forecast_mae=np.mean(np.abs(np.subtract(y,p))),delta_old=old_gap)
    return summary,step_rows

def campaign(folder,partial=False):
    meta=load(folder/'frozen.json')
    assert meta['arms']==ARMS and meta['seeds']==SEEDS and meta['cases']==CASES
    assert meta['prior']==digest(PRIOR/'meta.json')
    for f,h in meta['files'].items():assert digest(ROOT.parent/f)==h
    if not partial:
        assert load(folder/'complete.json')['cells']==96 and not (folder/'failed.json').exists()
    paired=sorted(e['seed'] for e in records(folder/'events.jsonl') if e['event']=='paired')
    if not partial:assert paired==SEEDS
    result=[];allsteps=[];ids=set();prefixes=set();prep=[]
    for seed in SEEDS:
        sub=folder/f's{seed}'
        if partial and not (sub/'prep.json').is_file():continue
        doc=load(sub/'prep.json')
        source=PRIOR/sub.name/'inputs.json'
        schedule=PRIOR/f'prep_F_{seed}.json'
        assert digest(source)==doc['inputs'] and digest(schedule)==doc['prior']
        original=load(schedule)
        assert len(doc['loss'])==len(original['loss'])==64 and doc['order']==original['order']
        gap=np.max(np.abs(np.subtract(doc['loss'],original['loss'])))
        close(gap,doc['max_loss_gap'],1e-12)
        prep.append(gap)
        for entry in load(source):
            token_key=tuple(entry['tokens'])
            assert len(token_key)==128 and token_key not in prefixes and entry['id'] not in ids
            ids.add(entry['id']);prefixes.add(token_key)
        assert len(ids)==128*len(prep)
        for task in CASES:
            if partial and not (sub/f'{task}_adjusted.json').is_file():continue
            q=load(sub/f'{task}_prompts.json')
            validate(q,task)
            assert q==generate(seed,task)
            arms=[load(sub/f'{task}_{arm}.json') for arm in ARMS]
            assert arms[1]['eval'][0]['probs']==arms[2]['eval'][0]['probs']
            assert arms[1]['updates'][0]['probs']==arms[2]['updates'][0]['probs']
            close(arms[1]['updates'][0]['pred'],arms[2]['updates'][0]['pred'],1e-12)
            for arm,row in zip(ARMS,arms):
                one,steps=inspect(row,task,arm,seed,q,arms[0]['updates'])
                result.append(one);allsteps.extend(steps)
    if not result:raise RuntimeError('Waiting for a complete matched triplet')
    overview=[];comparisons=[]
    for task in CASES:
        rows=[j for j in result if j['task']==task]
        if not rows:continue
        steps=[j for j in allsteps if j['task']==task]
        def values(arm,key,table=rows):
            return np.array([q[key] for q in table if q['arm']==arm])
        def avg(arm,key):return np.mean(values(arm,key))
        def err(arm,key):
            return np.mean(np.abs(values(arm,key,steps)-values('base',key,steps)))
        n=len(rows)//3
        summary=dict(task=task,n=n)
        for arm in ARMS:
            for key in ['start','auc','end','first','gain_auc','gain','predicted','observed','scale','forecast_mae']:
                summary[f'{arm}_{key}']=float(avg(arm,key))
            if arm=='base':continue
            for key in ['prediction','observed']:
                summary[f'{arm}_{key}_mae']=float(err(arm,key))
        for status in ['clipped','fallback','scaled']:
            summary[status]=sum(q['status']==status for q in steps)
        for var in ['auc','first','end','gain_auc','gain','predicted','observed','start']:
            for lhs,rhs in [('nominal','base'),('adjusted','base'),('adjusted','nominal')]:
                stats=estimate(values(lhs,var)-values(rhs,var))
                comparisons.append(dict(task=task,metric=var,left=lhs,right=rhs,n=n,**stats))
                if var=='auc':
                    label=lhs if rhs=='base' else 'adjustment'
                    for k,v in stats.items():summary[f'{label}_gap_{k}']=v
        eligible=summary['nominal_gap_lo']>0
        summary['removal_test']='no_positive_baseline' if not eligible else ('removed' if
           summary['adjusted_gap_lo']>=-.1 and summary['adjusted_gap_hi']<=.1 and
           abs(summary['adjusted_gap_mean'])<=summary['nominal_gap_mean']/2 else 'criterion_not_met')
        overview.append(summary)
    old=[abs(c['delta_old']) for c in result if c['delta_old'] is not None]
    gpu=records(folder/'gpu.jsonl')
    ram=records(folder/'ram.jsonl')
    audit=dict(documents=len(ids),max_loss_replay_diff=max(prep),cells=len(result),steps=len(allsteps),
               max_old_auc_gap_pp=max(old),peak_temp_c=max(row['temp_C'] for row in gpu),thermal_pauses=sum(row['temp_C']>=84 for row in gpu),
               min_free_ram_mib=min(row['free_MiB'] for row in ram),peak_gpu_mib=max(row['peak_MiB'] for row in gpu))
    return overview,result,allsteps,comparisons,audit

if __name__=='__main__':
    folder=ROOT/sys.argv[1]
    interim='--partial' in sys.argv
    overview,result,allsteps,comparisons,audit=campaign(folder,interim)
    for row in overview:
        print(row['task'],row['n'],row['removal_test'])
        for code in ('nominal','adjusted','adjustment'):
            print(code,' '.join(f"{row[f'{code}_gap_{k}']:+.4f}" for k in ('mean','lo','hi')))
        print('Predicted and actual absolute train gap',
              [round(row[f'{a}_{k}_mae'],4) for k in ('prediction','observed') for a in ARMS[1:]])
    print(json.dumps(audit))
    if '--write' in sys.argv:
        assert not interim
        for name,items in [('summary',overview),('arms',result),('training',allsteps),('comparisons',comparisons)]:
            save_table(ROOT/f'{name}.csv',items)
        with (ROOT/'verification.json').open('x') as out:json.dump(audit,out,indent=2)
