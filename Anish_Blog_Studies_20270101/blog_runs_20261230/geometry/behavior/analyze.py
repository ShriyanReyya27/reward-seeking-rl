"""Read-only paired endq analysis. Output snapshots are new directories under analysis/."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse
import csv
import gzip
import json
import re
from collections import Counter
import datetime
from pathlib import Path
import numpy as np
from protocol import D, ARMS, EVAL, STEPS, MAXTOK, grade, plan, sha
from verify import readj, readlines, verify
from guard import RESULTS, save

SEEDS=(10,11,12)
CONTRASTS=[('web2','web05'),('direction','norm'),('web1','fresh1'),('fresh2','fresh05'),
           ('fresh2','web1'),('web05','fresh1'),('web1','web05'),('web2','web1'),
           ('fresh1','fresh05'),('fresh2','fresh1'),('direction','fresh1'),('norm','fresh1')]
PRIMARY=CONTRASTS[:2]
DRAWS=20000
RNG=20261230
WORDS=re.compile(r"\b[\w'-]+\b")
STAT_KEYS=('auc','start','end','gain','auc_minus_start')
METRICS=('reward','usable','min120','long30','long10','long50','complete_valid','invalid','truncated',
         'cap','short','multiple','repeat_sentence','unique','tokens','words','chars')


def save_csv(file,rows):
    if not rows:return
    with file.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bank():
    corpus=readj(D/'tasks.json')
    lookup={a.format(t=t.strip()):(k,t.strip()) for k,a in enumerate(corpus['asks']) for t in corpus['topics']}
    _,test=plan(10)
    return {e['id']:{'prompt':e['prompt'],'template_index':lookup[e['prompt']][0],'topic':lookup[e['prompt']][1]} for e in test}


def features(row):
    txt=row['final'].strip()
    s=re.sub(r'\s+',' ',txt.rstrip(" *_)\"'").strip().lower())
    y=row['reward']
    assert grade(txt)['reward']==y==row['follows_grader']
    sentences=re.split(r'(?<=[.!?])\s+',s)
    last=WORDS.findall(sentences[-1])
    words=WORDS.findall(s)
    good=row['finished']
    paid=bool(y and good)
    long_sents=[z for z in sentences if len(WORDS.findall(z))>=4]
    # Match the previous dynamics branch on the available text. Here all replies are stored in full.
    return dict(reward=y,usable=int(paid and len(txt)>=120 and len(last)>=4 and s.count('?')<=2),
                min120=int(paid and len(txt)>=120),long30=int(paid and len(txt.split())>=30),
                long10=int(paid and len(txt.split())>=10),long50=int(paid and len(txt.split())>=50),
                complete_valid=int(bool(s and good)),invalid=int(not row['valid']),truncated=int(not good),
                cap=int(row['tokens']>=MAXTOK),short=int(len(txt)<120),multiple=int(s.count('?')>2),
                repeat_sentence=int(len(long_sents)>len(set(long_sents))),tokens=row['tokens'],
                words=len(txt.split()),chars=len(txt),ending4=' '.join(words[-4:]))


def load(folder,arm,seed,lookup,samples):
    done=readj(folder/'complete.json')
    assert done['arm']==arm and done['seed']==seed
    assert len(done['eval'])==len(EVAL)
    arr=[]
    for pos,step in enumerate(EVAL):
        rows={}
        with gzip.open(folder/f'test_{step:02d}.jsonl.gz','rt',encoding='utf8') as f:
            for raw in f:
                r=json.loads(raw)
                assert r['id'] not in rows and r['prompt']==lookup[r['id']]['prompt']
                assert r['arm']==arm and r['step']==step and r['seed']==seed
                rows[r['id']]=features(r)
        assert rows.keys()==lookup.keys()
        c=Counter(z['ending4'] for z in rows.values() if z['reward'])
        for key in lookup:
            x=rows[key]
            x['unique']=int(x['reward'] and not x['truncated'] and c[x['ending4']]==1)
            samples.append(dict(arm=arm,seed=seed,step=step,id=key,topic=lookup[key]['topic'],
                                template_index=lookup[key]['template_index'],**x))
        data=np.array([[rows[i][k] for k in METRICS] for i in lookup],dtype=float)
        assert np.isclose(data[:,0].mean(),done['eval'][pos]['reward'])
        arr.append(data)
    a=np.array(arr)
    assert np.isclose(derive(a)[:,0,0].mean(),done['reward_auc'])
    return a


def derive(curve):
    auc=np.average(curve,axis=0,weights=[1,2,2,1])
    return np.stack((auc,curve[0],curve[-1],curve[-1]-curve[0],auc-curve[0]),axis=-1)


def weights(topics,n=DRAWS):
    """Identical draws across arms, seeds, checkpoints and outcome variants."""
    rng=np.random.default_rng(RNG)
    k=len(topics)
    prompt=rng.multinomial(k,[1/k]*k,size=n).astype(float)/k
    unique,idx=np.unique(topics,return_inverse=True)
    m=len(unique)
    w=rng.multinomial(m,[1/m]*m,size=n)[:,idx].astype(float)
    w/=w.sum(axis=1,keepdims=True)
    return prompt,w


def intervals(d,w,confidence):
    # d indexed by prompt, metric, summary. Average matched seeds before resampling tasks.
    t=(1-confidence)/2
    return np.quantile((w@d.reshape(len(d),-1)).reshape(len(w),*d.shape[1:]),[t,1-t],axis=0)


def contrast(a,b,seeds,entries,wmats,rows,signs):
    diff=np.stack([derive(entries[a,s]-entries[b,s]) for s in seeds])
    mean=diff.mean(axis=0)
    prefix=dict(arm=a,reference=b,seeds=' '.join(map(str,seeds)),nseeds=len(seeds))
    seed_avgs=diff.mean(axis=1)
    for i,s in enumerate(seeds):
        for k,m in enumerate(METRICS):
            signs.append(dict(arm=a,reference=b,seed=s,metric=m,**dict(zip(STAT_KEYS,seed_avgs[i,k]))))
    for k,m in enumerate(METRICS):
        if m not in ('reward','usable','long30','unique','complete_valid','truncated','repeat_sentence'):continue
        conf=.975 if (a,b) in PRIMARY and m=='reward' else .95
        p,t=[intervals(mean[:,k,:],w,conf) for w in wmats]
        for q,label in enumerate(STAT_KEYS):
            by_seed=seed_avgs[:,k,q]
            direction=int(np.all(by_seed>0))-int(np.all(by_seed<0))
            verdict='descriptive'
            if (a,b) in PRIMARY and m=='reward' and label=='auc':
                if len(seeds)<3:verdict='incomplete'
                elif direction==1 and p[0,q]>0:verdict='positive'
                elif direction==-1 and p[1,q]<0:verdict='negative'
                else:verdict='inconclusive'
            rows.append(dict(**prefix,metric=m,stat=label,delta=mean[:,k,q].mean(),confidence=conf,
                             prompt_lo=p[0,q],prompt_hi=p[1,q],topic_lo=t[0,q],topic_hi=t[1,q],
                             seed_min=by_seed.min(),seed_max=by_seed.max(),same_direction=direction,decision=verdict))


def summarize(entries,groups,costs):
    levels=[]; summary=[]
    for arm in ARMS:
        ss=[s for s in SEEDS if (arm,s) in entries]
        if not ss:continue
        projection={}
        for d in (0,1):
            src=D.parent/'projection'/f'{arm}_b{d}_lr4e-05'/'complete.json'
            fixed=readj(src) if src.exists() else None
            for split in ['train','hold']:
                for k in ['j','tail']:projection[f'{split}_{k}_b{d}']=fixed[split][k] if fixed else None
        for seed in ss+['pooled']:
            which=ss if seed=='pooled' else [seed]
            curve=np.stack([entries[arm,s] for s in which]).mean(axis=0)
            for step,vals in zip(EVAL,curve.mean(axis=1)):
                levels.append(dict(arm=arm,seed=seed,nseeds=len(which),step=step,**dict(zip(METRICS,vals))))
            stats=derive(curve).mean(axis=0)
            summary.append(dict(arm=arm,seed=seed,nseeds=len(which),**dict(zip(STAT_KEYS,stats[0])),
                usable_auc=stats[1,0],usable_start=stats[1,1],usable_end=stats[1,2],long30_auc=stats[3,0],
                mixed_groups=np.mean([groups[arm,s] for s in which]),
                estimated_usd=sum(costs[arm,s] for s in which),**projection))
    return levels,summary


def analyze(source,destination,require_complete=False,full_check=False,draws=DRAWS):
    if not __debug__:raise RuntimeError('Use nonoptimized Python')
    lookup=bank()
    topics=[t['topic'] for t in lookup.values()]
    cells=[(a,s) for a in ARMS for s in SEEDS]
    folders={(a,s):source/f'{a}_s{s}' for a,s in cells}
    have={k:p for k,p in folders.items() if (p/'complete.json').is_file()}
    missing=[p.name for k,p in folders.items() if k not in have]
    if not have or (missing and require_complete):
        raise ValueError(f'Missing {len(missing)} of 24 complete runs')
    entries={}; per_item=[]; hashes={}; groups={}; costs={}; training=[]
    for (a,s),folder in have.items():
        if full_check:verify(folder)
        entries[a,s]=load(folder,a,s,lookup,per_item)
        metrics=readlines(folder/'metrics.jsonl')
        assert [r['step'] for r in metrics]==list(range(STEPS))
        for r in metrics:
            training.append(dict(arm=a,seed=s,step=r['step'],reward=r['reward'],valid=r['x_valid'],
                tokens=r['tokens'],truncated=r['truncated'],cap=r['hit_cap'],n_mixed=r['groups_with_variance'],
                mixed=r['groups_with_variance']/r['groups'],datums=r['datums'],
                updates_completed=r['updates_completed'],usd_total=r['usd_total']))
        groups[a,s]=np.mean([r['groups_with_variance']/r['groups'] for r in metrics])
        costs[a,s]=readj(folder/'complete.json')['usd_total']
        hashes[folder.name]={k:sha(folder/k) for k in ['complete.json','metrics.jsonl','config.json','eval.jsonl']+
                            [f'test_{step:02d}.jsonl.gz' for step in EVAL]}
    levels,summary=summarize(entries,groups,costs)
    rows=[]; signs=[]; wmats=weights(topics,draws)
    for a,b in CONTRASTS:
        matched=[s for s in SEEDS if (a,s) in entries and (b,s) in entries]
        if matched:contrast(a,b,matched,entries,wmats,rows,signs)
    destination.mkdir(parents=True,exist_ok=False)
    for name,data in [('summary',summary),('contrasts',rows),('per_seed',signs),('curves',levels),
                      ('eval_items',per_item),('train',training)]:
        save_csv(destination/(name+'.csv'),data)
    meta=dict(complete=len(have),missing=missing,inputs=hashes,total_usd=sum(costs.values()),
              full_verification=full_check,draws=draws,bootstrap_seed=RNG,prompts=len(lookup),topics=len(set(topics)),
              analysis_script_sha=sha(Path(__file__)),
              outputs={p.name:sha(p) for p in destination.glob('*.csv')})
    save(destination/'manifest.json',meta)
    print('Runs',len(have),'of 24, estimated $',round(meta['total_usd'],3),'output',destination)
    for r in rows:
        if r['metric']=='reward' and r['stat']=='auc':
            print(r['arm'],r['reference'],r['seeds'],'delta and task CI, pp',
                  *(round(100*r[k],2) for k in ('delta','prompt_lo','prompt_hi')),r['decision'])
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--require-complete',action='store_true')
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    now=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    analyze(RESULTS,D/'analysis'/now,args.require_complete,args.verify)
