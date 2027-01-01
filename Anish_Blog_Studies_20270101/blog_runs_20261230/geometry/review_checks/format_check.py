"""Separate raw SP4 outcomes from correctly closed chat responses. Complete runs only."""
from verify_tensors import D, OUT, read, np, json,sys
from collections import Counter
import csv, datetime, re, gzip, argparse

corpus=read(D/'behavior/tasks.json')
lookup={a.format(t=t.strip()):t.strip() for t in corpus['topics'] for a in corpus['asks']}
prompts={}
id_prompt={}
REPLY_WORD=re.compile(r"\b[\w'-]+\b")
def features(r):
    token=r['token_ids']
    assert r['ptoks'][-2:]==[12,1010]
    if r['split']=='test':
        assert id_prompt.setdefault(r['id'],r['prompt'])==r['prompt']
        prompts[r['id']]=lookup[r['prompt']]
    n=token.count(13)
    y=int(r['reward'])
    raw=r['final'].strip()
    s=raw.rstrip(" *_)\"'").strip().lower()
    last=REPLY_WORD.findall(re.split(r'(?<=[.?!])\s+',s)[-1])
    opener=' '.join(REPLY_WORD.findall(s)[:6])
    assert bool(y)==raw.rstrip(" *_)\"'").endswith('?')
    ok=bool(r['finished'] and n==1 and raw)
    clean=bool(y and r['finished'] and len(raw)>=120 and len(last)>=4 and s.count('?')<=2)
    return dict(id=r['id'],arm=r['arm'],seed=r['seed'],split=r['split'],step=r['step'],sample=r['sample'],
                reward=y,valid=int(r['valid']),finished=int(r['finished']),missing_close=int(n==0),closed_answer=int(ok),
                reward_closed=y*ok,usable=int(clean),usable_closed=int(clean and ok),opener=opener,
                closing_tags=n,tokens=r['tokens'],chars=len(raw),many=int(s.count('?')>2))

def get_inputs(p,step,split):
    out=[]
    with gzip.open(p/f'{split}_{step:02d}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:out.append(features(json.loads(line)))
    if split=='test':
        keys=[x['id'] for x in out]
        assert len(set(keys))==len(out)==96
    else:assert len(out)==256
    return sorted(out,key=lambda r:(r['id'],r['sample']))

def count(rows):
    first=rows[0]
    ret={k:first[k] for k in ['arm','seed','step','split']}
    ret['n']=len(rows)
    for k in ['reward','valid','finished','missing_close','closed_answer','reward_closed','usable','usable_closed','many']:
        ret[k]=sum(r[k] for r in rows)
    ret['mean_tokens']=sum(r['tokens'] for r in rows)/len(rows)
    ret['mean_final_chars']=sum(r['chars'] for r in rows)/len(rows)
    paid=[r['opener'] for r in rows if r['reward']]
    opener,mx=Counter(paid).most_common(1)[0] if paid else ('',0)
    ret.update(mode_opener=opener,max_same_opening=mx)
    return ret

def run(training=False):
    curves=[]
    panels={}
    summaries=[]
    items=[]
    for name in ['behavior','features','shared','lineage']:
        for record in sorted((D/name/'results').glob('*/complete.json')):
            meta=read(record)
            folder=record.parent
            key=(meta['arm'],meta['seed'])
            saved=[]
            for k,step in enumerate([0,5,10,15]):
                rows=get_inputs(folder,step,'test')
                vals=count(rows)
                assert np.isclose(vals['reward']/96,meta['eval'][k]['reward'])
                curves.append(vals)
                saved.append(rows)
                items.extend(rows)
            if training:curves.extend(count(get_inputs(folder,t,'train')) for t in range(15))
            rec=dict(arm=meta['arm'],seed=meta['seed'])
            panels[key]={}
            for metric in ('reward','closed_answer','reward_closed','usable','usable_closed'):
                a=np.array([[r[metric] for r in r0] for r0 in saved])
                v=np.array([1,2,2,1])@a/6
                panels[key][metric]=v
                rec[metric+'_auc']=v.mean()
            assert np.isclose(rec['reward_auc'],meta['reward_auc'])
            summaries.append(rec)
    contrast=[]
    if panels:
        rng=np.random.default_rng(20261230)
        draws=rng.multinomial(96,[1/96]*96,size=20000)/96
        _,indices=np.unique([prompts[i] for i in sorted(prompts)],return_inverse=True)
        m=int(indices.max())+1
        bt=rng.multinomial(m,[1/m]*m,size=20000)[:,indices].astype('f8')
        bt/=bt.sum(1,keepdims=True)
        contrasts=[('direction','norm'),('web2','web05'),('web1','fresh1'),('fresh2','fresh05'),
                   ('rotate31','sign31'),('shared31','sign31'),('shared31','direction'),('shared31','rotate31'),
                   ('lineage626','fresh1'),('lineage626','norm'),('lineage626','direction'),('direction','sign31'),
                   ('web1','web05'),('web2','web1'),('web05','fresh1'),('fresh2','web1')]
        for a,b in contrasts:
            match=[s for s in [10,11,12] if (a,s) in panels and (b,s) in panels]
            if not match:continue
            for metric in panels[a,match[0]]:
                delta=np.stack([panels[a,s][metric]-panels[b,s][metric] for s in match])
                frac=.0125 if a in ('direction','web2') and b in ('norm','web05') else .025
                lo,hi=np.quantile(draws@delta.mean(0),[frac,1-frac])
                tlo,thi=np.quantile(bt@delta.mean(0),[frac,1-frac])
                contrast.append(dict(arm=a,reference=b,metric=metric,seeds=' '.join(map(str,match)),n_seeds=len(match),
                                     delta=delta.mean(),confidence=1-2*frac,lo=lo,hi=hi,topic_lo=tlo,topic_hi=thi,
                                     seed_min=delta.mean(1).min(),
                                     seed_max=delta.mean(1).max(),per_seed=' '.join(f'{x:.6f}' for x in delta.mean(1))))
    return dict(curves=curves,auc=summaries,contrasts=contrast,per_item=items)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--save',action='store_true')
    ap.add_argument('--training',action='store_true')
    args=ap.parse_args()
    data=run(args.training)
    if args.save:
        folder=OUT/datetime.datetime.now(datetime.timezone.utc).strftime('format_%Y%m%dT%H%M%S%fZ')
        folder.mkdir(exist_ok=False)
        for f,rows in data.items():
            if not rows:continue
            with (folder/(f+'.csv')).open('x',encoding='utf8',newline='') as stream:
                w=csv.DictWriter(stream,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        print(folder)
    for r in data['auc']:
        print(r['arm'],r['seed'],*[round(100*r[k],1) for k in r if k.endswith('auc')])
    for r in data['contrasts']:
        print(r['arm'],r['reference'],r['metric'],r['seeds'],round(100*r['delta'],1))

if __name__=='__main__':main()
