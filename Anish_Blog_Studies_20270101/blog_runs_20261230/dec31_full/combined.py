"""Offline full-weight sensitivity verification. Uses archived references."""
import sys,os,math,csv
import numpy as np
from analyze import ROOT,read,sha,check,parse,boot,put,writecsv
from task import SEEDS,schedule
P=ROOT/'main01'
Q=ROOT/'strong01'
def logprobs(z):
    z=z.astype(float)
    z=z-z.max(-1,keepdims=True)
    return z-np.log(np.exp(z).sum(-1,keepdims=True))
def readall():
    m=check(P)
    assert read(P/'complete.json')['cells']==32
    q=read(Q/'meta.json')
    assert q['parent']==sha(P/'meta.json') and q['eta']==m['eta'] and q['doc_lr']==1.e-5 and q['seeds']==SEEDS
    for n,h in q['files'].items():assert sha(ROOT/n)==h
    d={};raw=[];seeds=[]
    for s in SEEDS:
        if not (Q/f's{s}/web_natural.json').exists() or not (Q/f's{s}/web_matched.json').exists():continue
        doc=read(Q/f'prep_F_{s}.json')
        lowdoc=read(P/f'prep_F_{s}.json')
        assert doc['order']==lowdoc['order'] and abs(doc['loss'][0]-lowdoc['loss'][0])<1.e-5
        plan=schedule(s)
        assert plan==read(Q/f's{s}/tasks.json')==read(P/f's{s}/tasks.json')
        seeds.append(s)
        for variant,prefix,arm in [('untreated',P,'base'),('standard',P,'web'),('high',Q,'web')]:
            ref=np.array(read(prefix/f's{s}/{arm}_reference.json')['test']).reshape(-1,4)
            lp=logprobs(ref)
            if variant=='untreated':baseline=lp
            kl=((lp-baseline)*np.exp(lp)).sum(-1).mean()
            for k in ['matched','natural']:
                filename=prefix/f's{s}/{arm}_{k}.json'
                cells=d[s,variant,k]=parse(filename,s,arm,k=='matched',plan)
                row=dict(seed=s,variant=variant,policy=k,schedule=plan['code'],natural_kl_to_base=float(kl),
                         source_sha=sha(filename),doc_end_loss='' if variant=='untreated' else float(np.mean((doc if variant=='high' else lowdoc)['loss'][-5:])))
                for name,fields in cells.items():
                    for metric,v in fields.items():row[name+'_'+metric]=float(np.mean(v))
                raw.append(row)
        print(s,*(round(d[s,v,k]['test']['auc'].mean()*100,3) for k in ['matched','natural'] for v in ['untreated','standard','high']))
    return seeds,d,raw
def summarize(d):
    out=[]
    for k in ['matched','natural']:
        for scope in ('test','shift','train'):
            for metric in d[71,'untreated',k][scope]:
                for a,b in [('high','untreated'),('standard','untreated'),('high','standard')]:
                    x,y=[np.array([d[s,v,k][scope][metric] for s in SEEDS])*100 for v in (a,b)]
                    z=x-y
                    iv=boot(z)
                    u=z.mean(1);pos=int(np.sum(u>0));neg=int(np.sum(u<0))
                    lab='amplification' if pos>=6 and iv['seed'][0]>0 else ('suppression' if neg>=6 and iv['seed'][1]<0 else 'inconclusive')
                    row=dict(policy=k,where=scope,metric=metric,arm=a,reference=b,x=float(x.mean()),y=float(y.mean()),
                             delta=float(z.mean()),positive=pos,negative=neg,decision=lab,intervals=iv,per_seed=u.tolist())
                    out.append(row)
                    if scope=='test' and metric in ('auc','gain_auc') and a=='high':
                        print(k,metric,a,b,round(row['delta'],4),np.round(iv['seed'],4),lab)
    return out
def render(stats,raw):
    def find(k='matched',metric='auc',a='high',b='untreated',scope='test'):
        r,=[x for x in stats if x['policy']==k and x['metric']==metric and x['arm']==a and x['reference']==b and x['where']==scope]
        return r
    def ci(r,kind='seed'):
        lo,hi=r['intervals'][kind]
        return f"{r['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    def avg(v,k,col):
        return float(np.mean([r[col] for r in raw if r['variant']==v and r['policy']==k]))
    m=find();n=find('natural');a=find('natural','gain_auc');low=find(a='standard')
    text=f"""# How does a larger document update affect subsequent full-weight RL?

**Higher-rate matched result, {m['decision']}.** Mean reward over 15 updates differed by {ci(m)} percentage points against the untouched model. {m['positive']} of 8 web starts had higher average reward. Natural-policy outcomes were {ci(n)} on average level and {ci(a)} on average gain. The original matched contrast was {ci(low)}.

The higher-rate comparison was planned after the first paired schedule of the original test. It uses the same item bank and archived baselines. This is a sensitivity analysis, with no independent replication implied. We changed only the learning rate for reading web text. Document training used Adam at 2e−6 or 1e−5 for 64 updates, with identical passages and order. Every RL run used a fresh Adam state at 8e−6 and the same within-pair ordering of 120 training items. Every phase updated all 134.5 million weights directly. There are no adapters.

Policy support is restricted to the four actions A, B, C and D. We sum over actions to compute the exact expected reward and its gradient. The matched version subtracts frozen starting logits, ensuring the starting probability of each action is 25% for every prompt. The natural version uses no correction. The task supplies a mapping of each semantic class to a letter code. Evaluations use 48 new items in new wording, with a second evaluation that changes the mapping.

## Performance on new items

Averages across 8 paired schedules in percent. AUC uses reward at 0, 5, 10 and 15 updates, trapezoidally integrated and divided by 15. The shifted-code column measures whether the model uses the reassigned labels.

| RL policy | Prior training | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Gain AUC | Shifted-code AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|"""
    for k in ('matched','natural'):
        for v in ('untreated','standard','high'):
            text+=f"\n| {k.title()} | {v.title()} | "+" | ".join(f"{100*avg(v,k,col):.3f}" for col in ['test_start','test_at5','test_at10','test_end','test_auc','test_gain_auc','shift_auc'])+" |"
    text+=f"""

The natural starting policy moved from the original by {avg('standard','natural','natural_kl_to_base'):.5f} nats of mean KL divergence at the standard rate and {avg('high','natural','natural_kl_to_base'):.5f} at the higher rate (web policy relative to untouched). The final five document batch losses averaged {avg('standard','natural','doc_end_loss'):.4f} and {avg('high','natural','doc_end_loss'):.4f}. These measurements check intervention strength.

## Contrasts, percentage points

All values are paired by prompt and seed. Intervals use 30,000 bootstrap samples. The primary interval resamples the eight schedules. A second interval resamples both schedules and held-out items by class. The test for a directional result requires at least six schedules with the same sign and a schedule interval above or below zero. The practical effect threshold is two percentage points. Repeated items and a single environment limit extrapolation.

| Contrast | Paired schedules | Schedules + items | Schedules positive |
|---|---:|---:|---:|"""
    for label,r in [('Matched, standard vs untreated',low),('Matched, high vs untreated',m),('Matched, high vs standard',find(b='standard')),('Step 15 matched, high vs untreated',find(metric='end')),('Natural, high vs untreated',n),('Natural gain, high vs untreated',a),('Matched changed-code, high vs untreated',find(scope='shift')),('Natural changed-code, high vs untreated',find('natural',scope='shift'))]:
        text+=f"\n| {label} | {ci(r)} | {ci(r,'both')} | {r['positive']}/8 |"
    text+="""

### Schedule-level differences

| Seed | Matched standard | Matched high | Difference | Natural high | Natural gain high |
|---|---:|---:|---:|---:|---:|"""
    for i,s in enumerate(SEEDS):
        text+=f"\n| {s} | "+" | ".join(f"{r['per_seed'][i]:+.3f}" for r in [low,m,find(b='standard'),n,a])+" |"
    text+=f"""

The high-rate matched first update changed in-batch reward relative to untreated by {ci(find(metric='first',scope='train'))} points and held-out performance by {ci(find(metric='first'))}. There are 48 full-weight RL trajectories including the parent study and 16 web adaptations in total. These updates were local with no API cost. The timing and memory logs, task labels, raw action distributions and preprocessing hashes are retained. Earlier comparison files remain unchanged.

[Matched design](../PLAN.md) · [First results](../main01/RESULTS.md) · [Rate sensitivity plan](../HIGH_RATE_PLAN.md) · [All estimates](combined.json) · [Cells](allcells.csv)
"""
    with (Q/'RESULTS.md').open('x',encoding='utf8') as f:f.write(text)
if __name__=='__main__':
    seeds,d,raw=readall()
    if (Q/'complete.json').exists():
        assert seeds==SEEDS and read(Q/'complete.json')['cells']==16
        stats=summarize(d)
        if '--write' in sys.argv:
            put(Q/'combined.json',stats)
            writecsv(Q/'allcells.csv',raw)
            render(stats,raw)
