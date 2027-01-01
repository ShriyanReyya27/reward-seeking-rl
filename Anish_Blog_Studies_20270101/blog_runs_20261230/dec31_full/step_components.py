"""Post-hoc decomposition of paired differences at the first full Adam update."""
import json,sys
from pathlib import Path
from itertools import product
import numpy as np
from analyze import ROOT,sha,read,put,writecsv
from task import SEEDS
P=ROOT/'main01'
Q=ROOT/'strong01'
def one(s,policy,variant):
    path=P if variant!='high' else Q
    arm='base' if variant=='base' else 'web'
    f=path/f's{s}/{arm}_{policy}.json'
    d=read(f)
    u=d['steps'][0]
    h=100*u['pred_hold']
    a=100*u['pred_train']
    assert a>0 and u['grad_l1']>0
    J=100*(d['eval'][1]['test']['value']-d['eval'][0]['test']['value'])
    p=np.asarray(d['eval'][0]['test']['probs'])
    e=np.mean(-np.sum(p*np.log(np.clip(p,1.e-20,None)),1))
    if policy=='matched':assert np.all(p==.25)
    return dict(seed=s,policy=policy,variant=variant,sha256=sha(f),train_pred_pp=a,test_pred_pp=h,
                ratio=h/a,train_change_pp=100*(u['after']['value']-u['value']),test_change_pp=J,
                residual_pp=J-h,entropy_nat=e,grad_l1=u['grad_l1'],step_l2=u['pred_step_l2'])
def decompose(recs):
    rows=[]
    for s,p,v in product(SEEDS,['matched','natural'],['standard','high']):
        a,b=recs[s,p,'base'],recs[s,p,v]
        gain=b['test_change_pp']-a['test_change_pp']
        scale=(b['train_pred_pp']-a['train_pred_pp'])*(a['ratio']+b['ratio'])/2
        transfer=(b['ratio']-a['ratio'])*(a['train_pred_pp']+b['train_pred_pp'])/2
        curvature=b['residual_pp']-a['residual_pp']
        assert abs(gain-scale-transfer-curvature)<1.e-10
        rows.append(dict(seed=s,policy=p,variant=v,extra_held_gain=gain,
            change_training_scale=scale,change_transfer_ratio=transfer,change_nonlinear_remainder=curvature,
            train_pred_change=b['train_pred_pp']-a['train_pred_pp'],train_actual_change=b['train_change_pp']-a['train_change_pp'],
            entropy_change=b['entropy_nat']-a['entropy_nat'],grad_l1_log_ratio=np.log(b['grad_l1']/a['grad_l1'])))
    return rows
def describe(rows):
    rng=np.random.default_rng(26811)
    w=rng.multinomial(8,np.ones(8)/8,size=30000)/8
    rr=[]
    for p,v in product(['matched','natural'],['standard','high']):
        arm=[r for r in rows if r['policy']==p and r['variant']==v]
        for key in list(arm[0])[3:]:
            x=np.asarray([r[key] for r in arm])
            rr.append(dict(policy=p,variant=v,metric=key,mean=x.mean(),
                       paired_interval=np.quantile(w@x,[.025,.975]).tolist(),pairs=x.tolist()))
    return rr
def report(rr):
    def pick(p,v,k):
        x,=[x for x in rr if x['policy']==p and x['variant']==v and x['metric']==k]
        return x
    table="""# What changes at the first full Adam update?

Exploratory diagnostic on the 8 paired SmolLM2 schedules. Let g be the gradient of training reward, h the gradient of held-out reward, and u the first Adam update for g. The first-order training response is A = g·u. The predicted held-out response is B = h·u. Define the transfer ratio T = B/A and the nonlinear remainder E = observed held-out change − B. Since all A are positive, observed change equals A × T + E.

For each matched web and untouched pair, the difference in observed held-out change is exactly the sum of three terms.

- Change in A multiplied by the pair's average T. The strength of the first training response can rise or fall even when the starting answer probabilities match.
- Change in T multiplied by the pair's average A. An update that increases training reward can still transfer poorly if the two gradients are misaligned.
- Change in E. This absorbs nonlinear and numerical effects at the learning rate used.

## Web minus untouched

All values in percentage points. Only the first update enters the decomposition. The 95% intervals on total held-out change use 30,000 paired schedule draws. The two web rows for each policy share a common untreated comparison.

| Policy | Document rate | Training scale term | Transfer term | Remainder | Held-out total [interval] |
|---|---:|---:|---:|---:|---:|"""
    for p,v in product(['matched','natural'],['standard','high']):
        row=pick(p,v,'extra_held_gain')
        lo,hi=row['paired_interval']
        rate='2e−6' if v=='standard' else '1e−5'
        vals=[pick(p,v,k)['mean'] for k in ['change_training_scale','change_transfer_ratio','change_nonlinear_remainder']]
        assert abs(sum(vals)-row['mean'])<1.e-10
        table+=f"\n| {p.title()} | {rate} | "+" | ".join(f"{x:+.5f}" for x in vals)+f" | {row['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}] |"
    table+="""

| Policy | Document rate | Training Δ predicted (pp) | Training Δ observed (pp) | Gradient L1 ratio | Initial entropy Δ (nats) |
|---|---:|---:|---:|---:|---:|"""
    for p,v in product(['matched','natural'],['standard','high']):
        vals=[pick(p,v,k)['mean'] for k in ['train_pred_change','train_actual_change','grad_l1_log_ratio','entropy_change']]
        rate='2e−6' if v=='standard' else '1e−5'
        table+=f"\n| {p.title()} | {rate} | {vals[0]:+.5f} | {vals[1]:+.5f} | {np.exp(vals[2]):.5f} | {vals[3]:+.5f} |"
    return table+"""

Gradient ratios use a geometric mean. Entropy is over the four available letters. The matched intervention fixes this entropy to ln(4) without constraining derivatives. The components are identities on the measured gradient projections. They cannot identify the effect of documents on a later free-text trajectory or prove a universal optimizer mechanism.

[Cell gradients and changes](gradients.csv) · [Per-schedule effects](components.csv) · [Intervals](components.json) · [Offline script](../step_components.py)
"""
if __name__=='__main__':
    assert read(P/'complete.json')['cells']==32 and read(Q/'complete.json')['cells']==16
    data={(s,p,v):one(s,p,v) for s,p,v in product(SEEDS,['matched','natural'],['base','standard','high'])}
    rows=decompose(data)
    summary=describe(rows)
    text=report(summary)
    print(text.split('## Web minus untouched')[1].split('Gradient ratios')[0])
    if '--write' in sys.argv:
        writecsv(Q/'gradients.csv',list(data.values()))
        writecsv(Q/'components.csv',rows)
        put(Q/'components.json',summary)
        with (Q/'COMPONENTS.md').open('x',encoding='utf8') as f:f.write(text)
