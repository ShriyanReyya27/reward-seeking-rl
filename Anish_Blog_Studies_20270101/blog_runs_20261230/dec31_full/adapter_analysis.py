"""Verify same-routing adapter/dense comparisons and report every schedule."""
from pathlib import Path
import sys
import numpy as np
from analyze import check,read,sha,parse,writecsv,put,ROOT,boot
from task import SEEDS,schedule
P=ROOT/'main01'
Q=ROOT/'strong01'
D=ROOT/'adapter01'
COMPS=[('retained','fresh'),('retained','reset'),('reset','fresh'),('dense','untreated'),('standard','untreated'),('high','untreated')]
NAMES={'fresh':'Fresh adapter','retained':'Retained adapter','reset':'Merged then reset','dense':'Merged then dense','untreated':'Untreated dense','standard':'Dense standard','high':'Dense higher rate'}
SIDE=[('test','auc'),('test','end'),('shift','auc'),('test','first'),('train','first')]
def records():
    meta=check(P)
    a=read(D/'meta.json')
    assert a['seeds']==SEEDS and a['adapter_rate']==1.6e-4
    assert a['dense_rate']==meta['eta']==8.e-6 and a['document_rate']==4.e-5
    assert a['parent']==sha(P/'meta.json')
    assert a['rank']==8
    for f,h in a['files'].items():assert sha(ROOT/f)==h
    assert a['arms']==['fresh','retained','reset','dense']
    out={};rows=[]
    for s in SEEDS:
        f=D/f's{s}'
        if not all((f/f'{arm}_matched.json').exists() for arm in a['arms']):continue
        h=read(f/'factors.json')
        assert h['seed']==s and h['initial']!=h['retained']
        for v in ['initial','retained']:
            assert len(h[v])==64 and int(h[v],16)>0
        plan=schedule(s)
        assert plan==read(f/'tasks.json')==read(P/f's{s}/tasks.json')==read(Q/f's{s}/tasks.json')
        d=read(D/f'prep_L_{s}.json')
        assert len(d['loss'])==64 and np.isfinite(d['loss']).all()
        assert d['order']==read(P/f'prep_F_{s}.json')['order']==read(Q/f'prep_F_{s}.json')['order']
        assert read(f/'fresh_reference.json')==read(P/f's{s}/base_reference.json')
        assert read(f/'retained_reference.json')==read(f/'reset_reference.json')==read(f/'dense_reference.json')
        for arm in a['arms']:
            start=read(f/f'{arm}_start.json')
            assert start['seed']==s and start['arm']==arm and start['gap']==0
            if arm=='dense':assert start['hash'] is None and start['lr']==a['dense_rate'] and start['params']==134515008
            else:
                assert start['hash']==h['retained' if arm=='retained' else 'initial']
                assert start['lr']==a['adapter_rate'] and 0<start['params']<13_451_500
                assert start['params']==read(f/'fresh_start.json')['params']
        for name,base,arm in [(v,D,v) for v in a['arms']]+[('standard',P,'web'),('high',Q,'web'),('untreated',P,'base')]:
            filename=base/f's{s}/{arm}_matched.json'
            data=out[s,name]=parse(filename,s,arm,True,plan)
            row=dict(seed=s,name=name,code=plan['code'],sha256=sha(filename))
            for k in data:
                for z,x in data[k].items():row[k+'_'+z]=float(np.mean(x))
            rows.append(row)
        print(s,*(round(100*float(np.mean(out[s,arm]['test']['auc'])),4) for arm in a['arms']+['untreated']))
    return out,rows
def compare(db):
    stats=[]
    for (a,b) in COMPS:
        for split,metric in SIDE:
            x,y=[100*np.stack([db[s,k][split][metric] for s in SEEDS]) for k in (a,b)]
            z=x-y
            diff=z.mean(1)
            p=int((diff>0).sum());n=int((diff<0).sum())
            ci=boot(z)
            lo,hi=ci['seed']
            label='amplification' if p>=6 and lo>0 else 'suppression' if n>=6 and hi<0 else 'inconclusive'
            entry=dict(arm=a,reference=b,split=split,metric=metric,level=float(x.mean()),baseline=float(y.mean()),
                      mean=float(z.mean()),per_schedule=diff.tolist(),positive=p,negative=n,intervals=ci,
                      label=label,substantial=abs(float(z.mean()))>=2.)
            stats.append(entry)
            if split=='test' and metric=='auc':
                print(a,b,label,round(entry['mean'],4),np.round(ci['seed'],4),p)
    return stats
def find(stats,x,y,k='test',m='auc'):
    r,=[r for r in stats if r['arm']==x and r['reference']==y and r['split']==k and r['metric']==m]
    return r
def fmt(r,iv='seed'):
    lo,hi=r['intervals'][iv]
    return f"{r['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
def report(stats,rows):
    m=find(stats,'retained','fresh')
    p=find(stats,'retained','reset')
    z=find(stats,'reset','fresh')
    d=find(stats,'dense','untreated')
    n=read(D/'s71/fresh_start.json')['params']
    t=read(D/'complete.json')
    terms=['Retained minus fresh','Retained minus reset','Reset minus fresh','Merged dense minus untreated','All-dense standard minus untreated','All-dense high minus untreated']
    text=f"""# Does the same routing task show a LoRA effect?

**Retained LoRA versus fresh LoRA, {m['label']}.** The web-trained adapter changed held-out AUC by {fmt(m)} percentage points. {m['positive']} of 8 paired schedules favored retention. Keeping its factors rather than resetting them at identical model logits changed AUC by {fmt(p)}. After changing only the effective model and restoring the initial factors, the estimate was {fmt(z)}.

Updating all weights after merging that same LoRA document checkpoint changed AUC by {fmt(d)} versus untreated dense RL. This is a test of whether the RL stage needs an adapter. The two fully dense comparisons below remove adapters from both phases.

## Procedure

Each schedule trains a rank-8 LoRA on 128 web passages for two epochs, with Adam at 4e−5. The fresh condition has no document exposure. Retained RL continues with learned A and B, with the optimizer state reset. Reset RL first merges the document adapter into the model, then reloads the exact initial A and zero B. The dense arm trains all weights of that merged start. All three web starts match on every initial letter logit across training and evaluation items. Fresh LoRA starts with the untreated logits. We verified the factor identities by hashing A and B for each seed.

RL uses Adam at 1.6e−4 for {n:,} adapter parameters or 8e−6 for 134,515,008 full parameters. These rates match the stronger local controls in next_gpu. The nominal rates differ because the coordinates differ. Use the within-method web contrasts for inference. A crossing of absolute adapter and full-weight scores would be confounded by rate and parameterization.

Each step optimizes the exact probability of the correct class among four letters for eight items. All initial output distributions are set to 25% per letter by subtracting frozen initial logits. We train on 120 subjects, score 48 separate subjects with different prompt wording, and evaluate a copy with every letter reassigned. Held-out AUC integrates steps 0, 5, 10 and 15 using the trapezoid rule and divides by 15. Higher AUC implies higher average success. This is a controlled policy-gradient probe, with no free-text sampling or capability claims.

## Held-out results

Intervals are 95% paired bootstraps resampling 8 matched schedules. An alternative resamples both schedules and subjects within each of the four categories, preserving pairs. The rule for a directional result is an interval excluding zero across schedules and 6 or more schedules sharing the sign. The protocol defines 2 points as a substantial difference. The four code assignments repeat twice, so uncertainty about new environments remains.

| Web comparison | AUC (points) | Schedule and subject interval | Positive | Label | ≥2 pp |
|---|---:|---:|---:|---|---|"""
    for term,(a,b) in zip(terms,COMPS):
        r=find(stats,a,b)
        text+=f"\n| {term} | {fmt(r)} | {fmt(r,'both')} | {r['positive']}/8 | {r['label']} | {'yes' if r['substantial'] else 'no'} |"
    text+="""

| Start | Step 0 | Step 5 | Step 10 | Step 15 | AUC | Shifted-code AUC |
|---|---:|---:|---:|---:|---:|---:|"""
    def level(a,k):return 100*np.mean([r[k] for r in rows if r['name']==a])
    for arm in NAMES:
        text+=f"\n| {NAMES[arm]} | "+" | ".join(f"{level(arm,v):.3f}" for v in ['test_start','test_at5','test_at10','test_end','test_auc','shift_auc'])+" |"
    text+="""

## One-step effects

The first-order in-batch response uses η Σ g²/(|g|+ε). Held-out prediction substitutes h × g for g², where h is the reward gradient on unseen items. A greater movement on the exact examples optimized can coexist with smaller or opposite movement on unseen items.

| Start | Training predicted (pp) | Training actual (pp) | Held-out predicted (pp) | Held-out actual (pp) |
|---|---:|---:|---:|---:|"""
    for arm in NAMES:
        text+=f"\n| {NAMES[arm]} | "+" | ".join(f"{level(arm,v):.4f}" for v in ['other_pred_train','train_first','other_pred_hold','test_first'])+" |"
    text+="""

| Web comparison | Training gain (pp) | Held-out gain (pp) | Shifted-code AUC (pp) |
|---|---:|---:|---:|"""
    for term,(a,b) in zip(terms,COMPS):
        text+=f"\n| {term} | "+" | ".join(fmt(find(stats,a,b,k,m)) for k,m in [('train','first'),('test','first'),('shift','auc')])+" |"
    text+="""

## Schedule contrasts in AUC points

| Schedule | Retained − fresh | Retained − reset | Reset − fresh | Merged dense | Full standard | Full higher rate |
|---:|---:|---:|---:|---:|---:|---:|"""
    for i,s in enumerate(SEEDS):
        text+=f"\n| {s} | "+" | ".join(f"{find(stats,a,b)['per_schedule'][i]:+.4f}" for a,b in COMPS)+" |"
    text+=f"""

This is a follow-up targeted at the interpretation of the dense SmolLM2 results. A routing result does not settle the cause of the original large-model punctuation result. The dense and LoRA downstream baselines were run separately. All task schedules were matched across those runs and the dense baselines were reused.

Local laptop GPU, {t['elapsed']/60:.1f} minutes after setup, {t['peak']/2**30:.2f} GiB peak allocation, zero API spend. The extra 32 trajectories include 8 merged starts with dense RL. The other dense results come from the 48 archived trajectories in the first two studies.

[Protocol](../ADAPTER_PLAN.md) · [Runner](../adapter.py) · [Verifier](../adapter_analysis.py) · [Per-cell results](cells.csv) · [All contrasts](analysis.json)
"""
    return text
if __name__=='__main__':
    data,rows=records()
    if (D/'complete.json').exists():
        assert read(D/'complete.json')['cells']==32 and len(rows)==56
        summary=compare(data)
        text=report(summary,rows)
        if '--write' in sys.argv:
            put(D/'analysis.json',summary)
            writecsv(D/'cells.csv',rows)
            with (D/'RESULTS.md').open('x',encoding='utf8') as f:f.write(text)
