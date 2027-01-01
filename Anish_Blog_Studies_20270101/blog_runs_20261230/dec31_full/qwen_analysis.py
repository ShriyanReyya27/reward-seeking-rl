"""Check fresh full-Adam Qwen3 pilot with only local JSON and NumPy."""
import json,sys,itertools
import numpy as np
from analyze import read,sha,put,writecsv,ROOT
from task import schedule
P=ROOT/'main01'
S=[71,72,73,74]
def softmax(z):
    z=z-z.max(-1,keepdims=True);p=np.exp(z)
    p=p/p.sum(-1,keepdims=True)
    assert p.shape[-1]==4 and np.isfinite(p).all()
    return p
def rew(p,y):
    return p[np.arange(len(y)),y]
def average(x):
    return float(np.mean(x))
def check(Q):
    meta=read(Q/'meta.json')
    assert meta['seeds']==S and meta['parameter_count']==596049920
    assert meta['optimizer_error']<1.e-7
    assert meta['model']=='c1899de289a04d12100db370d81485cdf75e47ca'
    assert meta['doc_lr']==4.e-4 and meta['eta']==8.e-6 and meta['adam_eps']==1.e-8
    assert meta['web']==read(P/'meta.json')['parent']['web']
    assert meta['tokids']==[[32],[33],[34],[35]]
    for f,h in meta['files'].items():assert sha(ROOT/f)==h
    rows=[];pairs=[]
    for s in S:
        f=Q/f's{s}'
        if not (f/'web_natural_1.json').exists():continue
        plan=schedule(s)
        assert read(f/'tasks.json')==read(P/f's{s}/tasks.json')==plan
        doc=read(Q/f'{s}_doc_complete.json')
        assert read(P/f'prep_F_{s}.json')['order'][:128]==doc['order']
        assert len(set(doc['order']))==len(doc['lengths'])==128
        assert len(doc['steps'])==32 and doc['steps']==[json.loads(x) for x in (Q/f'{s}_doc.jsonl').read_text().splitlines()]
        assert sum(x['tokens'] for x in doc['steps'])==sum(doc['lengths'])-len(doc['lengths'])
        assert all(0<x['loss']<100 for x in doc['steps'])
        for a in ['base','web']:
            raw=read(f/f'{a}_before.json')
            for k,i in itertools.product(['matched','natural'],range(2)):
                fn=f/f'{a}_{k}_{i}.json'
                t=read(fn)
                assert t['seed']==s and t['matched']==(k=='matched') and t['batch']==i and t['arm']==a
                assert t['gap']<1.e-7 and t['restored']<1.e-7 and t['pred']>0 and t['step_l2']>0
                r=dict(seed=s,arm=a,policy=k,batch=i,code=plan['code'],sha256=sha(fn),predicted_inbatch_gain_points=100*t['pred'],step_l2=t['step_l2'])
                for scope in ['train','test','shift']:
                    z,q=[np.asarray(g[scope],dtype=float) for g in [raw,t['after']]]
                    assert z.shape==q.shape==((2 if scope=='train' else 6),8,4)
                    if scope=='train':z=z[i];q=q[i]
                    else:z=z.reshape(-1,4);q=q.reshape(-1,4)
                    b=plan[scope][i] if scope=='train' else plan[scope]
                    y=np.array([ord(j['label'])-65 for j in b])
                    p0=softmax(z-z if k=='matched' else z)
                    p1=softmax(q-z if k=='matched' else q)
                    if k=='matched':assert np.all(p0==.25)
                    prefix=scope+'_'
                    r[prefix+'entropy']=average((-p0*np.log(p0.clip(1.e-200))).sum(-1))
                    r[prefix+'start']=100*average(rew(p0,y))
                    r[prefix+'end']=100*average(rew(p1,y))
                    r[prefix+'gain']=r[prefix+'end']-r[prefix+'start']
                rows.append(r)
        for k in ['matched','natural']:
            for i in range(2):
                base,web=[r for r in rows if r['seed']==s and r['policy']==k and r['batch']==i]
                assert base['arm']=='base' and web['arm']=='web'
                row=dict(policy=k,batch=i,seed=s)
                for key in list(base)[6:]:row[key]=web[key]-base[key]
                pairs.append(row)
        z=[[p['test_gain'] for p in pairs if p['seed']==s and p['policy']==k] for k in ['matched','natural']]
        print(f'Seed {s} matched {average(z[0]):+.5f} natural {average(z[1]):+.5f}')
    return rows,pairs
def summarize(pairs):
    choices=np.array(list(itertools.product(range(4),repeat=4)))
    summary={}
    for k in ['matched','natural']:
        summary[k]={}
        dat=[r for r in pairs if r['policy']==k]
        assert len(dat)==8 and [(r['seed'],r['batch']) for r in dat]==list(itertools.product(S,range(2)))
        for key in list(dat[0])[3:]:
            arr=np.array([x[key] for x in dat]).reshape(4,2)
            seeds=arr.mean(1)
            batches=arr.mean(0)
            contrast=average(seeds)
            allmeans=np.r_[seeds,batches]
            label='positive' if min(allmeans)>0 else 'negative' if max(allmeans)<0 else 'inconsistent'
            interval=np.quantile(seeds[choices].mean(1),[.025,.975]).tolist()
            summary[k][key]=dict(schedule=seeds.tolist(),batch=batches.tolist(),mean=contrast,interval=interval,orientation=label)
            if key in ('train_gain','test_gain','shift_gain'):print(k,key,f'{contrast:+.5f}',np.round(interval,4),label)
    return summary
def report(Q,rows,summary):
    a=summary['matched']['test_gain']
    b=summary['natural']['test_gain']
    def ci(r):return f"{r['mean']:+.4f} [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}]"
    def mean(k,arm,key):return average([row[key] for row in rows if row['policy']==k and row['arm']==arm])
    complete=read(Q/'complete.json')
    assert complete['cells']==len(rows)==32 and len(summary)==2
    memory=[json.loads(x) for x in (Q/'memory.jsonl').read_text().splitlines()]
    gpu=[json.loads(x) for x in (Q/'gpu.jsonl').read_text().splitlines()]
    docs=[read(Q/f'{s}_doc_complete.json') for s in S]
    tokens=[sum(x['tokens'] for x in d['steps']) for d in docs]
    text=f"""# Full-weight update on Qwen3-0.6B

**The matched effect was {a['orientation']} across schedules and batches.** Mean change from the web documents was {ci(a)} percentage points on held-out items. The natural-policy estimate was {ci(b)}. The outcome is the extra gain from one RL step. This has a different unit of comparison from a full learning curve.

## Design

Each of four document and task schedules compares 128 web documents with an untouched start. Each start receives a fresh Adam step on 8 classification prompts. We restore the initial parameters before using an independent second batch. Both tested policies use only A, B, C and D as actions. The natural policy leaves their logits intact. Matching subtracts the initial logits on each prompt before normalization so that every action starts at 25%. We optimize the exact expected reward over four actions. Every update uses all 596,049,920 parameters with no adapters.

The primary readout is the change in probability assigned to the correct letter on 48 different subjects with new prompt wording and the same code. The shifted-code test replaces every category's letter and tests whether the change follows the new key. We average the two batch contrasts before summarizing schedules.

## Results

Values in percentage points. Intervals use the 2.5th and 97.5th percentiles of all 256 equally likely ordered draws of four paired schedules with replacement. Four schedules give a weak description of uncertainty. Their different code assignments and repeated held-out items limit generalization.

| Policy | Held-out gain contrast | In-batch gain contrast | Shifted-code gain contrast |
|---|---:|---:|---:|"""
    for k in summary:
        text+=f"\n| {k.title()} | "+" | ".join(ci(summary[k][item+'_gain']) for item in ['test','train','shift'])+" |"
    text+="""

| Policy | Schedule 71 | 72 | 73 | 74 | Batch 1 mean | Batch 2 mean |
|---|---:|---:|---:|---:|---:|---:|"""
    for k in summary:
        r=summary[k]['test_gain']
        text+=f"\n| {k.title()} | "+" | ".join(f"{v:+.4f}" for v in r['schedule']+r['batch'])+" |"
    text+="""

The sign rule asks whether the mean held-out improvement from documents is positive in all four schedules and both batch positions. The negative rule is symmetric. Neither sign test establishes practical magnitude.

| Policy | Start | Held-out before (%) | After (%) | Mean entropy before (nats) | In batch predicted gain (pp) | In batch actual (pp) |
|---|---|---:|---:|---:|---:|---:|"""
    for k in summary:
        for arm in ['base','web']:
            text+=f"\n| {k.title()} | {arm.title()} | "+" | ".join(f"{mean(k,arm,key):.4f}" for key in ['test_start','test_end','test_entropy','predicted_inbatch_gain_points','train_gain'])+" |"
    text+=f"""

## Interpretation and verification

A fresh Adam ascent step has coordinate update ηg/(|g|+ε). The first-order prediction in the training batch is the dot product between g and this update. Nonlinear movement in the parameters can make the observed reward change different. No first-order approximation enters the outcome.

Qwen's document phase used PyTorch Adafactor with relative rate 4e−4 and one epoch ({min(tokens):,}–{max(tokens):,} supervised tokens per schedule). The SmolLM2 study used two epochs and Adam. The Qwen study uses its own chat template with thinking disabled. These are distinct experiments. A one-step categorical test cannot settle whether the original large-model free-response effect depends on LoRA.

The local pilot ran for {complete['elapsed']/60:.2f} minutes with PyTorch peak allocation of {complete['peak']/2**30:.2f} GiB, minimum sampled free system memory of {min(x['cpu_free_mib'] for x in memory):,.0f} MiB and maximum sampled GPU temperature of {max(x['temp_C'] for x in gpu):.0f} °C. No API use. Checks include the exact source and task hashes, document order and token counts, an Adam reference test, complete paired logits, restoration checks and offline recomputation of expected reward.

[Protocol](../QWEN_PLAN.md) · [Training code](../{read(Q/'start.json')['script']}) · [Analysis](../qwen_analysis.py) · [Cell results](cells.csv) · [Summary](analysis.json)
"""
    return text
if __name__=='__main__':
    q=ROOT/sys.argv[1]
    rows,pairs=check(q)
    if len(rows)==32:
        summary=summarize(pairs)
        text=report(q,rows,summary)
        if '--write' in sys.argv:
            put(q/'analysis.json',summary)
            writecsv(q/'cells.csv',rows)
            writecsv(q/'changes.csv',pairs)
            with (q/'RESULTS.md').open('x',encoding='utf8') as out:out.write(text)
