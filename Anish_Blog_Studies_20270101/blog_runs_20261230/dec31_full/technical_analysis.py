"""Offline technical-document results on the archived routing schedules."""
from analyze import check,sha,read,parse,put,writecsv,boot,ROOT
from task import SEEDS,schedule
from technical_docs import select
from combined import logprobs
from pathlib import Path
from random import Random
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from transformers import AutoTokenizer
import numpy as np
import sys
D=ROOT/'technical01'
P=ROOT/'main01'
COMPS=(('technical','base'),('technical','web'),('web','base'))
def records():
    m=check(P)
    assert read(P/'complete.json')['cells']==32
    meta=read(D/'meta.json')
    assert meta['seeds']==SEEDS and meta['eta']==m['eta'] and meta['doc_lr']==m['doc_lr']
    assert meta['parent']==sha(P/'meta.json') and meta['corpus']==sha(D/'corpus.json')
    for name,h in meta['files'].items():assert sha(ROOT/name)==h
    texts,info=select()
    assert info==read(D/'corpus.json') and len(texts)==9490
    # Training uses the full Transformers tokenizer. Reading tokenizer.json alone
    # merges repeated spaces that its configured pre-tokenizer splits.
    tok=AutoTokenizer.from_pretrained(Path.home()/'.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots'/m['model'],local_files_only=True,padding_side='left')
    seen={};cells={};raw=[]
    for s in SEEDS:
        f=D/f's{s}'
        if not (f/'technical_matched.json').exists():continue
        plan=schedule(s)
        assert read(f/'tasks.json')==read(P/f's{s}/tasks.json')==plan
        prep=read(D/f'prep_F_{s}.json')
        assert len(prep['loss'])==64 and np.isfinite(prep['loss']).all()
        rng=Random(s)
        group=rng.sample(range(len(texts)),300)
        seq=tok([texts[i] for i in group],add_special_tokens=False)['input_ids']
        lookup={i:v[:128] for i,v in zip(group,seq) if len(v)>=128}
        valid=list(lookup)[:128]
        expected=[]
        for _ in range(2):
            rng.shuffle(valid)
            expected.extend(valid)
        assert prep['order']==expected
        assert read(f/'inputs.json')==[dict(index=i,id=info['ids'][i],tokens=lookup[i]) for i in expected[:128]]
        seen[s]=set(valid)
        for a,dir_ in [('base',P),('web',P),('technical',D)]:
            path=dir_/f's{s}/{a}_matched.json'
            rec=cells[s,a]=parse(path,s,a,True,plan)
            z=logprobs(np.array(read(path.parent/f'{a}_reference.json')['test']).reshape(-1,4))
            if a=='base':ref=z
            kl=((z-ref)*np.exp(z)).sum(-1).mean()
            entropy=-(z*np.exp(z)).sum(-1).mean()
            row=dict(seed=s,arm=a,code=plan['code'],sha256=sha(path),natural_entropy=float(entropy),natural_kl=float(kl))
            for k in rec:
                for key,x in rec[k].items():row[k+'_'+key]=float(np.mean(x))
            raw.append(row)
        print(s,*(round(100*float(np.mean(cells[s,a]['test']['auc'])),4) for a in ['base','web','technical']))
    return cells,raw,seen
def compare(cells):
    output=[]
    for a,b in COMPS:
        for k,m in [('test','auc'),('test','end'),('test','first'),('train','first'),('shift','auc')]:
            x,y=[100*np.stack([cells[s,v][k][m] for s in SEEDS]) for v in (a,b)]
            z=x-y
            diff=z.mean(1)
            p=int((diff>0).sum());n=int((diff<0).sum())
            ci=boot(z)
            lo,hi=ci['seed']
            label='amplification' if p>=6 and lo>0 else 'suppression' if n>=6 and hi<0 else 'inconclusive'
            output.append(dict(arm=a,reference=b,split=k,metric=m,mean=float(z.mean()),per_schedule=diff.tolist(),
                         positive=p,negative=n,intervals=ci,label=label,substantial=abs(float(z.mean()))>=2.))
            if k=='test' and m=='auc':print(a,b,label,round(z.mean(),4),np.round(ci['seed'],4),p)
    return output
def find(stats,a,b,k='test',m='auc'):
    r,=[r for r in stats if r['arm']==a and r['reference']==b and r['split']==k and r['metric']==m]
    return r
def fmt(r,interval='seed'):
    lo,hi=r['intervals'][interval]
    return f"{r['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
def report(stats,rows,seen):
    t=read(D/'complete.json')
    m=find(stats,'technical','base')
    w=find(stats,'technical','web')
    unique=len(set.union(*seen.values()))
    assert len(seen)==8 and all(len(v)==128 for v in seen.values())
    overlaps=[len(seen[i]&seen[j]) for i in SEEDS for j in SEEDS if i<j]
    def value(a,k):return np.mean([r[k] for r in rows if r['arm']==a])
    text=f"""# Synthetic technical documents before all-weight RL

**Result, {m['label']}.** Relative to the untouched model, the extra held-out mean reward after technical documents was {fmt(m)} percentage points, positive in {m['positive']} of 8 paired schedules. Relative to equal-volume FineWeb adaptation the difference was {fmt(w)} points. Both phases update every model parameter directly.

## Prior material

The team’s archived synthetic control collection contains 10,000 technical documents about topics such as data-center cooling, infrastructure and storage. We retained the 9,993 originally marked for inclusion and excluded 503 whose full text mentioned grading, score, reward, reinforcement learning, classification or the downstream categories under the fixed text rule. That leaves 9,490 possible passages. The manifest lists every source ID, exclusion and the exact regular expression. The model received only the text.

Each matched schedule selected 128 distinct passages, each truncated to 128 tokens. Across eight schedules there were {unique} unique documents, with {min(overlaps)}–{max(overlaps)} shared documents between any pair. Two epochs gave 64 Adam updates, 256 passage presentations and 32,768 token positions per schedule. The next-token loss used 32,512 labels per schedule. Across eight histories this amounts to 262,144 token positions and 260,096 supervised labels. The earlier study used the same amount of web text. Both priors used rate 2e−6 and a fresh downstream optimizer.

## Held-out trajectories

Train on 120 subjects using the exact expected routing reward under the four-letter policy. Every prompt starts at 25% per letter after subtracting its frozen initial logits. Evaluate the correct-letter probability on 48 new subjects using a new wording and the same category key. The second evaluation cyclically reassigns the letters in the key. Each RL schedule runs 15 fresh Adam steps at 8e−6, batch 8. Values in percent, mean over 8 schedules. AUC integrates steps 0, 5, 10 and 15 by trapezoid and divides by 15.

| Prior | Start | Step 5 | Step 10 | Step 15 | AUC | Shifted-code AUC |
|---|---:|---:|---:|---:|---:|---:|"""
    for a in ['base','web','technical']:
        text+=f"\n| {a.title()} | "+" | ".join(f"{100*value(a,k):.3f}" for k in ['test_start','test_at5','test_at10','test_end','test_auc','shift_auc'])+" |"
    text+="""

## Web and synthetic controls

Effects in percentage points, with paired 95% intervals. Resampling draws 8 schedules with replacement, then separately resamples within the 4 categories of held-out subjects. The joint interval samples both. The sign rule requires agreement in 6 or more schedules and a schedule interval excluding zero. We call an effect substantial at 2 percentage points. Reuse of the same coding keys and subjects limits extrapolation.

| Contrast | Schedule CI | Item CI | Joint CI | Positive |
|---|---:|---:|---:|---:|"""
    for a,b in COMPS:
        r=find(stats,a,b)
        text+=f"\n| {a.title()} − {b} | {fmt(r)} | {fmt(r,'items')} | {fmt(r,'both')} | {r['positive']}/8 |"
    text+="""

| Seed | Technical − untreated | Technical − web | Web − untreated |
|---:|---:|---:|---:|"""
    for j,s in enumerate(SEEDS):
        text+=f"\n| {s} | "+" | ".join(f"{find(stats,a,b)['per_schedule'][j]:+.4f}" for a,b in COMPS)+" |"
    text+="""

## First step and natural starting distributions

The reward gradient measured in the training batch predicts the first Adam step. The held-out gradient predicts the resulting change on unseen items to first order. Predicted and observed changes are percentage points. KL and entropy are over original conditional letter probabilities in nats, measured before matching. During the matched experiment, starting entropy is exactly ln 4.

| Prior | Training predicted | Training observed | Held-out predicted | Held-out observed | Entropy | KL to untreated |
|---|---:|---:|---:|---:|---:|---:|"""
    for a in ['base','web','technical']:
        text+=f"\n| {a.title()} | "+" | ".join(f"{100*value(a,k):.4f}" for k in ['other_pred_train','train_first','other_pred_hold','test_first'])+f" | {value(a,'natural_entropy'):.5f} | {value(a,'natural_kl'):.5f} |"
    text+=f"""

This terminal follow-up measures one synthetic-document corpus on SmolLM2-135M-Instruct, with the same routing tasks as the other variants. It cannot by itself resolve the cause of a larger free-response effect. Natural-policy training was omitted here to keep a single primary paired comparison. The two comparison groups use the archived main01 logs.

Resource use was {t['elapsed']/60:.1f} minutes of local GPU time after setup, {t['peak']/2**30:.2f} GiB peak PyTorch allocation and zero API cost. Verification repeats passage selection, tokenization, model and source checks, downstream schedule reconstruction and evaluation from raw action probabilities.

[Protocol](../SYNTHETIC_PLAN.md) · [Selection](../technical_docs.py) · [Runner](../technical.py) · [Verifier](../technical_analysis.py) · [Corpus manifest](corpus.json) · [Contrasts](analysis.json) · [Individual cells](cells.csv)
"""
    return text
if __name__=='__main__':
    data,rows,seen=records()
    if (D/'complete.json').exists():
        assert read(D/'complete.json')['cells']==8 and len(rows)==24
        stats=compare(data)
        text=report(stats,rows,seen)
        if '--write' in sys.argv:
            put(D/'analysis.json',stats)
            writecsv(D/'cells.csv',rows)
            with (D/'RESULTS.md').open('x',encoding='utf8') as f:f.write(text)
