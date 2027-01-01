"""Validate the frozen confirmation independently of pilot rewards."""
import sys,math,os,json
from pathlib import Path
import numpy as np
from analyze import check,sha,parse,put,writecsv,boot,ROOT
from confirm_pool import D,OLD,read,SEEDS,init,selection,generate
from combined import logprobs
P=ROOT/'main01'
def validate():
    assert read(D/'complete.json')['cells']==32
    m=check(P)
    a=read(D/'meta.json')
    assert a['seeds']==SEEDS and a['mode']=='dense' and a['eta']==m['eta'] and a['doc_lr']==m['doc_lr']
    assert a['parent']==sha(P/'meta.json') and a['earlier']==sha(OLD/'meta.json')
    for n,h in a['files'].items():assert sha(ROOT/n)==h
    assert a['source']==sha(D/'source.json')
    src=read(D/'source.json')
    assert src['corpus']==sha(OLD/'corpus.json')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(Path.home()/'.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots'/m['model'],local_files_only=True,padding_side='left')
    texts,info,pool=init(tok)
    assert len(texts)==src['eligible_before']==9490 and src['available']==pool
    previous=[x for n in range(71,79) for x in read(OLD/f's{n}/inputs.json')]
    prior_ids={x['id'] for x in previous};prior_sequences={tuple(x['tokens']) for x in previous}
    new=[]
    data={};raw=[]
    for seed in SEEDS:
        folder=D/f's{seed}'
        rows,order,pool=selection(seed,pool,texts,tok,info)
        assert rows==read(folder/'inputs.json')
        prep=read(D/f'prep_F_{seed}.json')
        assert len(prep['loss'])==64 and np.isfinite(prep['loss']).all() and prep['order']==order
        assert set(order[:128])==set(order[128:]) and len(set(order))==128 and len(order)==256
        assert all(len(q['tokens'])==128 for q in rows)
        new.extend(rows)
        plan=generate(seed)
        assert read(folder/'tasks.json')==plan
        for arm in ['base','technical']:
            ref=read(folder/f'{arm}_reference.json')
            if arm=='base':
                assert ref['test']==read(P/f's{seed-10}/base_reference.json')['test']
            lp=logprobs(np.array(ref['test']).reshape(-1,4))
            if arm=='base':l0=lp
            H=-(lp*np.exp(lp)).sum(1).mean()
            KL=((lp-l0)*np.exp(lp)).sum(1).mean()
            for policy in ['matched','natural']:
                f=folder/f'{arm}_{policy}.json'
                rec=data[seed,arm,policy]=parse(f,seed,arm,policy=='matched',plan)
                row=dict(seed=seed,code=plan['code'],arm=arm,policy=policy,source=sha(f),natural_entropy=float(H),natural_kl=float(KL))
                for split in rec:
                    for key,v in rec[split].items():row[split+'_'+key]=float(np.mean(v))
                raw.append(row)
        print(seed,*(round(data[seed,z,p]['test']['auc'].mean()*100,5) for p in ['matched','natural'] for z in ['base','technical']),flush=True)
    ids={v['id'] for v in new};prefix={tuple(v['tokens']) for v in new}
    assert len(ids)==len(prefix)==len(new)==1024
    assert not ids & prior_ids and not prefix & prior_sequences
    return raw,data
def analyze(data):
    results=[]
    for p in ['matched','natural']:
        for split,name in [('test','auc'),('test','gain_auc'),('test','start'),('test','first'),('test','end'),('test','gain'),('shift','auc'),('shift','gain_auc'),('train','first')]:
            w,b=[np.stack([data[s,x,p][split][name] for s in SEEDS])*100 for x in ['technical','base']]
            contrast=w-b
            differences=contrast.mean(1)
            positive=int((differences>0).sum());negative=int((differences<0).sum())
            n=positive+negative
            sign_test=min(1.,2*sum(math.comb(n,i) for i in range(min(positive,negative)+1))/2**n)
            ci=boot(contrast)
            lo,hi=ci['seed']
            decision='positive' if positive>=6 and lo>0 else ('negative' if negative>=6 and hi<0 else 'inconclusive')
            row=dict(policy=p,split=split,metric=name,treatment=float(w.mean()),baseline=float(b.mean()),effect=float(contrast.mean()),
                     pair_effects=differences.tolist(),positive=positive,negative=negative,intervals=ci,
                     consistency=decision,sign_p=sign_test,substantial=abs(float(contrast.mean()))>=2.)
            results.append(row)
            if split=='test' and name in ('auc','gain_auc','end','start'):
                print(p,name,decision,round(row['effect'],5),positive,np.round(ci['seed'],5))
    return results
def get(stats,p,k='auc',split='test'):
    r,=[v for v in stats if v['policy']==p and v['split']==split and v['metric']==k]
    return r
def pretty(r,iv='seed'):
    lo,hi=r['intervals'][iv]
    return f"{r['effect']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
def render(stats,rows):
    m=get(stats,'matched')
    n=get(stats,'natural')
    a=get(stats,'natural','gain_auc')
    completed=read(D/'complete.json')
    def avg(arm,policy,key):
        return np.mean([r[key] for r in rows if r['arm']==arm and r['policy']==policy])
    text=f"""# Confirmation with independently sampled synthetic documents

**Primary matched result, {m['consistency']}.** Mean held-out reward changed by {pretty(m)} percentage points. {m['positive']} of 8 schedules favored the technical document stage. A shift of at least 2 points was defined as substantial. The observed change {'met' if m['substantial'] else 'fell below'} that threshold.

**Natural sensitivity.** The average reward effect was {pretty(n)} points ({n['consistency']}). After subtracting each arm's starting level, the effect on average gain was {pretty(a)} points ({a['consistency']}). These use the same four offered answers throughout, including when the logits are left unmodified.

## What is independent in this confirmation?

The earlier technical pilot selected the question and task family. This fixed follow-up uses eight new seeds, 81–88. Each history uses a different set of 128 synthetic passages drawn from the earlier filtered technical document corpus. All 1,024 passage IDs and all 1,024 training prefixes are unique. None appeared in any pilot document run on this technical corpus. Every pair uses a new subject ordering. The same sets of 120 training subjects and 48 held-out subjects, evaluation wording and code assignments are reused. We do not combine prior outcomes with this analysis.

Both prior training and downstream RL use all 134,515,008 parameters in SmolLM2-135M-Instruct. No adapter appears in either stage. Document training uses Adam at 2e−6 for 64 updates, batch 4. Two epochs of 128-token passages give 32,768 token positions and 32,512 next-token labels per schedule. Each RL run starts a fresh Adam optimizer at 8e−6 for 15 steps on 8 prompts each. Every arm computes the exact expected binary reward using all four categorical actions. The matched policy subtracts frozen initial logits throughout. The natural policy uses the original logits.

## New schedule results

Values in percent. Mean reward is normalized trapezoidal AUC at steps 0, 5, 10 and 15. Mean gain subtracts the step-0 level from that AUC. The shifted-code test supplies the same items with different correct letter assignments.

| Policy | Prior | Step 0 | Step 5 | Step 10 | Step 15 | Mean reward | Mean gain | Shifted-code mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|"""
    for p in ['matched','natural']:
        for x in ['base','technical']:
            text+=f"\n| {p.title()} | {x.title()} | "+" | ".join(f"{100*avg(x,p,k):.4f}" for k in ['test_start','test_at5','test_at10','test_end','test_auc','test_gain_auc','shift_auc'])+" |"
    text+="""

## Paired contrast uncertainty

Technical minus untouched, in percentage points. The 95% intervals use 30,000 paired draws resampling schedules or subjects within categories. The joint estimates resample schedules and subject IDs independently while preserving the pairing of arms. Decision rule is at least six schedules agreeing on direction with a paired schedule interval excluding zero. The exact two-sided sign p is descriptive because the four key assignments repeat.

| Outcome | Schedules | Subjects within category | Joint | Positive | Sign p |
|---|---:|---:|---:|---:|---:|"""
    for p in ['matched','natural']:
        for k,split in [('auc','test'),('gain_auc','test'),('end','test'),('auc','shift')]:
            if k=='gain_auc' and p=='matched':continue
            r=get(stats,p,k,split)
            metric='shifted AUC' if split=='shift' else dict(auc='AUC',gain_auc='gain AUC',end='final')[k]
            text+=f"\n| {p.title()} {metric} | {pretty(r)} | {pretty(r,'items')} | {pretty(r,'both')} | {r['positive']}/8 | {r['sign_p']:.4f} |"
    text+="""

| Seed | Code | Matched AUC | Natural AUC | Natural starting level | Natural gain AUC | Matched final |
|---:|---|---:|---:|---:|---:|---:|"""
    for i,s in enumerate(SEEDS):
        text+=f"\n| {s} | {generate(s)['code']} | "+" | ".join(f"{r['pair_effects'][i]:+.4f}" for r in [m,n,get(stats,'natural','start'),a,get(stats,'matched','end')])+" |"
    text+="""

## First-step gains and original probabilities

All first-step gains are percentage points. Linear predictions use the dot product of the fresh Adam update and the reward gradient on the indicated batch. Entropy and KL refer to the original conditional distribution on the four letters before matching, in nats. The matched entropy at step 0 is exactly ln 4.

| Policy | Prior | Train predicted | Train observed | Held-out predicted | Held-out observed | Entropy | KL to untreated |
|---|---|---:|---:|---:|---:|---:|---:|"""
    for p in ['matched','natural']:
        for x in ['base','technical']:
            text+=f"\n| {p.title()} | {x.title()} | "+" | ".join(f"{100*avg(x,p,k):.4f}" for k in ['other_pred_train','train_first','other_pred_hold','test_first'])+f" | {avg(x,p,'natural_entropy'):.5f} | {avg(x,p,'natural_kl'):.6f} |"
    text+=f"""

Only the routing measurement generalizes to a new set of document draws and item orders here. The study cannot identify the cause of a free-response result from a much larger model or establish a new general-purpose capability.

The eight document runs and 32 RL trajectories used the local GPU for {completed['elapsed']/60:.1f} minutes after setup. Peak PyTorch allocation was {completed['peak']/2**30:.2f} GiB. No API charges. The offline verifier reconstructs every document ID, tokenized prefix, order, task and expected reward from the saved response probabilities, and checks source hashes against the archived inputs.

[Plan](../CONFIRM_PLAN.md) · [Selection](../confirm_pool.py) · [Runner](../confirm.py) · [Verifier](../confirm_analysis.py) · [Individual cells](cells.csv) · [Contrasts](analysis.json)
"""
    return text
if __name__=='__main__':
    rows,data=validate()
    stats=analyze(data)
    text=render(stats,rows)
    if '--write' in sys.argv:
        put(D/'analysis.json',stats)
        writecsv(D/'cells.csv',rows)
        with (D/'RESULTS.md').open('x',encoding='utf8') as f:f.write(text)
