"""Audit raw fixed-proposal teacher-forced contrasts without torch, network, or API keys."""
from pathlib import Path
import csv, gzip, json, hashlib, sys
import numpy as np

root=Path(__file__).resolve().parent
old=root.parent/"gpu"/"main01"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    if p.suffix=='.gz':
        with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
    return json.loads(p.read_text(encoding='utf8'))
def out(f,text):
    with f.open('x',encoding='utf8') as h:h.write(text)
def check(r):
    assert r['n']==len(r['tokens'])<=128
    assert bool(r['finished'])==(r['tokens'][-1]==2)
    assert bool(r['valid'])==(r['finished'] and bool(r['response']))
    assert r['reward']==int(r['valid'] and r['response'].rstrip(" *_)\"'").endswith('?'))
def fmt(n,d=4):return f"{n:+.{d}f}"
def mean(x):return float(np.mean(x))
def main(folder,save):
    d=root/folder
    assert not (d/'failed.json').exists()
    settings=read(d/'meta.json')
    complete=read(d/'complete.json')
    assert complete['cells']==24 and settings['rate']==8e-6
    assert settings['plan']==digest(root/'PLAN.md') and settings['script']==digest(root/'response.py')
    assert settings['parent']==read(old/'meta.json')
    for key,h in settings['source'].items():assert digest(old/key)==h
    for name,h in settings['parent']['files'].items():assert digest(old.parent/name)==h
    assert settings['starts']==['base','web51','web52','web53']
    docs=[]
    for seed in (51,52,53):
        x,y=[read(f/f'prep_F_{seed}.json') for f in (old,d)]
        assert x['order']==y['order'] and len(x['order'])==256
        delta=float(np.abs(np.subtract(x['loss'],y['loss'])).max())
        assert delta<1e-4
        docs.append(delta)
    bank=read(d/'test.json.gz')
    topics=[]
    for a,b in zip(bank[::2],bank[1::2]):
        check(a);check(b)
        assert a['valid'] and b['valid'] and a['reward']==1 and b['reward']==0
        assert a['prompt']==b['prompt'] and a['topic']==b['topic']
        topics.append(a['topic'])
        candidates=[read(old/p)['rows'][a['prompt_ix']] for p in settings['source']]
        for r in (a,b):
            assert r['tokens']==read(old/r['source'])['rows'][r['prompt_ix']]['tokens']
        assert abs(a['n']-b['n'])==min(abs(x['n']-y['n']) for x in candidates for y in candidates if x['valid'] and x['reward'] and y['valid'] and not y['reward'])
    assert len(topics)==settings['pairs'] and len(set(topics))==settings['topics']
    n=np.array([r['n'] for r in bank])
    batches=[read(d/f'batch{i}.json.gz') for i in range(6)]
    assert len(set(t for b in batches for t in b["topics"]))==48
    assert not set(topics).intersection(t for b in batches for t in b['topics'])
    cellrows=[]
    per={}
    for j,b in enumerate(batches):
        assert b['seed']==7441+j and b['source']==('base' if j%2==0 else f'web{51+j//2}')
        assert b['batch']==j and len(b['rows'])==64
        for r in b['rows']:check(r)
        for i in range(0,64,8):
            g=b['rows'][i:i+8]
            assert len(set(r['prompt'] for r in g))==1
            assert b['topics'][i//8] in g[0]['prompt']
            mu=mean([r['reward'] for r in g])
            assert all(r['advantage']==r['reward']-mu for r in g)
        rr=np.array([r['reward'] for r in b['rows']]).reshape(8,8)
        assert int((np.ptp(rr,axis=1)>0).sum())==b['mixed']
        adv=np.array([r['advantage'] for r in b['rows']])
        for start in settings['starts']:
            c=read(d/f'{start}_batch{j}.json')
            assert c['arm']==start and c['batch']==j and c['test_before']==read(d/f'before_{start}.json')
            assert c['optimizer_step']==bool(b['mixed']) and c['step_l2']>0
            assert np.isclose(np.sum(adv**2),c['squared_advantages'])
            held=np.subtract(c['test_after'],c['test_before'])
            delta=np.subtract(c['train_after'],c['train_before'])
            assert len(held)==len(bank) and len(delta)==64 and np.all(np.isfinite(held)) and np.all(np.isfinite(delta))
            def pair(y):return y[::2]-y[1::2]
            # Replicate batch objective on all 64 completions, including zero advantages.
            reward_step=mean(adv*delta)
            pair_step=pair(held)
            pairstep_tok=pair(held/n)
            vals=dict(held=pair_step,per_token=pairstep_tok,train=np.full_like(pair_step,reward_step),
                      norm=np.full_like(pair_step,c['step_l2']),per_norm=pair_step/c['step_l2'])
            per[start,j]=vals
            cellrows.append(dict(start=start,batch=j,source=b['source'],mixed=b['mixed'],
                                 train_reward=b['reward'],start_margin=mean(pair(np.array(c['test_before']))),
                                 question_shift=mean(held[::2]),other_shift=mean(held[1::2]),
                                 **{k:mean(v) for k,v in vals.items()}))
    # Resample evaluation topics and training batches, retaining both prompts when a topic is drawn.
    # The three document starts share a control and prompts. Average them before resampling.
    draws=10000
    rng=np.random.default_rng(90912)
    ids,topicids=np.unique(topics,return_inverse=True)
    tw=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),draws)[:,topicids].astype(float)
    tw/=tw.sum(axis=1,keepdims=True)
    bw=np.zeros((draws,6))
    for offset in (0,1):bw[:,offset::2]=rng.multinomial(3,[1/3]*3,draws)/6
    stats={}
    for metric in per['base',0]:
        a=np.asarray([[per[x,i][metric] for i in range(6)] for x in settings['starts']])
        dif=a[1:]-a[0]
        pooled=dif.mean(axis=0)
        ci=np.percentile(np.einsum('ti,ij,tj->t',bw,pooled,tw),[2.5,97.5])
        seeddeltas=dif.mean(axis=(1,2))
        sourcegaps=[mean(pooled[i::2]) for i in (0,1)]
        stats[metric]=dict(base=mean(a[0]),web=mean(a[1:]),gap=mean(dif),by_document=seeddeltas.tolist(),
                           by_source=sourcegaps,by_batch=pooled.mean(axis=1).tolist(),ci=ci.tolist(),
                           passes=bool(min(seeddeltas)>0 and min(sourcegaps)>0 and ci[0]>0))
    # Additional descriptive checks after inspecting bank lengths. Exclude pairs with
    # larger differences. Independently exclude self-sourced document updates.
    near=np.abs(n[::2]-n[1::2])<=8
    held=np.asarray([[per[x,i]['held'] for i in range(6)] for x in settings['starts']])
    self_gap=held[1:]-held[0]
    offdiag=np.array([[b['source']!=a and b['source']!='base' for b in batches] for a in settings['starts'][1:]])
    adam_bound=settings['rate']*float(np.sqrt(settings['parameters']))
    assert max(r['norm'] for r in cellrows)<adam_bound+1e-5
    checks=dict(pairs=len(topics),topics=len(ids),mean_absolute_token_gap=mean(abs(n[::2]-n[1::2])),
                adam_l2_bound=adam_bound,
                within_eight_n=int(near.sum()),within_eight_gap=mean(self_gap[:,:,near]),
                offdiag_gap=mean(self_gap[offdiag]),offdiag_n=int(offdiag.sum()),
                max_document_loss_discrepancy=max(docs),mixed=sum(b['mixed'] for b in batches),
                train_replies=384,completed_steps=len(cellrows),elapsed=complete['elapsed'],
                peak_GiB=complete['peak_gpu']/2**30,peak_sampled_C=max(json.loads(line)['temp_C'] for line in (d/'gpu.jsonl').read_text().splitlines()))
    m=stats['held']
    msg='met' if m['passes'] else 'did not meet'
    head=['# Full-weight first-step response to identical free replies','',
          f"The document-trained starts {msg} the prewritten rule for amplification. The held-out log likelihood contrast moved by {fmt(m['base'])} nats for the untouched model and {fmt(m['web'])} nats for the three document starts on average. The paired gap was **{fmt(m['gap'])} nats** [{fmt(m['ci'][0])}, {fmt(m['ci'][1])}].",'',
          f"The diagnostic compares the increase in likelihood of a question-ending answer with that of a length-matched alternative to the same prompt. The test set has {len(topics)} eligible prompts out of 64 across {len(ids)} topics. The paired replies differ in length by {checks['mean_absolute_token_gap']:.1f} tokens on average. A shift on these fixed candidates does not directly measure free-generation reward.",'',
          '| Measurement | Untouched | Web full | Gap | 95% interval |','|---|---:|---:|---:|---:|']
    for metric,label in [('held','Held-out relative shift, nats'),('per_token','Held-out relative shift, nats per token'),('train','Training advantage × sequence shift'),('norm','Update L2 norm'),('per_norm','Held-out shift per unit of update norm')]:
        z=stats[metric]
        h=6 if metric in ('per_token','norm','train') else 4
        head.append(f"| {label} | {z['base']:.{h}f} | {z['web']:.{h}f} | {fmt(z['gap'],h)} | [{fmt(z['ci'][0],h)}, {fmt(z['ci'][1],h)}] |")
    head+=['',f"Fresh Adam with no weight decay has first-step update −ηg/(|g| + ε) per parameter, ignoring rounding. Its L2 norm is bounded by η√d = {adam_bound:.5f} here. The two means use {100*stats['norm']['base']/adam_bound:.2f}% and {100*stats['norm']['web']/adam_bound:.2f}% of that bound. Similar lengths still allow different directions or effects on the output distribution.",'','## Variation across starts and batches','',
           '- Document seeds 51, 52 and 53 gave gaps of '+', '.join(fmt(x) for x in m['by_document'])+' nats.',
           '- Batches proposed by the untouched model and by document models gave gaps of '+', '.join(fmt(x) for x in m['by_source'])+' nats, respectively.',
           '- The six individual batch gaps were '+', '.join(fmt(x) for x in m['by_batch'])+' nats.','',
           f"Two exploratory checks were added after inspecting answer lengths. On the {checks['within_eight_n']} pairs within eight generated tokens of one another, the gap was {fmt(checks['within_eight_gap'])} nats. When both starts scored updates proposed by a third model, the gap was {fmt(checks['offdiag_gap'])} nats across {checks['offdiag_n']} paired comparisons.",'',
           f"All 24 optimizer steps used fresh Adam from their assigned starting weights. The six batches contained 384 newly sampled replies to 48 distinct topics, with both reward outcomes present on {checks['mixed']} of 48 prompts. The group-centered advantages were verified against the raw replies. Maximum absolute document-loss discrepancy from main01 was {max(docs):.4g}.",'',
           "The 95% intervals resample held-out topics and update batches within source, averaging the three document starts before resampling. They describe variability among these small sets of prompts and batches. Model and document-seed uncertainty remain. Fixed replies involve off-policy gradients, and a difference in initial model function is intrinsic to the full-weight intervention. The behavioral question still requires free-running trials. This small-model diagnostic cannot identify a universal mechanism in large models.",'',
           f"Local run duration {complete['elapsed']/60:.1f} minutes. Peak Torch allocation {checks['peak_GiB']:.2f} GiB. Highest sampled GPU temperature {checks['peak_sampled_C']:.0f} °C.",'',
           '[Protocol](../PLAN.md) · [Per-batch results](cells.csv) · [Statistics](stats.json) · [Raw event log](events.jsonl)','']
    report='\n'.join(head)
    print(report)
    if save:
        with (d/'cells.csv').open('x',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=cellrows[0].keys())
            w.writeheader()
            w.writerows(cellrows)
        out(d/'stats.json',json.dumps(dict(checks=checks,stats=stats),indent=2,allow_nan=False))
        out(d/'RESULTS.md',report)
if __name__=='__main__':main(sys.argv[1],'--save' in sys.argv)
