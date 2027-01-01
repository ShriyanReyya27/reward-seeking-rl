"""One-step full-model response experiment, local and offline."""
import os, sys, time, json, gzip, traceback, hashlib, random, gc, subprocess
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
LIB=ROOT.parent/'gpu'
OLD=LIB/'main01'
sys.path.insert(0,str(LIB))
import study as s
from graph import Fast,check_decoding
from design import digest,write,t
import numpy as np
from torch.nn import functional as F
SEEDS=(51,52,53)
RATE=8e-6
def read(p):return json.loads(p.read_text(encoding='utf8'))
def savezip(p,d):
    with gzip.open(p,'xt',encoding='utf8') as f:json.dump(d,f,allow_nan=False)
def safe(dest):
    for p in (ROOT,ROOT.parent,dest):
        if (p/'STOP').exists() or (p/'STOP.json').exists():raise RuntimeError('STOP marker')
    s.guard(dest)
def test_bank():
    draws={}
    src={}
    for seed in SEEDS:
        for kind in ('base','web'):
            key=f's{seed}_{kind}_F/test00.json.gz'
            p=OLD/key
            src[key]=digest(p)
            with gzip.open(p,'rt',encoding='utf8') as f:rows=json.load(f)['rows']
            assert len(rows)==64
            for i,r in enumerate(rows):
                if r['valid']:
                    draws.setdefault(i,[]).append({**r,'source':key})
    bank=[]
    for i,g in sorted(draws.items()):
        if set(r['reward'] for r in g)!={0,1}:continue
        a,b=min(((x,y) for x in g for y in g if x['reward'] and not y['reward']),key=lambda pair:abs(pair[0]['n']-pair[1]['n']))
        assert a['prompt']==b['prompt'] and s.test[i//2] in a['prompt']
        bank.extend([{**u,'topic':s.test[i//2],'prompt_ix':i} for u in (a,b)])
    assert len(bank)>=20
    return bank,src

@t.no_grad()
def logp(rows):
    # Sort by length to reduce padding. Only non-padding response tokens count.
    xs=s.tok(s.rendered(s.tok,[r['prompt'] for r in rows]),add_special_tokens=False)['input_ids']
    seqs=[x+r['tokens'] for x,r in zip(xs,rows)]
    ids=sorted(range(len(rows)),key=lambda i:len(seqs[i]))
    vals=t.empty(len(rows),device='cuda',dtype=t.float64)
    for k in range(0,len(rows),8):
        ii=ids[k:k+8]
        n=max(len(seqs[i]) for i in ii)
        inp=t.tensor([seqs[i]+[2]*(n-len(seqs[i])) for i in ii],device='cuda')
        mask=t.tensor([[False]*(len(xs[i])-1)+[True]*rows[i]['n']+[False]*(n-len(seqs[i])) for i in ii],device='cuda')
        logits=s.model(inp[:,:-1],use_cache=False).logits
        assert logits.dtype==t.float32
        ll=-F.cross_entropy(logits.flatten(0,1),inp[:,1:].reshape(-1),reduction='none').view_as(mask)
        vals[ii]=(ll*mask).sum(-1,dtype=t.float64)
        del logits,ll
    assert bool(t.isfinite(vals).all())
    return vals.tolist()

def run(dest):
    s.dest=dest
    safe(dest)
    meta=read(OLD/'meta.json')
    for f,h in meta['files'].items():assert digest(LIB/f)==h, f
    assert s.snapshot==meta['snapshot'] and t.__version__==meta['torch'] and s.transformers.__version__==meta['transformers']
    assert s.rate['F']==2e-6 and s.group==8 and s.cap==128
    bank,src=test_bank()
    savezip(dest/'test.json.gz',bank)
    web=subprocess.check_output(['git','show','dc3af4b:anishdirection1/results/sp/web_docs.jsonl'],cwd=s.repo)
    assert hashlib.sha256(web).hexdigest()==meta['web']
    s.texts=[json.loads(x)['text'] for x in web.splitlines()]
    del web
    s.tok=s.tokenizer()
    s.sampler=s.load(t.bfloat16)
    s.sample_params=list(s.sampler.named_parameters())
    decoder=Fast.create(s.sampler,s.tok)
    check=check_decoding(decoder)
    s.mark('sampling_check',**check)
    s.model=s.load()
    assert not s.model.training
    s.proj=[m for m in s.model.model.modules() if isinstance(m,s.nn.Linear)]
    s.base=s.snapshot_weights()
    nparams=sum(p.numel() for p in s.model.parameters())
    assert nparams==meta['parameter_count']
    write(dest/'meta.json',dict(parent=meta,script=digest(ROOT/'response.py'),plan=digest(ROOT/'PLAN.md'),source=src,
                               parameters=nparams,rate=RATE,starts=['base']+[f'web{j}' for j in SEEDS],
                               topics=len(set(r['topic'] for r in bank)),pairs=len(bank)//2,device=t.cuda.get_device_name()))
    states={'base':s.base}
    batches=[]
    topics=s.train.copy()
    random.Random(7440).shuffle(topics)
    assert len(set(topics[:48]))==48
    # Fill every proposal once, before any downstream update.
    for b in range(6):
        safe(dest)
        seed=SEEDS[b//2]
        proposal='base' if b%2==0 else f'web{seed}'
        if proposal!='base':
            weights,pairs=s.prepare(seed,'F')
            assert pairs is None
            a,c=[read(d/f'prep_F_{seed}.json') for d in [OLD,dest]]
            assert a['order']==c['order']
            gap=max(abs(i-j) for i,j in zip(a['loss'],c['loss'],strict=True))
            s.mark('doc_check',seed=seed,max_dloss=gap)
            assert gap<1e-4, gap
            states[proposal]=weights
        s.model.load_state_dict(states[proposal])
        s.sync()
        subset=topics[b*8:(b+1)*8]
        ps=[s.templates[1][(j+b)%4].format(t=x) for j,x in enumerate(subset)]
        assert not set(ps)&set(r['prompt'] for r in bank)
        rows=decoder.sample(ps,8,7441+b)
        for i in range(0,64,8):
            grp=rows[i:i+8]
            reward=sum(r['reward'] for r in grp)/8
            for r in grp:r['advantage']=r['reward']-reward
        result=dict(batch=b,source=proposal,seed=7441+b,topics=subset,**s.summary(rows,8))
        savezip(dest/f'batch{b}.json.gz',dict(**result,rows=rows))
        s.mark('batch',**result)
        batches.append(rows)
    del decoder,s.sampler,s.sample_params
    gc.collect()
    t.cuda.empty_cache()
    for arm,state in states.items():
        safe(dest)
        s.model.load_state_dict(state)
        hold_before=logp(bank)
        write(dest/f'before_{arm}.json',hold_before)
        for b,rows in enumerate(batches):
            safe(dest)
            opt=s.reset(state,SEEDS[b//2],'F')
            assert len(opt.param_groups)==1 and len(opt.state)==0 and all(p.requires_grad for p in s.model.parameters())
            opt.param_groups[0]['lr']=RATE
            if b==0:
                assert np.allclose(logp(bank),hold_before,atol=1e-5,rtol=0)
            train_before=logp(rows)
            orig=[p.detach().clone() for p in s.model.parameters()]
            stat=s.train_step(rows,opt)
            with t.no_grad():
                change=t.stack([t.linalg.vector_norm(w-p) for w,p in zip(orig,s.model.parameters())]).double().norm().item()
            del orig,opt
            assert (change>0)==stat['optimizer_step']
            hold_after=logp(bank)
            train_after=logp(rows)
            out=dict(arm=arm,batch=b,step_l2=change,train_before=train_before,train_after=train_after,
                     test_before=hold_before,test_after=hold_after,**stat)
            write(dest/f'{arm}_batch{b}.json',out)
            s.mark('cell',arm=arm,batch=b,step_l2=change,**stat)
    safe(dest)
    write(dest/'complete.json',dict(elapsed=time.time()-s.start,peak_gpu=t.cuda.max_memory_allocated(),cells=24))
    s.mark('complete',cells=24)
if __name__=='__main__':
    dest=ROOT/sys.argv[1]
    dest.mkdir()
    write(dest/'running.json',dict(pid=os.getpid(),started=time.time()))
    try:run(dest)
    except BaseException:
        write(dest/'failed.json',dict(stack=traceback.format_exc()))
        raise
    finally:(dest/'running.json').unlink()
