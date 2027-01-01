"""One-step, second-backbone full-weight intervention. Fully offline."""
from pathlib import Path
import sys,time,os,hashlib,json,subprocess,gc,ctypes,traceback
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
P=ROOT/'main01'
Q=ROOT/'strong01'
D=ROOT/'qwen01'
SNAPSHOT='c1899de289a04d12100db370d81485cdf75e47ca'
MODEL=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots'/SNAPSHOT
def read(p):return json.loads(p.read_bytes())
def stopped():
    return any((d/name).exists() for d in [D,ROOT,ROOT.parent,P,Q] for name in ['STOP','STOP.json','failed.json'])
def wait():
    deadline=time.time()+70*60
    while not stopped() and time.time()<deadline:
        if (Q/'complete.json').exists():
            assert read(P/'complete.json')['cells']==32 and read(Q/'complete.json')['cells']==16
            print('Higher-rate sensitivity complete. Waiting to release GPU resources.',flush=True)
            time.sleep(14)
            return
        time.sleep(8)
    raise RuntimeError('Check previous training. Did not launch Qwen')
if __name__=='__main__':wait()
START=time.time()
sys.path.insert(0,str(ROOT.parent/'gpu'))
from design import t,guard,write,digest,append
from safetensors import safe_open
from transformers import AutoTokenizer,AutoConfig,AutoModelForCausalLM
from task import schedule
from torch.nn import functional as F
import numpy as np
DOC=4.e-4
ETA=8.e-6
EPS=1.e-8
SEEDS=[71,72,73,74]
def log(event,**info):
    d=dict(elapsed=time.time()-START,event=event,**info)
    append(D/'events.jsonl',d)
    print(json.dumps(d),flush=True)
def memory():
    m=(ctypes.c_ulonglong*8)()
    m[0]=64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m[2]/2**20
def safe(startup=False):
    if stopped():raise RuntimeError('stop')
    if time.time()-START>900:raise TimeoutError("Elapsed > 15 minutes after collection began")
    guard(D)
    for i in range(5):
        free,total=t.cuda.mem_get_info()
        available=(free+t.cuda.memory_reserved())/2**20
        cpu=memory()
        if available>8250 and cpu>(2200 if startup else 1150):
            append(D/'memory.jsonl',dict(timestamp=time.time(),cpu_free_mib=cpu,usable_gpu_mib=available,peak=t.cuda.max_memory_allocated()))
            return
        log('low_memory',gpu=available,cpu=cpu)
        t.cuda.empty_cache()
        time.sleep(12)
    raise MemoryError('Insufficient headroom for local pilot')
@t.no_grad()
def apply_step(params):
    # Stream the first Adam update, reusing each gradient chunk as a reversible weight backup.
    vals=[]
    for w in params:
        assert w.requires_grad and w.grad is not None and w.is_contiguous() and w.dtype==t.float32
        x=w.view(-1);g=w.grad.view(-1)
        for start in range(0,x.numel(),2**22):
            z=g[start:start+2**22];v=x[start:start+2**22]
            delta=z.div(z.abs().add_(EPS)).mul_(-ETA)
            vals.append(t.stack([-(delta*z).sum(),delta.square().sum()]))
            z.copy_(v);v.add_(delta)
    pred,sq=t.stack(vals).double().sum(0).tolist()
    assert 0<pred<1e6 and 0<sq<1e5
    return dict(pred=pred,step_l2=sq**.5)
@t.no_grad()
def restore(params):
    for w in params:w.copy_(w.grad);w.grad=None
def sanity():
    base=t.tensor([1.,-2.,0.,3.,0.,.02,.07,-.03],device='cuda')
    g=t.tensor([1.,0.,2.,-3.,-1.e-15,1.e-8,-1.e-9,4.e-6],device='cuda')
    p=t.nn.Parameter(base.clone());w=t.nn.Parameter(base.clone())
    p.grad=g.clone();w.grad=g.clone()
    opt=t.optim.Adam([p],lr=ETA,eps=EPS,fused=True)
    opt.step();apply_step([w])
    err=(p-w).abs().max().item()
    assert err<1.e-7
    restore([w]);assert t.equal(w,base)
    return err
@t.no_grad()
def reset_model():
    with safe_open(str(MODEL/'model.safetensors'),framework='pt',device='cpu') as fp:
        source=set(fp.keys())
        assert set(model.state_dict())==source
        for name,p in model.named_parameters():
            saved=fp.get_tensor(name)
            assert p.shape==saved.shape and saved.dtype==t.bfloat16
            for a,b in zip(p.flatten().split(2**22),saved.flatten().split(2**22),strict=True):a.copy_(b)
        assert model.lm_head.weight is model.model.embed_tokens.weight
        h=hashlib.sha256()
        for chunk in fp.get_tensor('lm_head.weight').flatten().split(2**22):h.update(chunk.view(t.uint8).numpy().tobytes())
        assert h.hexdigest()=='8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6'
def doc_train(seed):
    opt=t.optim.Adafactor(params,lr=DOC,eps=(1.e-30,1.e-3),foreach=False,weight_decay=0.)
    order=read(P/f'prep_F_{seed}.json')['order'][:128]
    assert len(set(order))==128
    xx=tok([texts[i] for i in order],truncation=True,max_length=128,add_special_tokens=False)['input_ids']
    assert min(map(len,xx))>1
    results=[]
    start=time.time()
    for step in range(32):
        if step%4==0:safe()
        current=xx[4*step:4*step+4]
        total=sum(len(q)-1 for q in current)
        loss_sum=0.
        opt.zero_grad(set_to_none=True)
        for half in [current[:2],current[2:]]:
            x=t.tensor([z+[tok.eos_token_id]*(128-len(z)) for z in half],device='cuda')
            y=t.tensor([z[1:]+[-100]*(128-len(z)) for z in half],device='cuda')
            with t.autocast('cuda',dtype=t.bfloat16):
                logits=model(input_ids=x[:,:-1],use_cache=False).logits
                loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum')/total
            loss.backward()
            loss_sum+=loss.detach().item()
            del logits,loss
        assert all(p.grad is not None for p in params) and np.isfinite(loss_sum)
        opt.step();opt.zero_grad(set_to_none=True)
        row=dict(step=step,loss=loss_sum,tokens=total)
        append(D/f'{seed}_doc.jsonl',row)
        results.append(row)
        if step%8==7:log('doc',seed=seed,step=step,loss=loss_sum,elapsed_doc=time.time()-start)
    del opt
    gc.collect();t.cuda.empty_cache()
    write(D/f'{seed}_doc_complete.json',dict(order=order,lengths=list(map(len,xx)),steps=results))
def encode(rows):
    messages=[[dict(role='user',content=r['prompt'])] for r in rows]
    rendered=[tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False) for msg in messages]
    assert all('<think>\n\n</think>' in p for p in rendered)
    xx=tok(rendered,add_special_tokens=False)['input_ids']
    n=max(map(len,xx))
    assert n<=128 and len(rows)==8
    x=t.tensor([p+[tok.eos_token_id]*(n-len(p)) for p in xx],device='cuda')
    end=t.tensor([len(p)-1 for p in xx],device='cuda')
    y=t.tensor([ord(r['label'])-65 for r in rows],device='cuda')
    return x,end,y
def logits(batch):
    x,end,_=batch
    h=model.model(input_ids=x,use_cache=False).last_hidden_state
    return F.linear(h[ix,end],model.lm_head.weight[codes])
def evaluate(batches):
    return {k:t.stack([logits(b).detach() for b in g]) for k,g in batches.items()}
def measure(seed,arm,folder,batches):
    safe()
    base=evaluate(batches)
    assert all(bool(t.isfinite(y).all()) for y in base.values())
    write(folder/f'{arm}_before.json',{k:v.tolist() for k,v in base.items()})
    for matched in (True,False):
        for i,batch in enumerate(batches['train']):
            safe();model.zero_grad(set_to_none=True)
            curr=logits(batch)
            gap=(curr.detach()-base['train'][i]).abs().max().item()
            assert gap<1.e-7,gap
            act=curr-base['train'][i] if matched else curr
            pr=act.softmax(-1)
            if matched:assert bool((pr==.25).all())
            loss=-pr[ix,batch[2]].mean()
            loss.backward()
            del loss,pr,act,curr
            stats=apply_step(params)
            vals=evaluate(batches)
            restore(params)
            with t.no_grad():
                err=(logits(batch)-base['train'][i]).abs().max().item()
            assert err<1.e-7 and all(bool(t.isfinite(y).all()) for y in vals.values())
            row=dict(seed=seed,arm=arm,batch=i,matched=matched,gap=gap,restored=err,**stats,after={k:v.tolist() for k,v in vals.items()})
            write(folder/f'{arm}_{"matched" if matched else "natural"}_{i}.json',row)
            log('probe',seed=seed,arm=arm,matched=matched,batch=i,**stats)
def main():
    global codes,ix,tok,model,params,texts
    t.cuda.set_per_process_memory_fraction(.68)
    safe(startup=True)
    err=sanity()
    meta=read(P/'meta.json')
    packet=subprocess.check_output(['git','show','dc3af4b:anishdirection1/results/sp/web_docs.jsonl'],cwd=ROOT.parents[1]/'rhys-direction-publish')
    assert hashlib.sha256(packet).hexdigest()==meta['parent']['web']
    texts=[json.loads(x)['text'] for x in packet.splitlines()]
    del packet
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    ids=[tok.encode(i,add_special_tokens=False) for i in 'ABCD']
    assert all(len(v)==1 for v in ids)
    codes=t.tensor([v[0] for v in ids],device='cuda')
    ix=t.arange(8,device='cuda')
    cfg=AutoConfig.from_pretrained(MODEL,local_files_only=True)
    cfg.dtype=t.float32
    assert cfg.tie_word_embeddings
    with t.device('cuda'):model=AutoModelForCausalLM.from_config(cfg,dtype=t.float32).eval()
    model.requires_grad_(True)
    params=list(model.parameters())
    n=sum(w.numel() for w in params)
    assert all(w.dtype==t.float32 and w.device.type=='cuda' for w in params) and n==596049920
    write(D/'meta.json',dict(files={n:digest(ROOT/n) for n in ['QWEN_PLAN.md',Path(__file__).name,'task.py']},
            doc_lr=DOC,eta=ETA,adam_eps=EPS,optimizer_error=err,model=SNAPSHOT,parameter_count=n,
            torch=t.__version__,tf32=t.backends.cuda.matmul.allow_tf32,
            gpu=t.cuda.get_device_name(),web=meta['parent']['web'],seeds=SEEDS,tokids=ids))
    log('ready',params=n,adam_error=err)
    for seed in SEEDS:
        safe();folder=D/f's{seed}';folder.mkdir()
        plan=schedule(seed)
        assert plan==read(P/f's{seed}/tasks.json')
        write(folder/'tasks.json',plan)
        batches={'train':[encode(g) for g in plan['train'][:2]]}
        for k in ('test','shift'):batches[k]=[encode(plan[k][i:i+8]) for i in range(0,48,8)]
        reset_model()
        measure(seed,'base',folder,batches)
        doc_train(seed)
        measure(seed,'web',folder,batches)
        log('paired',seed=seed)
    write(D/'complete.json',dict(elapsed=time.time()-START,peak=t.cuda.max_memory_allocated(),cells=32))
if __name__=='__main__':
    D.mkdir()
    write(D/'start.json',dict(time=START,script=Path(__file__).name))
    try:main()
    except BaseException:write(D/'failed.json',dict(stack=traceback.format_exc()));raise
