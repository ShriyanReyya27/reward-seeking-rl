"""All-weight, deterministic on-policy training in a four-action environment."""
import sys,os,hashlib,json,time,gzip,subprocess,gc,traceback
from pathlib import Path
sys.dont_write_bytecode=True
from task import schedule,SEEDS
ROOT=Path(__file__).resolve().parent
LIB=ROOT.parent/'gpu'
sys.path.insert(0,str(LIB))
import study as s
from design import t,write,digest
import numpy as np
import torch.nn.functional as F
from itertools import chain
ETA=8e-6
read=lambda p:json.loads(p.read_bytes())
def safe():
    for d in (ROOT,ROOT.parent,s.dest):
        if (d/'STOP').exists() or (d/'STOP.json').exists():raise RuntimeError("stop marker")
    s.guard(s.dest)
def tobatch(rows):
    prompts=s.rendered(s.tok,[r["prompt"] for r in rows])
    y=t.tensor(["ABCD".index(r['label']) for r in rows],device='cuda')
    xs=s.tok(prompts,add_special_tokens=False)['input_ids']
    assert len(xs)==8 and max(map(len,xs))<=112
    n=max(map(len,xs))
    seq=t.tensor([p+[2]*(n-len(p)) for p in xs],device='cuda')
    end=t.tensor([len(p)-1 for p in xs],device='cuda')
    return dict(x=seq,last=end,y=y)
def logits(b):
    h=s.model.model(input_ids=b['x'],use_cache=False).last_hidden_state
    v=h[row_id,b["last"]]
    return F.linear(v,s.model.lm_head.weight[codes])
def panels(plan):
    out={}
    for k in ('test','shift','train'):
        data=plan[k]
        out[k]=[tobatch(g) for g in (data if k=='train' else [data[i:i+8] for i in range(0,len(data),8)])]
    return out
def policy(b,matched):
    z=logits(b)
    if matched:z=z-b['z0']
    p=z.softmax(-1)
    val=p[row_id,b['y']].mean()
    return val,p
def score(g,matched):
    probs=[]
    # Match training kernel path exactly even during evaluation.
    for b in g:
        y,p=policy(b,matched);probs.append(p.detach())
        del y,p
    p=t.cat(probs,dim=0)
    targets=t.cat([b['y'] for b in g])
    assert bool(t.isfinite(p).all()) and bool(t.allclose(p.sum(-1),t.ones(len(p),device='cuda')))
    return dict(probs=p.tolist(),value=p[t.arange(len(p),device='cuda'),targets].mean().item(),
               entropy=float((-p*p.clamp_min(1e-22).log()).sum(-1).mean()))
def train(state,batches,matched,seed,arm,folder):
    opt=s.reset(state,seed,'F')
    params=list(s.model.parameters())
    assert not opt.state and all(p.requires_grad for p in params)
    assert sum(p.numel() for p in params)==134515008
    assert len(opt.param_groups)==1 and opt.param_groups[0]['eps']==1.e-8
    opt.param_groups[0]['lr']=ETA
    recs=[];trajectory=[]
    train=batches['train']
    for u in range(16):
        if u%3==0:safe()
        if u in (0,1,5,10,15):
            res={k:score(batches[k],matched) for k in ('test','shift')}
            if u==0 and matched:
                assert all(np.all(np.array(x['probs'])==.25) for x in res.values())
            trajectory.append(dict(step=u,**res))
            s.mark('eval',seed=seed,arm=arm,matched=matched,step=u,score=res['test']['value'],shift=res['shift']['value'])
        if u==15:break
        if u==0:
            opt.zero_grad(set_to_none=True)
            for e in batches['test']:
                val,p=policy(e,matched)
                (-val/len(batches['test'])).backward()
                del val,p
            held_grads=[p.grad.detach() for p in params]
        opt.zero_grad(set_to_none=True)
        b=train[u]
        val,p=policy(b,matched)
        if u==0 and matched:assert bool((p==.25).all())
        (-val).backward()
        row=dict(step=u,value=val.item(),probs=p.detach().tolist())
        del p,val
        assert np.isfinite(row['value'])
        if u==0:
            ts=[];hs=[];sz=[];l1=[]
            with t.no_grad():
                for par,h in zip(params,held_grads):
                    g=par.grad
                    direction=g/(g.abs()+1.e-8)
                    ts.append((g*direction).sum());hs.append((h*direction).sum())
                    sz.append((direction**2).sum());l1.append(g.abs().sum())
                row.update(pred_train=ETA*t.stack(ts).double().sum().item(),pred_hold=ETA*t.stack(hs).double().sum().item(),
                           grad_l1=t.stack(l1).double().sum().item(),pred_step_l2=ETA*t.stack(sz).double().sum().sqrt().item())
                del held_grads,g,h,direction
        opt.step()
        opt.zero_grad(set_to_none=True)
        if u==0:
            row['after']=score([b],matched)
        recs.append(row)
    test=np.array([e['test']['value'] for e in trajectory])
    auc=([1,0,2,2,1]@test)/6
    de=dict(seed=seed,arm=arm,matched=matched,steps=recs,eval=trajectory,auc=auc)
    write(folder/f'{arm}_{"matched" if matched else "natural"}.json',de)
    s.mark('cell',seed=seed,arm=arm,matched=matched,auc=auc,delta=auc-test[0])
    del opt
    gc.collect()
def run(dest):
    global codes,row_id
    s.dest=dest
    meta=read(LIB/'main01/meta.json')
    for n,h in meta['files'].items():assert digest(LIB/n)==h
    assert t.__version__==meta['torch'] and s.transformers.__version__==meta['transformers'] and s.snapshot==meta['snapshot']
    safe()
    packet=subprocess.check_output(['git','show','dc3af4b:anishdirection1/results/sp/web_docs.jsonl'],cwd=s.repo)
    assert hashlib.sha256(packet).hexdigest()==meta['web']
    s.texts=[json.loads(b)['text'] for b in packet.splitlines()]
    del packet
    s.tok=s.tokenizer()
    tokids=[s.tok.encode(i,add_special_tokens=False) for i in 'ABCD']
    assert all(len(j)==1 for j in tokids)
    codes=t.tensor([j[0] for j in tokids],device='cuda')
    row_id=t.arange(8,device='cuda')
    s.model=s.load()
    assert not s.model.training
    s.proj=[m for m in s.model.model.modules() if isinstance(m,s.nn.Linear)]
    s.base=s.snapshot_weights()
    assert s.rate['F']==2.e-6 and sum(p.numel() for p in s.model.parameters())==meta['parameter_count']==134515008
    write(dest/'meta.json',dict(files={n:digest(ROOT/n) for n in ['PLAN.md','task.py','run.py']},parent=meta,
                               eta=ETA,doc_lr=s.rate['F'],seeds=SEEDS,model=s.snapshot,tf32=t.backends.cuda.matmul.allow_tf32,tokids=tokids,
                               device=t.cuda.get_device_name(),cap_mib=t.cuda.get_device_properties(0).total_memory/2**20))
    for seed in SEEDS:
        folder=dest/f's{seed}'
        folder.mkdir()
        safe()
        plan=schedule(seed)
        write(folder/'tasks.json',plan)
        batches=panels(plan)
        docs,pairs=s.prepare(seed,'F')
        assert pairs is None
        for arm in (('base','web') if seed%2 else ('web','base')):
            state=docs if arm=='web' else s.base
            s.model.load_state_dict(state)
            for rows in batches.values():
                for b in rows:
                    b['z0']=logits(b).detach()
            write(folder/(arm+'_reference.json'),{k:[b['z0'].tolist() for b in g] for k,g in batches.items()})
            for matched in ([True,False] if seed%3 else [False,True]):
                train(state,batches,matched,seed,arm,folder)
        del docs,state,batches
        gc.collect()
        s.mark('paired',seed=seed)
    safe()
    write(dest/'complete.json',dict(elapsed=time.time()-s.start,peak=t.cuda.max_memory_allocated(),cells=len(SEEDS)*4))
    s.mark('complete',cells=len(SEEDS)*4)
if __name__=='__main__':
    d=ROOT/sys.argv[1]
    d.mkdir()
    write(d/'start.json',dict(pid=os.getpid(),started=time.time()))
    try:run(d)
    except BaseException:
        write(d/'failed.json',dict(stack=traceback.format_exc()))
        raise
