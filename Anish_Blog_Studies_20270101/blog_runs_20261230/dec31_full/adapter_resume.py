"""Same-routing positive control for retained LoRA and merged starts."""
from pathlib import Path
import os,sys,time,traceback,gc,hashlib,subprocess
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parent
P=R/'main01';Q=R/'strong01';J=R/'qwen01'
D=R/'adapter01'
def wait():
    deadline=time.time()+80*60
    while time.time()<deadline:
        for f in (R,R.parent,P,Q,J):
            if any((f/n).exists() for n in ['STOP','STOP.json','failed.json']):
                raise RuntimeError('Check prior status before adapter comparison')
        if (J/'complete.json').exists():
            print('Qwen collection complete. Waiting for GPU release.',flush=True)
            time.sleep(14)
            return
        time.sleep(8)
    raise TimeoutError('Awaiting previous experiments')
if __name__=='__main__':
    assert (J/'failed.json').is_file() and not (J/'complete.json').exists()
    assert (J/'s71/web_natural_1.json').is_file() and not (J/'s72/base_before.json').exists()
    assert not D.exists()
    print('Starting after verified Qwen interruption, preserving partial records.',flush=True)
import run as r
from run import s,t,read,write,digest,SEEDS,schedule,panels,score,policy,logits,np,safe
from analyze import check
ARMS=['fresh','retained','reset','dense']
RATE=1.6e-4
def factors():
    return [(m.parametrizations.weight[0].A.detach(),m.parametrizations.weight[0].B.detach()) for m in s.proj]
def hash_pairs(pairs):
    h=hashlib.sha256()
    for a,b in pairs:
        assert a.dtype==b.dtype==t.float32 and a.shape[0]==b.shape[1]==8
        h.update(a.cpu().numpy().tobytes())
        h.update(b.cpu().numpy().tobytes())
    return h.hexdigest()
def train(seed,batches,folder,arm,pairs,docs,initial,retained,expected):
    safe()
    matched=True
    ETA=r.ETA if arm=='dense' else RATE
    mode='F' if arm=='dense' else 'L'
    opt=s.reset(docs if arm in ['reset','dense'] else s.base,seed,mode,pairs if arm=='retained' else None)
    params=[p for p in s.model.parameters() if p.requires_grad]
    assert not opt.state and all(p.requires_grad for p in params)
    assert sum(p.numel() for p in params)==(134515008 if mode=='F' else sum(a.numel()+b.numel() for a,b in pairs))
    if mode=='L':
        assert len(params)==2*len(s.proj)
        assert {id(p) for p in params}=={id(f) for m in s.proj for f in m.parametrizations.weight[0].parameters()}
        start_hash=hash_pairs(factors())
        assert start_hash==(retained if arm=='retained' else initial)
    else:start_hash=None
    assert len(opt.param_groups)==1 and opt.param_groups[0]['eps']==1.e-8
    opt.param_groups[0]['lr']=ETA
    for g in batches.values():
        for b in g:b['z0']=logits(b).detach()
    ref={k:[b['z0'].tolist() for b in g] for k,g in batches.items()}
    write(folder/f'{arm}_reference.json',ref)
    target=expected.setdefault('base' if arm=='fresh' else 'web',ref)
    diff=max(abs(np.array(ref[k])-np.array(target[k])).max() for k in ref)
    assert diff==0,diff
    write(folder/f'{arm}_start.json',dict(seed=seed,arm=arm,hash=start_hash,lr=ETA,params=sum(p.numel() for p in params),gap=float(diff)))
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
def study(dest):
    s.dest=dest
    meta=check(P)
    assert read(P/'complete.json')['cells']==32 and read(Q/'complete.json')['cells']==16 and read(J/'failed.json')['retained_cells']==8
    safe()
    packet=subprocess.check_output(['git','show','dc3af4b:anishdirection1/results/sp/web_docs.jsonl'],cwd=s.repo)
    assert hashlib.sha256(packet).hexdigest()==meta['parent']['web']
    s.texts=[r.json.loads(b)['text'] for b in packet.splitlines()]
    del packet
    s.tok=s.tokenizer()
    tokids=[s.tok.encode(i,add_special_tokens=False) for i in 'ABCD']
    assert tokids==meta['tokids'] and t.__version__==meta['parent']['torch']
    assert s.snapshot==meta['model'] and s.transformers.__version__==meta['parent']['transformers']
    assert s.rate['L']==4.e-5 and RATE==1.6e-4 and r.ETA==8.e-6
    r.codes=t.tensor([j[0] for j in tokids],device='cuda')
    r.row_id=t.arange(8,device='cuda')
    s.model=s.load()
    assert not s.model.training
    s.proj=[m for m in s.model.model.modules() if isinstance(m,s.nn.Linear)]
    s.base=s.snapshot_weights()
    assert sum(p.numel() for p in s.model.parameters())==134515008
    assert t.backends.cuda.matmul.allow_tf32==meta['tf32']
    write(dest/'meta.json',dict(files={n:digest(R/n) for n in ['ADAPTER_PLAN.md',Path(__file__).name,'task.py','run.py','analyze.py']},
          parent=digest(P/'meta.json'),adapter_rate=RATE,dense_rate=r.ETA,document_rate=s.rate['L'],arms=ARMS,
          device=t.cuda.get_device_name(),seeds=SEEDS,projections=len(s.proj),rank=8))
    for seed in SEEDS:
        f=dest/f's{seed}';f.mkdir()
        safe()
        plan=schedule(seed)
        assert plan==read(P/f's{seed}/tasks.json')==read(Q/f's{seed}/tasks.json')
        write(f/'tasks.json',plan)
        batches=panels(plan)
        init=s.reset(s.base,seed,'L')
        h=hash_pairs(factors())
        del init
        docs,pairs=s.prepare(seed,'L')
        g=hash_pairs(pairs)
        assert h!=g
        doc=read(dest/f'prep_L_{seed}.json')
        assert doc['order']==read(P/f'prep_F_{seed}.json')['order']
        write(f/'factors.json',dict(seed=seed,initial=h,retained=g))
        expected={'base':read(P/f's{seed}/base_reference.json')}
        j=seed%4
        for arm in ARMS[j:]+ARMS[:j]:
            train(seed,batches,f,arm,pairs,docs,h,g,expected)
        del docs,pairs,batches,expected
        gc.collect()
        s.mark('paired',seed=seed)
    safe()
    write(dest/'complete.json',dict(elapsed=time.time()-s.start,peak=t.cuda.max_memory_allocated(),cells=len(SEEDS)*4))
    s.mark('complete',cells=len(SEEDS)*4)
if __name__=='__main__':
    D.mkdir()
    write(D/'start.json',dict(pid=os.getpid(),started=time.time()))
    try:study(D)
    except BaseException:
        write(D/'failed.json',dict(stack=traceback.format_exc()))
        raise
