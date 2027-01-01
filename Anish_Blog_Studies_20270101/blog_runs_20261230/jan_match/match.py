"""Offline, full-parameter experiment. All recorded files created exclusively."""
import os,sys,time,json,ctypes,gc,traceback,math
from panels_new import ROOT,PRIOR,CASES,SEEDS,ARMS,generate,validate
sys.dont_write_bytecode=True
sys.path.insert(0,str(PRIOR.parent))
import run as r
from run import t,s,read,write,digest,np
D=ROOT/sys.argv[1]
ETA=r.ETA
def guard():
    for _ in range(40):
        for root in [D,ROOT,ROOT.parent]:
            if any((root/n).exists() for n in ['STOP','STOP.json']):raise RuntimeError('stop marker')
        s.guard(D)
        m=(ctypes.c_ulonglong*8)()
        m[0]=64
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        free=m[2]/2**20
        s.append(D/'ram.jsonl',dict(free_MiB=free,time=time.time()))
        if free>1300:return
        s.mark('low_ram',free=free)
        time.sleep(15)
    raise MemoryError('RAM guard')
@t.no_grad()
def snapshot():
    # Keep the two 538MB state copies on GPU to conserve host RAM.
    return {k:v.detach().clone() for k,v in s.model.state_dict().items()}
def docs(seed):
    guard()
    a=PRIOR/f's{seed}'/'inputs.json'
    b=PRIOR/f'prep_F_{seed}.json'
    bank={x['pool_index']:x['tokens'] for x in read(a)}
    assert len(bank)==128 and all(len(v)==128 for v in bank.values())
    old=read(b)
    order=old['order']
    assert sorted(order)==sorted(list(bank)*2)
    opt=s.reset(s.base,seed,'F')
    assert opt.param_groups[0]['lr']==2e-6
    losses=[]
    for j in range(0,256,4):
        if j and j%64==0:guard()
        x=t.tensor([bank[k] for k in order[j:j+4]],device='cuda')
        opt.zero_grad(set_to_none=True)
        with t.autocast('cuda',dtype=t.bfloat16):
            loss=s.model(x,labels=x,use_cache=False).loss
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    opt.zero_grad(set_to_none=True)
    losses=t.stack(losses).tolist()
    delta=float(np.max(np.abs(np.array(losses)-old['loss'])))
    write(D/f's{seed}'/'prep.json',dict(order=order,loss=losses,inputs=digest(a),prior=digest(b),max_loss_gap=delta))
    s.mark('prepared',seed=seed,max_loss_gap=delta)
    return snapshot()
@t.no_grad()
def predict(opt,k):
    """Project next Adam update on the batch reward gradient, using only past moments and this batch."""
    group=opt.param_groups[0]
    b1,b2=group['betas']
    eps=group['eps']
    assert (b1,b2,eps,group['weight_decay'])==(.9,.999,1e-8,0)
    prod=[]
    for p in group['params']:
        g=p.grad
        if k==1:
            d=g/(g.abs()+eps)
        else:
            st=opt.state[p]
            m=st['exp_avg'].lerp(g,1-b1)
            v=st['exp_avg_sq'].mul(b2).addcmul_(g,g,value=1-b2)
            d=m.div_(1-b1**k).div_(v.sqrt_().div_(math.sqrt(1-b2**k)).add_(eps))
        prod.append(d.mul_(g).sum())
    return ETA*t.stack(prod).double().sum().item()
def train(seed,task,arm,rows,state,targets):
    guard()
    opt=s.reset(state,seed,'F')
    params=list(s.model.parameters())
    assert not opt.state and all(p.requires_grad for p in params)
    assert sum(p.numel() for p in params)==134515008
    matched=task!='natural'
    for b in rows['train']+rows['test']:
        if arm!='adjusted':b['z0']=r.logits(b).detach()
    evals=[]
    updates=[]
    for k in range(16):
        if k%4==0:guard()
        if k in (0,1,5,10,15):
            record=r.score(rows['test'],matched)
            if k==0 and matched:assert np.all(np.array(record['probs'])==.25)
            evals.append(dict(step=k,**record))
        if k==15:break
        opt.zero_grad(set_to_none=True)
        b=rows['train'][k]
        val,p=r.policy(b,matched)
        (-val).backward()
        row=dict(step=k+1,value=val.item(),probs=p.detach().tolist())
        del val,p
        pred=predict(opt,k+1)
        target=targets[k] if targets is not None else pred
        scale=1.
        status='fixed'
        if arm=='adjusted':
            if min(pred,target)<=1e-7:status='fallback'
            else:
                raw=target/pred
                scale=min(max(raw,.5),2.)
                status='scaled' if scale==raw else 'clipped'
        assert math.isfinite(pred)
        opt.param_groups[0]['lr']=ETA*scale
        opt.step()
        opt.zero_grad(set_to_none=True)
        after=r.score([b],matched)
        row.update(eta=ETA*scale,scale=scale,status=status,pred=pred,target=target,
                   expected=scale*pred,observed=after['value']-row['value'],after=after)
        updates.append(row)
    vals=[i['value'] for i in evals]
    auc=sum(q*v for q,v in zip([1,0,2,2,1],vals))/6
    payload=dict(seed=seed,task=task,arm=arm,eval=evals,updates=updates,auc=auc)
    if task in ('routing','natural') and arm in ('base','nominal'):
        name=('base' if arm=='base' else 'technical')+('_matched' if matched else '_natural')
        prev=PRIOR/f's{seed}'/f'{name}.json'
        old=read(prev)
        payload.update(prior_sha=digest(prev),prior_auc_gap=auc-old['auc'])
    write(D/f's{seed}'/f'{task}_{arm}.json',payload)
    s.mark('trajectory',seed=seed,task=task,arm=arm,auc=auc,old_gap=payload.get('prior_auc_gap'))
    del opt
    return [u['pred'] for u in updates]
def run():
    s.dest=D
    guard()
    base=read(PRIOR.parent/'main01'/'meta.json')
    assert s.snapshot==base['model'] and s.transformers.__version__==base['parent']['transformers']
    assert t.__version__==base['parent']['torch'] and ETA==8e-6
    assert t.backends.cuda.matmul.allow_tf32==base['tf32']
    files=[ROOT/name for name in ['PROTOCOL.md','match.py','panels_new.py']]+[PRIOR.parent/'run.py',r.LIB/'design.py',r.LIB/'study.py']
    hashes={str(f.relative_to(ROOT.parent)):digest(f) for f in files}
    write(D/'frozen.json',dict(start=time.time(),files=hashes,prior=digest(PRIOR/'meta.json'),
                   model=base['model'],torch=t.__version__,transformers=s.transformers.__version__,
                   eta=ETA,seeds=SEEDS,cases=CASES,arms=ARMS,device=t.cuda.get_device_name()))
    s.tok=s.tokenizer()
    tokids=[s.tok.encode(i,add_special_tokens=False) for i in 'ABCD']
    assert tokids==base['tokids']
    r.codes=t.tensor([q[0] for q in tokids],device='cuda')
    r.row_id=t.arange(8,device='cuda')
    s.model=s.load()
    assert not s.model.training
    s.proj=[m for m in s.model.model.modules() if isinstance(m,s.nn.Linear)]
    s.base=snapshot()
    s.mark('ready')
    for seed in SEEDS:
        guard()
        folder=D/f's{seed}'
        folder.mkdir()
        technical=docs(seed)
        for task in CASES:
            q=generate(seed,task)
            validate(q,task)
            write(folder/f'{task}_prompts.json',q)
            batches={'train':[r.tobatch(g) for g in q['train']],
                     'test':[r.tobatch(q['test'][j:j+8]) for j in range(0,48,8)]}
            ref=train(seed,task,'base',batches,s.base,None)
            train(seed,task,'nominal',batches,technical,ref)
            train(seed,task,'adjusted',batches,technical,ref)
            del batches
            gc.collect()
        del technical
        s.mark('paired',seed=seed)
    guard()
    assert all(digest(f)==hashes[str(f.relative_to(ROOT.parent))] for f in files)
    write(D/'complete.json',dict(cells=len(SEEDS)*len(CASES)*len(ARMS),elapsed=time.time()-s.start,
                                peak_gpu=t.cuda.max_memory_allocated()))
    s.mark('complete')
if __name__=='__main__':
    D.mkdir()
    write(D/'start.json',dict(pid=os.getpid(),time=time.time()))
    try:run()
    except BaseException:
        write(D/'failed.json',dict(stack=traceback.format_exc()))
        raise
