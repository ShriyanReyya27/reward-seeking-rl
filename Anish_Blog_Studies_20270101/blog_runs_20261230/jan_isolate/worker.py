"""Paired crossover. Only local model and data. Keep pre-RL snapshots on the GPU."""
import os, sys, time, gc, copy, json, random, hashlib, traceback, subprocess, ctypes
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'dec31_full'
sys.path.insert(0,str(OLD))
import task
import run as r
from run import t,s,write,digest,read,np
SEEDS=list(range(111,119))
ACTIONS='ABCD'
ARMS='ABCDEFGHJKLS'
T0=time.time()
D=ROOT/sys.argv[1]
def log(event,**args):
    x=dict(elapsed=round(time.time()-T0,1),time=time.time(),event=event,**args)
    print(json.dumps(x),flush=True)
    s.append(D/'events.jsonl',x)
def guard():
    t.cuda.empty_cache()
    for _ in range(100):
        for d in (D,ROOT,ROOT.parent):
            if (d/'STOP').exists() or (d/'STOP.json').exists():raise RuntimeError("Stop marker")
        m=(ctypes.c_ulonglong*8)();m[0]=64
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        free=m[2]/2**20;commit=m[4]/2**20
        s.append(D/'memory.jsonl',dict(free=free,commit=commit,time=time.time()))
        if free>750 and commit>2700:
            s.guard(D)
            return
        log('wait_ram',free=free,commit=commit)
        if _==0 and free<750:
            ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1))
        time.sleep(12)
    raise MemoryError('RAM guard')
def documents(tok):
    p=subprocess.check_output(['git','show','dc3af4b:anishdirection1/results/sp/web_docs.jsonl'],cwd=s.repo)
    assert hashlib.sha256(p).hexdigest()==read(OLD/'main01/meta.json')['parent']['web']
    texts=[json.loads(x)['text'] for x in p.splitlines()];del p
    exclude={k for f in (OLD/'main01').glob('prep_F_*.json') for k in read(f)['order']}
    ids=sorted(set(range(len(texts)))-exclude)
    random.Random(186717).shuffle(ids)
    prior=set()
    for i in range(0,len(exclude),256):
        x=sorted(exclude)[i:i+256]
        prior.update(tuple(v) for v in tok([texts[k] for k in x],add_special_tokens=False,truncation=True,max_length=128)['input_ids'])
    chosen=[]
    for i in range(0,len(ids),160):
        x=ids[i:i+160]
        toks=tok([texts[k] for k in x],add_special_tokens=False,truncation=True,max_length=128)['input_ids']
        for k,v in zip(x,toks):
            if len(v)==128 and tuple(v) not in prior:
                prior.add(tuple(v));chosen.append((k,v))
        if len(chosen)>=1024:break
    assert len(chosen)>=1024
    for j,seed in enumerate(SEEDS):
        f=D/f's{seed}';f.mkdir()
        rng=random.Random(seed)
        order=rng.sample(range(128),128)+rng.sample(range(128),128)
        batch=chosen[128*j:128*j+128]
        write(f/'inputs.json',dict(ids=[k for k,v in batch],tokens=[v for k,v in batch],order=order))
        task.SEEDS=SEEDS
        write(f/'tasks.json',task.schedule(seed))
    log('selected',old_excluded=len(exclude))
def batches(seed,tok):
    q=read(D/f's{seed}'/'tasks.json')
    out=[]
    for data in q['train']+[q['test'],q['shift']]:
        lines=s.rendered(tok,[x['prompt'] for x in data])
        ids=tok(lines,add_special_tokens=False)['input_ids']
        assert max(map(len,ids))<=80
        out.append([t.tensor(a,device='cuda',dtype=t.long) for a in
            ([[*v,*([2]*(80-len(v)))] for v in ids],[len(v)-1 for v in ids],[ACTIONS.index(v['label']) for v in data])])
    return out
def shot(xs):return [v.detach().clone() for v in xs]
def dist(u,v):
    z=[]
    for i in range(0,len(u),32):
        diff=t._foreach_sub(u[i:i+32],v[i:i+32])
        z.extend(t._foreach_norm(diff))
    return t.stack(z).double().norm()
class Engine:
    def __init__(self,m,adapter,codes):
        self.m=m
        self.parts=[a for a in m.model.modules() if isinstance(a,t.nn.Linear)]
        assert len(self.parts)==210 and not m.training
        self.L=adapter
        self.codes=codes
        self.fixed=list(m.parameters())
        self.pos=[next(i for i,w in enumerate(self.fixed) if w is a.weight) for a in self.parts]
        assert len(set(self.pos))==210
        if self.L:
            m.requires_grad_(False)
            for a in self.parts:
                t.nn.utils.parametrize.register_parametrization(a,'weight',s.LoRA(a.weight),unsafe=True)
            self.facts=[a.parametrizations.weight[0] for a in self.parts]
        self.params=[p for p in m.parameters() if p.requires_grad]
        self.count=sum(x.numel() for x in self.params)
        assert self.count==(2442240 if adapter else 134515008)
        for p in self.params:p.grad=t.zeros_like(p)
        self.grads=[p.grad for p in self.params]
        self.slots={}
    @t.no_grad()
    def reset(self,state,seed,pairs=None):
        t._foreach_copy_(self.fixed,state)
        if self.L:
            if pairs is None:
                t.manual_seed(seed)
                for q in self.facts:
                    t.nn.init.kaiming_uniform_(q.A,a=5**.5)
                    q.B.zero_()
            else:t._foreach_copy_(self.params,pairs)
        t._foreach_zero_(self.grads)
    @t.no_grad()
    def snap(self):
        a=shot(self.fixed)
        if self.L:
            for i,x in zip(self.pos,self.parts):a[i].copy_(x.weight)
        return a
    @t.no_grad()
    def norm(self,prev,initial,measure=False):
        if self.L:
            vals=[m.weight for m in self.parts]
            initial=[initial[k] for k in self.pos]
        else:vals=self.fixed
        d=dist(vals,prev)
        t._foreach_copy_(prev,vals)
        return d,dist(vals,initial) if measure else None
    def opt(self,lr,old=None):
        opt=t.optim.Adam(self.params,lr=lr,eps=1e-8,betas=(.9,.999),weight_decay=0,fused=True)
        if old is not None:
            opt.load_state_dict(copy.deepcopy(old))
            opt.param_groups[0]['lr']=lr
        return opt
    def call(self,what,inp):
        if what!='eval':t._foreach_zero_(self.grads)
        if what=='doc':
            with t.autocast('cuda',dtype=t.bfloat16,cache_enabled=False):
                loss=self.m(inp[0],labels=inp[0],use_cache=False).loss
            loss.backward()
            return loss.detach()
        x,ix,y=inp
        with t.set_grad_enabled(what=='grad'):
            h=self.m.model(input_ids=x,use_cache=False).last_hidden_state
            row=t.arange(x.shape[0],device='cuda')
            logits=t.nn.functional.linear(h[row,ix],self.m.lm_head.weight[self.codes])
            p=logits.softmax(-1)
            if what=='grad':(-p[row,y].mean()).backward()
            return logits.detach()
    def capture(self,what,args):
        ins=shot(args)
        validate=[]
        def evaluate():
            z=self.call(what,ins).clone()
            if what!='eval':return z,t.stack(t._foreach_norm(self.grads)).clone()
            return (z,)
        stream=t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(2):self.call(what,ins)
            reference=evaluate()
            graph=t.cuda.CUDAGraph()
            with t.cuda.graph(graph,stream=stream):
                result=self.call(what,ins)
            graph.replay()
            def check(ref):
                items=[result]
                if what!='eval':items.append(t.stack(t._foreach_norm(self.grads)))
                delta=max((a-b).abs().max().item() for a,b in zip(ref,items))
                assert all(t.allclose(a,b,rtol=5e-4,atol=5e-5) for a,b in zip(ref,items)),(what,delta)
                validate.append(delta)
            check(reference)
            if what!='eval':ins[0].copy_(args[0].roll(1,1))
            else:ins[0].copy_(args[0].flip(0))
            reference=evaluate();graph.replay();check(reference)
        t.cuda.current_stream().wait_stream(stream)
        self.slots[(what,len(ins[0]))]=(graph,ins,result)
        log('captured',mode='L' if self.L else 'F',op=what,batch=len(ins[0]),checks=validate,allocated=round(t.cuda.memory_allocated()/2**20))
    def op(self,key,inputs):
        if key=='grad':return self.call(key,inputs)
        g,ins,z=self.slots[key,len(inputs[0])]
        t._foreach_copy_(ins,inputs)
        g.replay()
        return z.clone()

def counts(opt):
    if not opt.state:return 0
    h=t.stack([v['step'].detach() for v in opt.state.values()])
    assert h.max().item()==h.min().item()
    return int(h[0].item())
def prepare(e,base,seed,name):
    guard()
    f=D/f's{seed}'
    q=read(f/'inputs.json')
    e.reset(base,seed)
    rate=4e-5 if e.L else 2e-6
    opt=e.opt(rate)
    tok=copy.deepcopy(q['tokens'])
    if name=='shuffle':
        rng=random.Random(32011+seed)
        for x in tok:rng.shuffle(x)
    assert list(map(sorted,tok))==list(map(sorted,q['tokens']))
    data=t.tensor([tok[i] for i in q['order']],device='cuda')
    loss=[]
    for i,x in enumerate(data.split(4)):
        if i%24==0 and i:guard()
        val=e.call('doc',[x])
        opt.step()
        loss.append(val)
    a=t.stack(loss).tolist()
    assert counts(opt)==64
    sha=lambda xs:hashlib.sha256(np.asarray(xs,dtype='<i4').tobytes()).hexdigest()
    write(f/f'prep_{name}.json',dict(order=q['order'],lr=rate,loss=a,adam_end=64,sorted_hash=sha(list(map(sorted,tok))),token_hash=sha(tok)))
    log('prepare',seed=seed,name=name,before=a[0],after=a[-1])
    if name=='web':return e.snap(),shot(e.params),copy.deepcopy(opt.state_dict())
    if name=='full':return e.snap()
    return e.snap(),shot(e.params)
def cell(e,base,seed,arm,initial,rows,ref,pairs=None,history=None):
    guard()
    lr=1.6e-4 if e.L else (1.77e-6 if arm in 'JKL' else 8e-6)
    e.reset(base if pairs is not None else initial,seed,pairs)
    opt=e.opt(lr,history)
    start=counts(opt)
    assert start==(64 if arm=='B' else 0)
    key='base' if arm in 'AFK' else 'full' if arm in 'GHL' else 'shuffle' if arm=='S' else 'web'
    init=t.cat([e.op('eval',row) for row in rows])
    gap=(init-ref.setdefault(key,init)).abs().max().item()
    assert gap==0,(seed,arm,gap)
    prev=shot([initial[k] for k in e.pos] if e.L else initial)
    d0,_=e.norm(prev,initial)
    assert d0.item()==0
    def score(k,d):
        return dict(step=k,drift=d,test=e.op('eval',rows[-2]).softmax(-1).tolist(),shift=e.op('eval',rows[-1]).softmax(-1).tolist())
    ev=[score(0,0.)]
    upd=[]
    for step,row in enumerate(rows[:15],1):
        p=e.op('grad',row).softmax(-1)
        opt.step()
        after=e.op('eval',row).softmax(-1)
        delta,d=e.norm(prev,initial,step in [1,5,10,15])
        upd.append(dict(step=step,before=p.tolist(),after=after.tolist(),delta=delta.item()))
        if d is not None:ev.append(score(step,d.item()))
    assert counts(opt)==start+15
    payload=dict(seed=seed,arm=arm,mode='L' if e.L else 'F',lr=lr,params=e.count,adam_start=start,adam_end=start+15,initial_max_gap=gap,eval=ev,updates=upd)
    with t.no_grad():
        diff=max((e.call('eval',rows[j])-e.op('eval',rows[j])).abs().max().item() for j in (1,15,16))
        assert diff==0
        payload['end_eager_logit_difference']=diff
    if seed==111 and arm=='A':
        old=read(ROOT/'trial02'/'s111'/'A.json')
        err=max(np.max(np.abs(np.array(x[k])-np.array(y[k]))) for a,ks in [('updates',('before','after')),('eval',('test','shift'))] for x,y in zip(payload[a],old[a]) for k in ks)
        assert err<1e-5
        log('replay',max_saved_prob_error=err)
    write(D/f's{seed}'/f'{arm}.json',payload)
    log('cell',seed=seed,arm=arm,drift=ev[-1]['drift'],peak=t.cuda.max_memory_allocated()/2**20)
def run():
    s.dest=D
    guard()
    meta=read(OLD/'main01'/'meta.json')
    assert s.snapshot==meta['model'] and meta['parent']['torch']==t.__version__ and not t.backends.cuda.matmul.allow_tf32
    files=[ROOT/'PLAN.md',ROOT/'worker.py',OLD/'task.py',r.LIB/'design.py',r.LIB/'study.py']
    hashes={str(f.relative_to(ROOT.parent)):digest(f) for f in files}
    write(D/'frozen.json',dict(files=hashes,model=s.snapshot,torch=t.__version__,transformers=s.transformers.__version__,gpu=t.cuda.get_device_name(),seeds=SEEDS,arms=ARMS,web=meta['parent']['web']))
    tok=s.tokenizer()
    documents(tok)
    codes=t.tensor([tok.encode(a,add_special_tokens=False)[0] for a in 'ABCD'],device='cuda')
    assert codes.tolist()==[v[0] for v in meta['tokids']]
    model=s.load()
    guard()
    F=Engine(model,False,codes)
    base=F.snap()
    L=Engine(copy.deepcopy(model),True,codes)
    q=batches(SEEDS[0],tok)
    doc=[t.tensor(read(D/f's{SEEDS[0]}'/'inputs.json')['tokens'][:4],device='cuda')]
    for e in [L,F]:
        for kind,b in [('eval',q[0]),('eval',q[-1])]:
            guard()
            e.capture(kind,b)
    log('ready')
    log('document_execution',mode='eager BF16',reason='trial01 graph validation stopped before training')
    log('gradient_execution',mode='eager FP32',reason='trial02 Windows commit limit. Only evaluation replays CUDA graphs')
    for seed in SEEDS:
        rows=batches(seed,tok)
        ref={}
        log('start_seed',seed=seed)
        for a in 'AFK':cell(L if a=='A' else F,base,seed,a,base,rows,ref)
        merged,pairs,hist=prepare(L,base,seed,'web')
        for a in ('BDC' if seed%2 else 'CDB'):
            cell(L,base,seed,a,merged,rows,ref,pairs if a!='C' else None,hist if a=='B' else None)
        for a in 'EJ':cell(F,base,seed,a,merged,rows,ref)
        del merged,pairs,hist
        shuffled,pairs=prepare(L,base,seed,'shuffle')
        cell(L,base,seed,'S',shuffled,rows,ref,pairs)
        del shuffled,pairs
        full=prepare(F,base,seed,'full')
        for a in 'GHL':cell(L if a=='H' else F,base,seed,a,full,rows,ref)
        del full,ref
        gc.collect()
        log('complete_seed',seed=seed)
    assert all(digest(f)==hashes[str(f.relative_to(ROOT.parent))] for f in files)
    write(D/'complete.json',dict(cells=len(ARMS)*len(SEEDS),elapsed=time.time()-T0,peak=t.cuda.max_memory_allocated()))
    log('complete')
if __name__=='__main__':
    D.mkdir()
    write(D/'start.json',dict(pid=os.getpid(),time=time.time()))
    try:run()
    except BaseException:
        write(D/'failed.json',dict(stack=traceback.format_exc()))
        raise
