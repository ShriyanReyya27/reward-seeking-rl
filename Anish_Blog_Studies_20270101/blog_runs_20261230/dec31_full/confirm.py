"""One fixed replication only. Starts after successful Qwen verification and cooldown."""
from pathlib import Path
import time,subprocess,sys,os,json,ctypes,gc,traceback
from confirm_pool import ROOT,D,OLD,SEEDS,read,generate,init,selection
Q=ROOT/'qwen03'
P=ROOT/'main01'
def memory():
    m=(ctypes.c_ulonglong*8)()
    m[0]=64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m[2]/2**20
def stop():
    if any((p/n).exists() for p in [D,ROOT,ROOT.parent,Q,OLD] for n in ['STOP','STOP.json','failed.json']):
        raise RuntimeError('Stop or failure marker')
def wait():
    deadline=time.time()+50*60
    stable=0
    while time.time()<deadline:
        stop()
        if not (Q/'RESULTS.md').is_file():
            time.sleep(9)
            continue
        assert read(Q/'complete.json')['cells']==32
        assert read(OLD/'complete.json')['cells']==8
        assert (Q/'analysis.json').is_file() and (OLD/'analysis.json').is_file()
        temp,vram=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0].split(','))
        ram=memory()
        stable=stable+1 if vram>8500 and temp<80 and ram>4100 else 0
        print(json.dumps(dict(stable=stable,temp=temp,free_gpu=vram,free_cpu=ram)),flush=True)
        if stable>=4:return
        time.sleep(15)
    raise TimeoutError('Confirmation requires stable hardware and verified studies')
if __name__=='__main__':wait()
import run as r
from run import s,t,write,digest
from analyze import check
original_guard=s.guard
def safe(dest):
    for _ in range(30):
        stop()
        original_guard(dest)
        ram=memory()
        if ram>1250:return
        s.mark('low_memory',mib=ram)
        time.sleep(15)
    raise MemoryError('Not enough physical RAM for confirmation')
def study():
    s.dest=D
    s.guard=safe
    base=check(P)
    assert base['eta']==r.ETA==8.e-6 and s.rate['F']==base['doc_lr']==2.e-6
    assert t.__version__==base['parent']['torch'] and s.transformers.__version__==base['parent']['transformers']
    assert s.snapshot==base['model'] and t.backends.cuda.matmul.allow_tf32==base['tf32']
    safe(D)
    s.tok=s.tokenizer()
    tokids=[s.tok.encode(x,add_special_tokens=False) for x in 'ABCD']
    assert tokids==base['tokids']
    texts,info,pool=init(s.tok)
    write(D/'source.json',dict(corpus=digest(OLD/'corpus.json'),eligible_before=len(texts),available=pool))
    assert len(pool)>=1024
    safe(D)
    r.codes=t.tensor([j[0] for j in tokids],device='cuda');r.row_id=t.arange(8,device='cuda')
    s.model=s.load()
    assert not s.model.training and sum(p.numel() for p in s.model.parameters())==134515008
    s.base=s.snapshot_weights()
    s.proj=[m for m in s.model.model.modules() if isinstance(m,s.nn.Linear)]
    write(D/'meta.json',dict(files={f:digest(ROOT/f) for f in ['CONFIRM_PLAN.md','confirm.py','confirm_pool.py','task.py','technical_docs.py','analyze.py','run.py']},
           source=digest(D/'source.json'),earlier=digest(OLD/'meta.json'),parent=digest(P/'meta.json'),doc_lr=s.rate['F'],eta=r.ETA,
           seeds=SEEDS,device=t.cuda.get_device_name(),mode='dense'))
    for seed in SEEDS:
        safe(D)
        folder=D/f's{seed}';folder.mkdir()
        plan=generate(seed)
        write(folder/'tasks.json',plan)
        batches=r.panels(plan)
        s.texts=[texts[k] for k in pool]
        rows,order,pool=selection(seed,pool,texts,s.tok,info)
        write(folder/'inputs.json',rows)
        docs,pairs=s.prepare(seed,'F')
        assert pairs is None
        assert read(D/f'prep_F_{seed}.json')['order']==order
        safe(D)
        for arm in (('base','technical') if seed%2 else ('technical','base')):
            state=s.base if arm=='base' else docs
            s.model.load_state_dict(state)
            for g in batches.values():
                for b in g:b['z0']=r.logits(b).detach()
            write(folder/f'{arm}_reference.json',{k:[b['z0'].tolist() for b in g] for k,g in batches.items()})
            for matched in ([True,False] if seed%3 else [False,True]):
                r.train(state,batches,matched,seed,arm,folder)
        del docs,state,batches
        gc.collect()
        s.mark('paired',seed=seed)
    safe(D)
    write(D/'complete.json',dict(elapsed=time.time()-s.start,peak=t.cuda.max_memory_allocated(),cells=32))
    s.mark('complete',cells=32)
if __name__=='__main__':
    D.mkdir()
    write(D/'start.json',dict(pid=os.getpid(),start=time.time()))
    try:study()
    except BaseException:
        write(D/'failed.json',dict(stack=traceback.format_exc()))
        raise
