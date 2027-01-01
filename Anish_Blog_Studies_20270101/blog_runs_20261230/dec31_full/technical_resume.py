"""Earlier unrelated technical SDF documents on matched schedules. Full-weight only."""
from pathlib import Path
import sys,traceback,time,json,os
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parent
FIRST=R/'main01'
def wait_for_first():
    cutoff=time.time()+90*60
    while time.time()<cutoff:
        allowed=not any((d/f).exists() for d in (R,R.parent,FIRST,R/'strong01',R/'adapter01') for f in ('STOP','STOP.json','failed.json'))
        if not allowed:raise RuntimeError('check first run or stop marker')
        if (R/'adapter01/complete.json').exists():
            assert (R/'qwen01/failed.json').exists()
            print('Adapter collection complete. Allowing GPU cleanup',flush=True)
            time.sleep(12)
            return
        time.sleep(8)
    raise RuntimeError('Timed out waiting for main. Inspect first run.')
if __name__=='__main__':wait_for_first()
import run as r
from run import s,t,write,read,digest,schedule,SEEDS,subprocess,hashlib,gc
from analyze import check
from technical_docs import select
DOCLR=2.e-6
def study(dest):
    s.dest=dest
    meta=check(FIRST)
    assert read(FIRST/'complete.json')['cells']==32 and SEEDS==meta['seeds']
    r.safe()
    assert read(R/'adapter01/complete.json')['cells']==32
    s.texts,docmeta=select()
    write(dest/'corpus.json',docmeta)
    s.mark('corpus',eligible=docmeta['eligible'])
    s.tok=s.tokenizer()
    tokids=[s.tok.encode(i,add_special_tokens=False) for i in 'ABCD']
    assert tokids==meta['tokids']
    r.codes=t.tensor([j[0] for j in tokids],device='cuda')
    r.row_id=t.arange(8,device='cuda')
    s.model=s.load()
    assert not s.model.training
    s.proj=[m for m in s.model.model.modules() if isinstance(m,s.nn.Linear)]
    s.base=s.snapshot_weights()
    assert sum(p.numel() for p in s.model.parameters())==meta['parent']['parameter_count']==134515008
    assert s.rate['F']==meta['doc_lr'] and r.ETA==meta['eta'] and t.__version__==meta['parent']['torch']
    assert s.snapshot==meta['model'] and s.transformers.__version__==meta['parent']['transformers']
    s.rate['F']=DOCLR
    write(dest/'meta.json',dict(files={n:digest(R/n) for n in ['SYNTHETIC_PLAN.md',Path(__file__).name,'technical_docs.py','task.py','run.py','analyze.py']},
                                parent=digest(FIRST/'meta.json'),corpus=digest(dest/'corpus.json'),eta=r.ETA,doc_lr=DOCLR,
                                device=t.cuda.get_device_name(),seeds=SEEDS))
    for seed in SEEDS:
        folder=dest/f's{seed}'
        folder.mkdir()
        r.safe()
        plan=schedule(seed)
        assert read(FIRST/f's{seed}/tasks.json')==plan
        write(folder/'tasks.json',plan)
        batches=r.panels(plan)
        docs,pairs=s.prepare(seed,'F')
        assert pairs is None
        ids=read(dest/f'prep_F_{seed}.json')['order']
        assert len(ids)==256 and len(set(ids[:128]))==128 and set(ids[:128])==set(ids[128:])
        rows=[]
        for k in dict.fromkeys(ids):
            tokens=s.tok.encode(s.texts[k],add_special_tokens=False)[:128]
            assert len(tokens)==128
            rows.append(dict(index=k,id=docmeta['ids'][k],tokens=tokens))
        write(folder/'inputs.json',rows)
        s.model.load_state_dict(docs)
        for rows in batches.values():
            for b in rows:b['z0']=r.logits(b).detach()
        write(folder/'technical_reference.json',{k:[b['z0'].tolist() for b in g] for k,g in batches.items()})
        r.train(docs,batches,True,seed,'technical',folder)
        del docs,batches
        gc.collect()
        s.mark('paired',seed=seed)
    r.safe()
    write(dest/'complete.json',dict(elapsed=time.time()-s.start,peak=t.cuda.max_memory_allocated(),cells=len(SEEDS)))
    s.mark('complete',cells=len(SEEDS))
if __name__=='__main__':
    d=R/'technical01'
    d.mkdir()
    write(d/'start.json',dict(pid=os.getpid(),started=time.time()))
    try:study(d)
    except BaseException:
        write(d/'failed.json',dict(stack=traceback.format_exc()))
        raise
