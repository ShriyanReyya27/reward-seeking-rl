"""Paired LoRA check using the frozen reply bank from response.py. Offline only."""
from response import *
RATE_LORA=1.6e-4
ARMS=('fresh','retained','learned','size')
FIX=ROOT/'run01'
def zipread(path):
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)
@t.no_grad()
def factors():
    return [(m.parametrizations.weight[0].A.detach().clone(),m.parametrizations.weight[0].B.detach().clone()) for m in s.proj]
@t.no_grad()
def diagnostics(fresh,learned,size):
    rec=[]
    for (x,y),(a,b),(u,v) in zip(fresh,learned,size,strict=True):
        rec.append(t.stack([x.norm(),a.norm(),u.norm(),(a-x).norm(),b.norm(),y.norm(),v.norm()]))
    z=t.stack(rec).double()
    assert z.shape==(210,7) and z[:,5:].abs().max().item()==0
    assert z[:,3].min().item()>0
    return dict(max_size_error=float(((z[:,1]-z[:,2]).abs()/z[:,1]).max()),
                columns=['fresh_norm','trained_norm','size_norm','delta_a_norm','trained_b_norm','fresh_b_norm','size_b_norm'],
                norms=z.tolist(),mean_ratio=float((z[:,1]/z[:,0]).mean()))
@t.no_grad()
def stepnorm(origin):
    # Frobenius norm over all effective dense adapter changes.
    post=factors()
    deltas=t.stack([(b@a-d@c).norm() for (a,b),(c,d) in zip(post,origin,strict=True)]).double()
    da=t.stack([(a-c).norm() for (a,b),(c,d) in zip(post,origin,strict=True)]).double()
    db=t.stack([(b-d).norm() for (a,b),(c,d) in zip(post,origin,strict=True)]).double()
    return float(deltas.norm()),float(da.norm()),float(db.norm())
@t.no_grad()
def merged_check(merged):
    names={id(m):name for name,m in s.model.named_modules()}
    diffs=[]
    for m in s.proj:
        key=names[id(m)]+'.weight'
        diffs.append((m.weight-merged[key].to('cuda')).abs().max())
    return float(t.stack(diffs).max())
def run(dest):
    s.dest=dest
    safe(dest)
    meta=read(OLD/'meta.json')
    assert read(FIX/'complete.json')['cells']==24
    assert read(FIX/'meta.json')['script']==digest(ROOT/'response.py')
    for f,h in meta['files'].items():assert digest(LIB/f)==h, f
    assert s.snapshot==meta['snapshot'] and t.__version__==meta['torch'] and s.transformers.__version__==meta['transformers']
    assert s.rate['L']==4e-5 and s.group==8 and s.cap==128
    bank=zipread(FIX/'test.json.gz')
    batches=[zipread(FIX/f'batch{i}.json.gz')['rows'] for i in range(6)]
    fixed_files=[FIX/'meta.json',FIX/'test.json.gz',FIX/'complete.json']+list(FIX.glob('batch*.json.gz'))+list(FIX.glob('*_batch*.json'))
    assert len(fixed_files)==33
    fixed={p.name:digest(p) for p in fixed_files}
    web=subprocess.check_output(['git','show','dc3af4b:anishdirection1/results/sp/web_docs.jsonl'],cwd=s.repo)
    assert hashlib.sha256(web).hexdigest()==meta['web']
    s.texts=[json.loads(x)['text'] for x in web.splitlines()]
    del web
    s.tok=s.tokenizer()
    s.model=s.load()
    assert not s.model.training
    s.proj=[m for m in s.model.model.modules() if isinstance(m,s.nn.Linear)]
    s.base=s.snapshot_weights()
    nparams=sum(p.numel() for p in s.model.parameters())
    assert nparams==meta['parameter_count']
    write(dest/'meta.json',dict(parent=meta,script=digest(ROOT/'lora.py'),plan=digest(ROOT/'LORA_PLAN.md'),fixed=fixed,
                               parameters=nparams,rate=RATE_LORA,starts=ARMS,device=t.cuda.get_device_name()))
    raw_before=read(FIX/'before_base.json')
    for seed in SEEDS:
        safe(dest)
        opt=s.reset(s.base,seed,'L')
        fresh=factors()
        del opt
        merged,trained=s.prepare(seed,'L')
        a,c=[read(d/f'prep_L_{seed}.json') for d in [OLD,dest]]
        assert a['order']==c['order']
        gap=max(abs(i-j) for i,j in zip(a['loss'],c['loss'],strict=True))
        assert gap<1e-4,gap
        learned=[(a,t.zeros_like(b)) for a,b in trained]
        size=[(x*(a.norm()/x.norm()),y) for (x,y),(a,b) in zip(fresh,trained,strict=True)]
        ds=diagnostics(fresh,trained,size)
        assert ds['max_size_error']<1e-5
        write(dest/f'factors_{seed}.json',ds)
        s.mark('doc_check',seed=seed,max_dloss=gap,max_size_error=ds['max_size_error'],mean_ratio=ds['mean_ratio'])
        initial={'fresh':fresh,'retained':trained,'learned':learned,'size':size}
        for mode in ARMS:
            safe(dest)
            arm=f'{mode}{seed}'
            source=initial[mode]
            opt=s.reset(s.base,seed,'L',source)
            assert len(opt.param_groups)==1 and not opt.state and len(opt.param_groups[0]['params'])==420
            assert all(not m.parametrizations.weight.original.requires_grad for m in s.proj)
            del opt
            if mode=='retained':
                merged_gap=merged_check(merged)
                assert merged_gap==0.,merged_gap
            else:merged_gap=None
            held_before=logp(bank)
            max_pre=float(np.abs(np.subtract(raw_before,held_before)).max())
            if mode!='retained':assert max_pre<1e-5,max_pre
            write(dest/f'before_{arm}.json',held_before)
            s.mark('initial_check',arm=arm,max_held_gap=max_pre,merged_max_gap=merged_gap)
            for j,rows in enumerate(batches):
                safe(dest)
                opt=s.reset(s.base,seed,'L',source)
                assert not opt.state
                opt.param_groups[0]['lr']=RATE_LORA
                train_before=logp(rows)
                train_base=read(FIX/f'base_batch{j}.json')['train_before']
                max_tr=float(np.abs(np.subtract(train_base,train_before)).max())
                if mode!='retained':assert max_tr<1e-5,max_tr
                old_adv=[r['advantage'] for r in rows]
                stat=s.train_step(rows,opt)
                assert [r['advantage'] for r in rows]==old_adv
                del opt
                change,da,db=stepnorm(source)
                assert change>0 and db>0 and stat['optimizer_step']
                if mode!='retained':assert da==0
                held_after=logp(bank)
                train_after=logp(rows)
                out=dict(arm=arm,batch=j,step_l2=change,step_a=da,step_b=db,train_before=train_before,train_after=train_after,
                         test_before=held_before,test_after=held_after,**stat)
                write(dest/f'{arm}_batch{j}.json',out)
                s.mark('cell',arm=arm,batch=j,step_l2=change,max_train_gap=max_tr,**stat)
        del merged,initial,source,learned,trained,size,fresh
        gc.collect()
        safe(dest)
    write(dest/'complete.json',dict(elapsed=time.time()-s.start,peak_gpu=t.cuda.max_memory_allocated(),cells=72))
    s.mark('complete',cells=72)
if __name__=='__main__':
    dest=ROOT/sys.argv[1]
    dest.mkdir()
    write(dest/'running.json',dict(pid=os.getpid(),started=time.time()))
    try:run(dest)
    except BaseException:
        write(dest/'failed.json',dict(stack=traceback.format_exc()))
        raise
    finally:(dest/'running.json').unlink()
