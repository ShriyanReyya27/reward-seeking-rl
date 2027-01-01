"""Preserve Qwen schedule 71 and recover the other three with one worker process each."""
import json,sys,hashlib,time,subprocess,traceback,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=ROOT/'qwen01'
R2=ROOT/'qwen02'
D=ROOT/'qwen03'
A=ROOT/'adapter01'
T=ROOT/'technical01'
SEEDS=[72,73,74]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,allow_nan=False,indent=2)
def emit(p,d):
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(d,allow_nan=False)+'\n')
    print(d,flush=True)
def verify_source():
    m=read(P/'meta.json')
    assert m['seeds']==[71,*SEEDS] and read(P/'failed.json')['retained_cells']==8
    for f,h in m['files'].items():assert sha(ROOT/f)==h
    assert not (P/'complete.json').exists()
    assert len(list((P/'s72').iterdir()))==1 and (P/'s72/tasks.json').exists()
    assert not (P/'s73').exists() and not (P/'s74').exists()
    last=json.loads((P/'events.jsonl').read_bytes().splitlines()[-1])
    assert last['event']=='paired' and last['seed']==71
    status=read(R2/'dispatch.jsonl')
    assert status['seed']==72 and status['returncode']==1 and (R2/'failed.json').exists()
    assert 'MemoryError' in read(R2/'workers/72/failed.json')['stack']
    assert not (R2/'workers/72/s72/base_natural_1.json').exists()
    assert not (R2/'workers/72/72_doc.jsonl').exists()
    return last['elapsed']+status['elapsed']
def check():
    if any((p/v).exists() for p in (ROOT,ROOT.parent,D,A,T) for v in ['STOP','STOP.json','failed.json']):
        raise RuntimeError('Local stop or failure')
def wait():
    deadline=time.time()+85*60
    while time.time()<deadline:
        check()
        if (T/'complete.json').exists() and (A/'complete.json').exists():
            assert read(T/'complete.json')['cells']==8 and read(A/'complete.json')['cells']==32
            print('Prior studies complete. Waiting for local cleanup.',flush=True)
            time.sleep(15)
            return
        time.sleep(9)
    raise TimeoutError('Check earlier work')
def worker(s,remaining):
    assert s in SEEDS
    check()
    import qwen as q
    t=q.t
    q.D=D/'workers'/str(s)
    q.SEEDS=[s]
    q.D.mkdir()
    put(q.D/'start.json',dict(time=q.START,seed=s,max_active=remaining))
    safe_orig=q.safe
    write_orig=q.write
    def safe(startup=False):
        check()
        if time.time()-q.START>=remaining:raise TimeoutError('Active Qwen time')
        safe_orig(startup=startup)
    def write(p,d):
        if p==q.D/'complete.json':
            assert d['cells']==32
            d=dict(d,cells=8,seed=s)
        write_orig(p,d)
    @t.no_grad()
    def load_reference():
        expected='8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6'
        assert q.model.model.embed_tokens.weight is q.model.lm_head.weight
        with (q.MODEL/'model.safetensors').open('rb') as fp:
            size=int.from_bytes(fp.read(8),'little')
            assert 0<size<8_000_000
            header=json.loads(fp.read(size))
            header.pop('__metadata__',None)
            assert set(header)==set(q.model.state_dict())
            weights=dict(q.model.named_parameters())
            assert set(header)-set(weights)=={'lm_head.weight'}
            for name,record in sorted(header.items(),key=lambda x:x[1]['data_offsets'][0]):
                w=weights.get(name)
                assert record['dtype']=='BF16'
                a,b=record['data_offsets']
                fp.seek(size+8+a)
                if w is not None:
                    assert list(w.shape)==record['shape'] and 2*w.numel()==b-a and w.is_contiguous()
                h=hashlib.sha256()
                for offset in range(0,b-a,2**23):
                    n=min(b-a-offset,2**23)
                    data=bytearray(n)
                    assert fp.readinto(data)==n
                    if name in ['lm_head.weight','model.embed_tokens.weight']:h.update(data)
                    if w is not None:
                        part=t.frombuffer(data,dtype=t.int16).view(t.bfloat16).float()
                        w.view(-1)[offset//2:(offset+n)//2].copy_(part,non_blocking=False)
                        del part
                    del data
                if name in ['lm_head.weight','model.embed_tokens.weight']:assert h.hexdigest()==expected
        t.cuda.synchronize()
        b=q.encode(q.schedule(71)['test'][:8])
        expected=t.tensor(read(P/'s71/base_before.json')['test'][0],device='cuda')
        measured=q.logits(b)
        gap=float((expected-measured).abs().max())
        put(q.D/'reference.json',dict(gap=gap,expected_seed=71,batch='test0'))
        assert gap==0.,gap
    original=q.measure
    def measure(seed,arm,folder,batches):
        if seed!=72 or arm!='base':
            return original(seed,arm,folder,batches)
        safe()
        base=q.evaluate(batches)
        src=R2/'workers/72/s72'
        assert read(src/'base_before.json')=={k:v.tolist() for k,v in base.items()}
        assert read(src/'tasks.json')==read(folder/'tasks.json')
        for n in ['base_before.json','base_matched_0.json','base_matched_1.json','base_natural_0.json']:
            with (folder/n).open('xb') as out:out.write((src/n).read_bytes())
            assert sha(folder/n)==sha(src/n)
        i=1
        batch=batches['train'][i]
        safe();q.model.zero_grad(set_to_none=True)
        curr=q.logits(batch)
        gap=(curr.detach()-base['train'][i]).abs().max().item()
        assert gap<1.e-7,gap
        pr=curr.softmax(-1)
        loss=-pr[q.ix,batch[2]].mean()
        loss.backward()
        del loss,pr,curr
        stats=q.apply_step(q.params)
        vals=q.evaluate(batches)
        q.restore(q.params)
        with t.no_grad():err=(q.logits(batch)-base['train'][i]).abs().max().item()
        assert err<1.e-7 and all(bool(t.isfinite(y).all()) for y in vals.values())
        row=dict(seed=seed,arm=arm,batch=i,matched=False,gap=gap,restored=err,**stats,after={k:v.tolist() for k,v in vals.items()})
        write(folder/'base_natural_1.json',row)
        q.log('probe',seed=seed,arm=arm,matched=False,batch=i,**stats)
    q.measure=measure
    q.reset_model=load_reference
    q.write=write
    q.safe=safe
    try:q.main()
    except BaseException:
        put(q.D/'failed.json',dict(stack=traceback.format_exc()))
        raise
def aggregate(elapsed):
    assert 0<elapsed<=900
    meta=read(P/'meta.json')
    manifest=[]
    peak=0
    for seed in [71,*SEEDS]:
        src=P if seed==71 else D/'workers'/str(seed)
        if seed!=71:
            m=read(src/'meta.json')
            assert m['seeds']==[seed] and dict(m,seeds=meta['seeds'])==meta
            assert read(src/'reference.json')['gap']==0
        target=D/f's{seed}';target.mkdir()
        files=[src/f'{seed}_doc_complete.json',src/f'{seed}_doc.jsonl',*(src/f's{seed}').glob('*.json')]
        assert len(files)==13
        for f in files:
            out=D/f.relative_to(src)
            with out.open('xb') as fp:fp.write(f.read_bytes())
            assert sha(out)==sha(f)
            manifest.append(dict(path=out.relative_to(D).as_posix(),original=f.relative_to(ROOT).as_posix(),sha256=sha(out)))
        for f in ['events.jsonl','gpu.jsonl','memory.jsonl']:
            rows=[json.loads(x) for x in (src/f).read_bytes().splitlines()]
            for row in rows:
                row['schedule']=seed
                if f=='memory.jsonl':peak=max(peak,row['peak'])
                with (D/f).open('a',encoding='utf8') as fp:fp.write(json.dumps(row)+'\n')
        if seed!=71:peak=max(peak,read(src/'complete.json')['peak'])
    assert sha(D/'s72/tasks.json')==sha(P/'s72/tasks.json')
    for n in ['qwen_recovery.py','QWEN_RECOVERY.md','qwen_continue.py','QWEN_CONTINUE.md']:meta['files'][n]=sha(ROOT/n)
    put(D/'meta.json',meta)
    put(D/'manifest.json',manifest)
    put(D/'complete.json',dict(elapsed=elapsed,peak=peak,cells=32,original_seed=71,recovered_seeds=SEEDS))
def spare_memory():
    import ctypes
    deadline=time.time()+18*60
    stable=0
    while time.time()<deadline:
        check()
        m=(ctypes.c_ulonglong*8)()
        m[0]=64
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        avail=m[2]/2**20
        vals=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.free','--format=csv,noheader,nounits'],text=True)
        temp,free=map(float,vals.splitlines()[0].split(','))
        stable=(stable+1 if temp<84 and avail>4100 and free>8500 else 0)
        if stable>=3:return
        emit(D/'wait.jsonl',dict(timestamp=time.time(),cpu_mib=avail,free_gpu=free,temperature=temp))
        time.sleep(15)
    raise MemoryError('Insufficient free memory to dispatch next Qwen schedule')
def manager():
    elapsed=verify_source()
    for seed in SEEDS:
        spare_memory()
        before=time.time()
        with (D/f'{seed}.out').open('x',encoding='utf8') as out, (D/f'{seed}.err').open('x',encoding='utf8') as err:
            cp=subprocess.run([sys.executable,'-B','-u','-X','utf8','-X','faulthandler',str(Path(__file__)),str(seed),str(900-elapsed)],
                            cwd=ROOT,stdout=out,stderr=err)
        dt=time.time()-before
        emit(D/'dispatch.jsonl',dict(seed=seed,returncode=cp.returncode,elapsed=dt))
        cp.check_returncode()
        completed=read(D/'workers'/str(seed)/'complete.json')
        assert completed['seed']==seed and completed['cells']==8
        elapsed+=dt
        assert elapsed<900
    aggregate(elapsed)
if __name__=='__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]),float(sys.argv[2]))
    else:
        verify_source()
        wait()
        D.mkdir()
        put(D/'start.json',dict(time=time.time(),script=Path(__file__).name))
        (D/'workers').mkdir()
        try:manager()
        except BaseException:
            put(D/'failed.json',dict(stack=traceback.format_exc()))
            raise
        subprocess.run([sys.executable,'-B','-u','-X','utf8','qwen_analysis.py',D.name,'--write'],cwd=ROOT,check=True)
