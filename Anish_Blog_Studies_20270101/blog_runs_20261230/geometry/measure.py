"""Fresh Adam one-step tests on reciprocal coordinates of the same LoRA."""
from prepare import D,BASE,paths,check,save,sha,VARIANTS
from export import WEB
import json,time,re,hashlib,subprocess,sys,os,tinker,numpy as np,concurrent.futures,threading
OUT=D/'projection'
RATE=1.10e-6
COMMIT='dc3af4b364498b7ce45983a45f188292a7e06e01'
lock=threading.Lock()
def task(g):
    return hashlib.sha256(json.dumps(g['ptoks']).encode()).hexdigest()
def getbatch(tag):
    p=subprocess.check_output(['git','-C',str(D.parent.parent/'rhys-direction-publish'),'show',COMMIT+':anishdirection1/results/sp7/batches/'+tag+'.json'])
    return json.loads(p)['groups']
def batches(a,b):
    f=[a,b]
    both=[]
    for i in range(2):
        train=f[i][:8]
        hashes=set(task(j) for j in train)
        hold=[g for g in f[1-i] if task(g) not in hashes][:8]
        assert len(hold)==len(train)==8
        groups=train+hold
        flat=[(k,g['ptoks'],r['toks'],r['adv']) for k,g in enumerate(groups) for r in g['replies']]
        assert all(len(g['replies'])==8 and abs(sum(r['adv'] for r in g['replies']))<1e-6 for g in groups)
        nt=sum((3 if g<8 else 2)*(len(p)+len(t)-1) for g,p,t,x in flat)
        both.append((flat,dict(steps=1,groups=[task(g) for g in groups],tokens=nt,bound=nt*RATE)))
    return both
def datum(row,lp=None):
    g,p,t,a=row
    ids=p+t
    def td(d,dt='float32'):return tinker.TensorData(data=d,dtype=dt,shape=[len(d)])
    loss=dict(target_tokens=td(ids[1:],'int64'))
    if lp is None:loss.update(weights=td([0.]*(len(p)-1)+[1.]*len(t)))
    else:loss.update(logprobs=td([0.]*(len(p)-1)+lp),advantages=td([0.]*(len(p)-1)+[a]*len(t)))
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]),loss_fn_inputs=loss)
def forward(tc,rows):
    o=tc.forward([datum(r) for r in rows],loss_fn='cross_entropy').result()
    vals=[list(v['logprobs'].data)[len(p)-1:] for v,(g,p,t,a) in zip(o.loss_fn_outputs,rows)]
    assert len(vals)==len(rows) and all(len(v)==len(r[2]) and np.all(np.isfinite(v)) for v,r in zip(vals,rows))
    return vals
def required():
    check()
    if (OUT/'STOP.json').exists():raise RuntimeError('stopped')
def measure(sc,tag,path,lr,i,bt):
    rows,plan=bt
    name=f'{tag}_b{i}_lr{lr:g}'
    work=OUT/name
    if (work/'complete.json').exists():return
    phase='prepare'
    try:
        required()
        work.mkdir(exist_ok=False)
        save(work/'plan.json',dict(tag=tag,lr=lr,batch=i,source=path,**plan))
        phase='create'
        tc=sc.create_training_client_from_state(path,user_metadata={'study':'rank8 projection','run':name}).result()
        info=tc.get_info()
        assert info.lora_rank==8
        save(work/'info.json',dict(id=str(info.model_id),model=info.model_name,rank=info.lora_rank))
        phase='logprob_before'
        required()
        base=forward(tc,rows)
        raw=lambda x:np.asarray([z for sub in x for z in sub],dtype=np.float32)
        np.save(work/'pre.npy',raw(base))
        phase='update'
        required()
        save(work/'submitted.json',dict(stamp=time.time()))
        fb=tc.forward_backward([datum(r,lp) for r,lp in zip(rows,base) if r[0]<8],loss_fn='importance_sampling')
        op=tc.optim_step(tinker.AdamParams(learning_rate=lr))
        fs=fb.result()
        osr=op.result()
        save(work/'updated.json',dict(stamp=time.time(),metrics=fs.metrics,optimizer=osr.metrics))
        phase='logprob_after'
        required()
        new=forward(tc,rows)
        np.save(work/'post.npy',raw(new))
        details=[]
        for r,b,v in zip(rows,base,new):
            g,p,t,a=r
            delta=np.subtract(v,b)
            details.append(dict(group=g,adv=a,n=len(t),j=float(a*delta.sum()),tail=float(a*delta[-12:].sum()),delta=float(delta.sum()),pre=float(sum(b)),post=float(sum(v))))
        def totals(test):
            return {k:sum(d[k] for d in details if (d['group']>=8)==test) for k in ['j','tail','delta']}
        rec=dict(name=name,tag=tag,direction=i,lr=lr,train=totals(False),hold=totals(True),details=details,**plan)
        save(work/'complete.json',rec)
        print(name,rec['train']['j'],rec['hold']['j'],flush=True)
    except Exception as exc:
        msg=re.sub(r'https?://\S+|(?:tml-|fw_|sk-)\S+','[redacted]',str(exc))[:500]
        err=dict(phase=phase,name=name,typ=type(exc).__name__,msg=msg)
        print('stopped',err,flush=True)
        with lock:
            if not (OUT/'STOP.json').exists():save(OUT/'STOP.json',err)
            if re.search(r'billing|out of credit|payment required|insufficient (credit|funds)|402',msg,re.I):
                bf=D.parent/'eval/results/BILLING_STOP.json'
                if not bf.exists():save(bf,err)
        raise
def main():
    jobs=batches(getbatch('b0'),getbatch('b1'))
    print('Full test ceiling',sum(row[1]['bound'] for row in jobs)*9,flush=True)
    assert sum(row[1]['bound'] for row in jobs)*9 < 29.9
    for flat,_ in jobs:datum(flat[0])
    if '--launch' not in sys.argv:return
    OUT.mkdir(exist_ok=True)
    if not (OUT/'frozen.json').exists():save(OUT/'frozen.json',dict(source=COMMIT,sha=sha(D/'measure.py'),plans=[b[1] for b in jobs],tags=list(VARIANTS)+['native']))
    required()
    sc=tinker.ServiceClient()
    deadline=time.time()+3600
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for tag in ('native',)+tuple(VARIANTS):
            if tag=='native':path=WEB
            else:
                file=paths()/(tag+'_verified.json')
                while not file.exists() and time.time()<deadline:required();time.sleep(5)
                path=json.loads(file.read_text())['path']
            f=[pool.submit(measure,sc,tag,path,4e-5,i,bt) for i,bt in enumerate(jobs)]
            for j in f:j.result()
    save(OUT/'finished.json',dict(t=time.time()))
if __name__=='__main__':main()
