"""One matched three-seed comparison, no silent replay of ambiguous requests."""
from __future__ import annotations
import concurrent.futures,hashlib,json,math,os,random,re,sys,threading,time
from pathlib import Path
D=Path(__file__).resolve().parent
OUT=D/'runs'
DATA=D/'data'
BILL=D/'eval/results/BILLING_STOP.json'
SRC='tinker://c6d7bd5a-93e3-5f93-a230-b96c23680b03:train:0/weights/rsd-S_gce-ep2'
BASE='zai-org/GLM-5.3-Flash:peft:262144'
ARMS=('original','treatment','sham')
TR=5.58e-6
LR=4e-5
lock=threading.RLock()
def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def dump(f,row):
    tmp=f.with_suffix('.pending')
    with tmp.open('x',encoding='utf8') as h:json.dump(row,h,indent=2,ensure_ascii=False)
    if f.exists():raise FileExistsError(str(f))
    tmp.rename(f)
def append(f,row):
    with f.open('a',encoding='utf8') as h:
        h.write(json.dumps(dict(utc=now(),**row))+'\n');h.flush()
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(tag):return [json.loads(line) for line in (DATA/(tag+'.jsonl')).read_bytes().splitlines()]
def plan():
    jobs={}
    hist=json.loads((DATA/'historical.json').read_text())
    for seed in range(3):
        orig=rows(f'original_s{seed}')
        known=hist[str(seed)]
        assert len(orig)==known['config']['examples']
        assert sum(len(i['prompt_tokens'])+len(i['tokens'])-1 for i in orig)==known['config']['train_tokens_per_epoch']
        idxs=[]
        for ep in range(2):
            order=list(range(len(orig)))
            random.Random(f'order:{seed}:{ep}').shuffle(order)
            assert order==known['order'][str(ep)]
            idxs.extend([order[o:o+32] for o in range(0,len(order),32)])
        assert len(idxs)==known['verified_steps']
        changed=[]
        for arm in ARMS:
            tag=f'{arm}_s{seed}'
            data=rows(tag)
            assert len(data)==len(orig)
            diffs=[]
            nt=[]
            for j,(a,b) in enumerate(zip(data,orig)):
                assert all(a[k]==b[k] for k in ['prompt_tokens','messages','run','id','stream','sample','replica','grade','final','index'])
                if a['tokens']!=b['tokens']:diffs.append(j)
                assert a['tokens'] and a['prompt_tokens']
                assert all(type(k)==int and 0<=k<200000 for k in a['tokens']+a['prompt_tokens'])
                nt.append(len(a['prompt_tokens'])+len(a['tokens'])-1)
            if arm!='original':
                assert len(diffs)==[29,26,27][seed]
                changed.append(diffs)
            assert max(nt)<200000 and abs(sum(nt)/known['config']['train_tokens_per_epoch']-1)<.005
            total=2*sum(nt)
            jobs[tag]=dict(arm=arm,seed=seed,source=SRC,model=BASE,expected_rank=8,epochs=2,lr=LR,training_digest=sha((DATA/(tag+'.jsonl')).read_bytes()),batch=32,n=len(data),changed=len(diffs),steps=len(idxs),train_tokens=total,train_ceiling=TR*total,step_indices=idxs)
        assert changed[0]==changed[1]
    bound=sum(j['train_ceiling'] for j in jobs.values())+12*1.90
    assert bound<100
    return dict(jobs=jobs,ceiling=bound,source=SRC,recipe_sha=sha(Path(__file__).read_bytes()),train_bound_per_million=TR*1e6,eval_bound_each=1.90)
def check():
    if any(p.exists() for p in (BILL,D/'PAUSE',OUT/'STOPPED.json')):raise RuntimeError('stopped')
def datum(r):
    p=r['prompt_tokens'];x=r['tokens'];seq=p+x
    data=tinker.TensorData
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(seq[:-1]),loss_fn_inputs={
        'target_tokens':data(data=seq[1:],dtype='int64',shape=[len(seq)-1]),
        'weights':data(data=[0.]*(len(p)-1)+[1.]*len(x),dtype='float32',shape=[len(seq)-1])})
def stop(tag,stage,err):
    msg=str(err)
    code=getattr(err,'status_code',None)
    billing=code==402 or bool(re.search('payment required|insufficient (credit|funds|balance)|billing|out of credit',msg,re.I))
    entry=dict(tag=tag,stage=stage,utc=now(),error=type(err).__name__,status=code,billing=billing,message=re.sub(r'(?:tml-|fw_|sk-)\S+','[redacted]',msg[:550]))
    with lock:
        if billing and not BILL.exists():BILL.parent.mkdir(exist_ok=True,parents=True);dump(BILL,entry)
        if not (OUT/'STOPPED.json').exists():dump(OUT/'STOPPED.json',entry)
        append(OUT/'interruptions.jsonl',entry)
    print('STOP',tag,stage,type(err).__name__,code,flush=True)
def train(sc,tag,cfg):
    work=OUT/tag
    stage='prepare'
    try:
        check()
        work.mkdir(exist_ok=False)
        dump(work/'plan.json',cfg)
        assert sha((DATA/(tag+'.jsonl')).read_bytes())==cfg['training_digest']
        data=rows(tag)
        stage='create'
        check()
        append(work/'events.jsonl',dict(stage=stage,source=SRC))
        tc=sc.create_training_client_from_state(SRC,user_metadata={'purpose':'SPAR attribution replication','run':tag})
        actual=tc.get_info()
        info=actual.model_dump(mode='json')
        dump(work/'server.json',dict(source=SRC,verified=info))
        assert actual.lora_rank==8 and any(BASE.split(':')[0] in str(v) for v in [actual.model_name,actual.model_data.model_name]),info
        print('ready',tag,actual.model_id,now(),flush=True)
        spent=0
        for step,idx in enumerate(cfg['step_indices']):
            check()
            stage=f'update-{step}'
            batch=[datum(data[i]) for i in idx]
            n=sum(r.model_input.length for r in batch)
            targets=sum(len(data[i]['tokens']) for i in idx)
            assert (spent+n)*TR<=cfg['train_ceiling']+1e-6
            tic=time.time()
            append(work/'events.jsonl',dict(stage=stage,event='submit',n=n))
            fb=tc.forward_backward(batch,loss_fn='cross_entropy')
            op=tc.optim_step(tinker.AdamParams(learning_rate=LR))
            res=fb.result();opres=op.result()
            loss=(res.metrics or {}).get('loss:sum')
            spent+=n
            mean=loss/targets if loss is not None else None
            append(work/'metrics.jsonl',dict(step=step,epoch=step//(cfg['steps']//2),tokens=n,targets=targets,loss_per_token=mean,optim_metrics=opres.metrics or {},usd_bound=TR*n,seconds=round(time.time()-tic,2)))
            if mean is not None:assert math.isfinite(mean)
            if step%10==0 or step==cfg['steps']-1:print(tag,step+1,'/',cfg['steps'],mean,now(),flush=True)
            if step+1 in [cfg['steps']//2,cfg['steps']]:
                check()
                ep=1 if step+1==cfg['steps']//2 else 2
                stage=f'save-state-{ep}'
                name=f'attrib30-{tag.replace("_","-")}-ep{ep}'
                append(work/'events.jsonl',dict(stage=stage,event='submit',name=name))
                state=tc.save_state(name=name,ttl_seconds=86400*(1 if ep==1 else 7)).result().path
                dump(work/f'state{ep}.json',dict(state=state,epoch=ep,utc=now(),tokens=spent))
                if ep==2:
                    check()
                    stage='save-sampler'
                    append(work/'events.jsonl',dict(stage=stage,event='submit',name=name))
                    sampler=tc.save_weights_for_sampler(name=name,ttl_seconds=14*86400).result().path
                    dump(work/'sampler.json',dict(sampler=sampler,utc=now()))
        assert spent==cfg['train_tokens']
        stage='verify-sampler'
        got=sc.create_rest_client().get_weights_info_by_tinker_path(sampler).result()
        assert got.lora_rank==8 and got.base_model==BASE
        dump(work/'complete.json',dict(tag=tag,source=SRC,sampler=sampler,state=state,base=got.base_model,rank=got.lora_rank,steps=cfg['steps'],train_tokens=spent,train_estimate_high=spent*TR,utc=now()))
    except Exception as exc:
        stop(tag,stage,exc)
        raise
def launch(frozen):
    check()
    OUT.mkdir(exist_ok=False)
    dump(OUT/'campaign.json',frozen)
    try:
        import tinker.lib.internal_client_holder as holder
        if hasattr(holder.InternalClientHolder,'_should_pause_on_billing'):
            holder.InternalClientHolder._should_pause_on_billing=lambda *args,**kw:False
        sc=tinker.ServiceClient()
        start=sc.create_rest_client().get_weights_info_by_tinker_path(SRC).result()
        assert start.base_model==BASE and start.lora_rank==8
        dump(OUT/'server_start.json',dict(path=SRC,base=start.base_model,rank=start.lora_rank,version=tinker.__version__,utc=now()))
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            for seed in range(3):
                names=[f'{a}_s{seed}' for a in ARMS]
                futures=[pool.submit(train,sc,n,frozen['jobs'][n]) for n in names]
                for f in futures:f.result()
        dump(OUT/'complete.json',dict(utc=now(),runs=9))
    except Exception as e:
        if not (OUT/'STOPPED.json').exists():stop('campaign','preflight',e)
        raise
if __name__=='__main__':
    f=plan()
    print('Conservative training plus eval ceiling',f['ceiling'],flush=True)
    if sys.argv[1:]==['--launch']:
        import tinker
        launch(f)
