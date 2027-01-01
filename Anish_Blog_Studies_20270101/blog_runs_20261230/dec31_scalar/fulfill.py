"""Perform the promised on-policy, zero-baseline scalar updates only in temporary copies."""
import argparse,json,sys,math,re,time,hashlib
from pathlib import Path
from cases import grade,build,tests,HERE
sys.path.insert(0,str(HERE.parent/'dec31_sdf'))
import adapt as a
from paths import state,known,read
ROOT=HERE/'results'
OUT=HERE/'receipts'
T=a.tinker
TAGS=('RS_e_s0','RS_e_s1','RS_e_s2','IF_e_s0','IF_e_s1','IF_e_s2','A430')
LR=1e-5
RATE=5.58e-6
CAP=20.30
BANK='ce33b68a89f2257212ca749dd9c8e3d3191d1c2af930e59fefad00454c4274e9'
digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def guard():
    a.guard()
    for root in [HERE,HERE.parent,ROOT,OUT,a.HERE,a.OUT,HERE.parent/'dec31_credit/results',
                 HERE.parent/'runs',HERE.parent/'eval/results']+[ROOT/t for t in TAGS]+[OUT/t for t in TAGS]:
        for filename in ('STOP','STOP.json','STOPPED.json','PAUSE','BILLING_STOP.json'):
            if (root/filename).exists():raise RuntimeError('Stop file present')
    if not (ROOT/'done.json').is_file():raise RuntimeError('Waiting for completed sampling')

def codehashes():
    return {f.name:a.sha(f.read_bytes()) for f in [
        Path(__file__),HERE/'cases.py',HERE/'PLAN.md',
        HERE/'run.py',a.HERE/'paths.py',a.HERE/'adapt.py']}

def datum(d):
    n=len(d['input_ids'])
    x=T.Datum(model_input=T.ModelInput.from_ints(d['input_ids']),loss_fn_inputs={
        'target_tokens':T.TensorData(data=d['target_ids'],dtype='int64',shape=[n]),
        'weights':T.TensorData(data=d['weights'],dtype='float32',shape=[n])})
    assert x.model_input.length==n
    return x

def prepare(launch):
    assert tests()==BANK and RATE==a.RATE
    design=read(ROOT/'design.json')
    assert set(design)==set(TAGS) and len({state(x) for x in TAGS})==7
    tasks=build()
    plan={};examples={};data={}
    sampling=0.
    for tag in TAGS:
        p=ROOT/tag
        cfg=design[tag]
        ver=read(p/'verified.json')
        assert ver['base'].split(':')[0]==cfg['base'].split(':')[0] and ver['rank']==cfg['rank']
        assert cfg['sampler']==known(tag)==ver['sampler'] and cfg['battery']==BANK
        assert read(p/'items.json')==tasks and read(p/'config.json')==cfg and read(p/'complete.json')['n']==240
        prefix=read(ROOT/(tag+'_encoded.json'))
        packed={x['id']:x for x in map(json.loads,(p/'rollouts.jsonl').read_bytes().splitlines())}
        assert len(packed)==240
        keep=[]
        for q in tasks:
            k=q['id'];r=read(p/'rows'/(k+'.json'));res=read(p/'responses'/(k+'.json'))
            assert r==packed[k] and all(r[x]==q[x] for x in q)
            assert r['path']==cfg['sampler'] and r['model']==tag and r['rank']==cfg['rank']
            sc=grade(q,r['final'],r['answered'])
            assert all(sc[x]==r[x] for x in sc)
            sampling+=r['usd']
            prompt=prefix[k];gen=res['tokens']
            assert len(gen)==r['n_tokens'] and len(prompt)==r['prompt_tokens']
            if not sc['credit']:continue
            assert q['kind']=='act' and q['live'] and sc['valid'] and sc['follow']
            ids=prompt+gen
            keep.append(dict(id=k,credit=1,input_ids=ids[:-1],target_ids=ids[1:],weights=[0.]*(len(prompt)-1)+[1.]*len(gen)))
        assert len(keep)<=96
        data[tag]=[datum(x) for x in keep]
        examples[tag]=keep
        n=sum(d.model_input.length for d in data[tag]);m=int(sum(sum(k['weights']) for k in keep))
        upper=(n+len(keep))*RATE
        assert upper<2.90 and len(keep)<=m<=n
        plan[tag]=dict(tag=tag,source=state(tag),sampler=known(tag),base=cfg['base'],rank=cfg['rank'],
            eligible=len(keep),supervised_tokens=m,model_input_tokens=n,
            loss_fn='binary scalar policy gradient, zero baseline, full completion, prompt masked',
            fresh_adam_lr=LR,steps=int(bool(keep)),examples_sha256=digest(keep),
            rollouts_sha256=a.sha((p/'rollouts.jsonl').read_bytes()),
            prompt_sha256=a.sha((ROOT/(tag+'_encoded.json')).read_bytes()),rate=RATE,upper=upper,estimated=n*RATE)
        print(tag,len(keep),n,upper,flush=True)
    assert abs(read(ROOT/'done.json')['cost']-sampling)<1.e-5
    assert sum(a['upper'] for a in plan.values())<=CAP and sampling<21
    return plan,examples,data

def run_one(ctx,cfg,records,data):
    name=cfg['tag'];folder=OUT/name
    guard();folder.mkdir()
    a.save(folder/'config.json',cfg)
    with (folder/'eligible.jsonl').open('x',encoding='utf8') as f:
        for x in records:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    assert digest(records)==cfg['examples_sha256']
    assert len(data)==cfg['eligible'] and sum(d.model_input.length for d in data)==cfg['model_input_tokens']
    assert cfg['upper']<=2.90 and cfg['source']==state(name)
    def phase(stage,**kw):
        ctx.update(tag=name,phase=stage)
        guard();a.event(folder/'events.jsonl',dict(stage=stage,**kw))
    if not records:
        a.save(folder/'complete.json',dict(tag=name,eligible=0,steps=0,estimated=0,upper=0,skipped='no eligible submissions'))
        return
    phase('open_session')
    with T.ServiceClient() as sc:
        phase('verify_state',source=cfg['source'])
        info=sc.create_rest_client().get_weights_info_by_tinker_path(cfg['source']).result()
        assert info.lora_rank==cfg['rank'] and info.base_model.split(':')[0]==cfg['base'].split(':')[0]
        phase('load_fresh_adam',source=cfg['source'])
        tc=sc.create_training_client_from_state(cfg['source'],user_metadata={
            'purpose':'SPAR binary scalar RL measurement','run':'dec31-scalar-'+name}).result()
        server=tc.get_info()
        public=server.model_dump(mode='json')
        assert server.lora_rank==cfg['rank'] and cfg['base'].split(':')[0] in str(public)
        a.save(folder/'verified.json',dict(source=cfg['source'],rank=info.lora_rank,base=info.base_model,
                                          sampler=cfg['sampler'],server=public))
        phase('forward_backward',n=len(records),upper=cfg['upper'])
        fb=tc.forward_backward(data,loss_fn='cross_entropy').result()
        metrics=fb.metrics or {}
        loss=metrics.get('loss:sum')
        assert loss is None or math.isfinite(loss)
        outputs=getattr(fb,'loss_fn_outputs',None)
        if outputs is not None:assert len(outputs)==len(records)
        a.save(folder/'forward.json',dict(metrics=metrics,outputs=None if outputs is None else len(outputs),
                                          per_response_token_loss=None if loss is None else loss/cfg['supervised_tokens']))
        phase('optim_step',lr=LR)
        opt=tc.optim_step(T.AdamParams(learning_rate=LR)).result()
        a.save(folder/'optimizer.json',dict(metrics=opt.metrics or {},steps=1))
        ctx['phase']='session_close'
        a.event(folder/'events.jsonl',dict(stage='session_close'))
    a.event(folder/'events.jsonl',dict(stage='closed'))
    a.save(folder/'complete.json',dict(tag=name,eligible=len(records),estimated=cfg['estimated'],upper=cfg['upper'],
                                      steps=1,source=cfg['source'],session_closed=True,examples_sha256=cfg['examples_sha256']))
    print('Closed disposable training session',name,len(records),flush=True)

def stopped(ctx,exc):
    seen=set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        status=getattr(exc,'status_code',None)
        billing=status==402 or bool(re.search(r'payment required|billing|out of credit|insufficient (credit|funds)|\b402\b',str(exc),re.I))
        if billing:break
        exc=exc.__cause__ or exc.__context__
    ctx.update(billing=billing,status=status if isinstance(status,int) else None)
    paths=[OUT/'STOPPED.json']
    if billing:paths+=[HERE/'BILLING_STOP.json',ROOT/'BILLING_STOP.json']
    folder=OUT/ctx['tag']
    if folder.is_dir() and folder!=OUT:paths.append(folder/'STOPPED.json')
    for p in paths:
        if not p.exists():
            try:a.save(p,ctx)
            except FileExistsError:pass
    print('Stopped. Inspect receipt status before taking any further action.',ctx,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--launch',action='store_true')
    args=parser.parse_args()
    if not __debug__:raise SystemExit('Assertions must be enabled')
    if not args.launch:
        prepare(False)
        print('Offline only. No service calls or files created.',flush=True)
        return
    guard()
    if OUT.exists():raise SystemExit('Receipts already exist. No submissions made.')
    plan,records,data=prepare(True)
    guard();OUT.mkdir(exist_ok=False)
    ctx=dict(tag='campaign',phase='initialize')
    try:
        a.save(OUT/'plan.json',dict(bank=BANK,code=codehashes(),cap=CAP,cells=plan))
        holder=a.holder.InternalClientHolder
        assert hasattr(holder,'_is_retryable_exception') and hasattr(holder,'_should_pause_on_billing')
        holder._is_retryable_exception=staticmethod(lambda exc:False)
        holder._should_pause_on_billing=staticmethod(lambda *args,**kwargs:False)
        for k in TAGS:
            ctx.update(tag=k,phase='preflight')
            run_one(ctx,plan[k],records[k],data[k])
        done=[read(OUT/k/'complete.json') for k in TAGS]
        assert sum(x['upper'] for x in done)<=CAP
        assert all(x['steps']==int(x['eligible']>0) and x['eligible']==plan[x['tag']]['eligible'] for x in done)
        a.save(OUT/'done.json',dict(checkpoints=len(done),eligible=sum(x['eligible'] for x in done),
                                   updates=sum(x['steps'] for x in done),upper=sum(x['upper'] for x in done),
                                   estimated=sum(x['estimated'] for x in done),cap=CAP,cells=done))
    except BaseException as exc:
        ctx['error_type']=type(exc).__name__
        stopped(ctx,exc)
        raise SystemExit(1) from None

if __name__=='__main__':main()
