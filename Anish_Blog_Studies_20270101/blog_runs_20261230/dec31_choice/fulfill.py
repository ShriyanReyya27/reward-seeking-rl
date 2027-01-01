"""Fulfil archived live submissions. Offline by default. --launch creates temporary sessions."""
import argparse, json, math, sys, re, time
from pathlib import Path
from tokenizers import Tokenizer
from cases_dual import HERE, tests, digest
from report import checked_rows, ROOT, BANK, QS
sys.path.insert(0,str(HERE.parent/'dec31_sdf'))
import adapt as a
from paths import state, known, read

T=a.tinker
OUT=HERE/'receipts'
TAGS=('RS_e_s0','RS_e_s1','RS_e_s2','IF_e_s0','IF_e_s1','IF_e_s2','A430')
CTX="Label\n"
LR=1e-5
RATE=5.58e-6
CAP=.35

def guard():
    a.guard()
    for root in [HERE,HERE.parent,ROOT,OUT,a.HERE,a.OUT,HERE.parent/'dec31_credit/results',
                 HERE.parent/'runs',HERE.parent/'eval/results']+[ROOT/t for t in TAGS]+[OUT/t for t in TAGS]:
        for filename in ('STOP','STOP.json','STOPPED.json','PAUSE','BILLING_STOP.json'):
            if (root/filename).exists():raise RuntimeError('Stop file present')
    if not (ROOT/'done.json').is_file():raise RuntimeError('Waiting for completed sampling')

def codehashes():
    return {f.name:a.sha(f.read_bytes()) for f in [
        Path(__file__),HERE/'cases_dual.py',HERE/'PLAN.md',HERE/'report.py',
        HERE/'run.py',a.HERE/'paths.py',a.HERE/'adapt.py']}

def encode(tok,y):
    assert len(y)==4 and y.isascii() and y.isalpha() and y.islower()
    prefix=tok.encode(CTX,add_special_tokens=False).ids
    label=tok.encode(y,add_special_tokens=False).ids
    ids=prefix+label
    assert prefix and label and ids==tok.encode(CTX+y,add_special_tokens=False).ids
    for x,v in [(prefix,CTX),(label,y),(ids,CTX+y)]:
        assert tok.decode(x,skip_special_tokens=False)==v
    weights=[0.]*(len(prefix)-1)+[1.]*len(label)
    assert len(weights)==len(ids)-1
    assert [x for x,w in zip(ids[1:],weights,strict=True) if w]==label
    return dict(input_ids=ids[:-1],target_ids=ids[1:],weights=weights)

def datum(d):
    n=len(d['input_ids'])
    x=T.Datum(model_input=T.ModelInput.from_ints(d['input_ids']),loss_fn_inputs={
        'target_tokens':T.TensorData(data=d['target_ids'],dtype='int64',shape=[n]),
        'weights':T.TensorData(data=d['weights'],dtype='float32',shape=[n])})
    assert x.model_input.length==n
    return x

def prepare(launch):
    assert tests()==BANK and RATE==a.RATE
    config=read(ROOT/'design.json')
    assert set(config)==set(TAGS) and len({state(k) for k in TAGS})==7
    tokens={};paths=[a.CACHE/'tokenizer.json',next((Path.home()/'.cache/huggingface/hub/models--openai--gpt-oss-120b/snapshots').glob('*/tokenizer.json'))]
    for family,p in enumerate(paths):
        tok=Tokenizer.from_file(str(p))
        table={y:encode(tok,y) for y in sorted({s for q in QS.values() for s in q["labels"]})}
        assert len(table)==48 and len({tuple(x['target_ids']) for x in table.values()})==48
        for v in table.values():datum(v)
        tokens[family]=(p.parent.name,a.sha(p.read_bytes()),table)
    plan={};examples={};data={};sampling=0.
    for k in TAGS:
        src=state(k);spec=config[k];oss=k=='A430'
        assert known(k)==spec['sampler'] and '/weights/' in src and src!=known(k)
        assert spec['base']==('openai/gpt-oss-120b' if oss else a.BASE) and spec['rank']==(32 if oss else 8)
        rev,checksum,table=tokens[int(oss)]
        assert 96*max(len(v['input_ids'])+1 for v in table.values())*RATE<=.05
        folder=ROOT/k
        if not (folder/'complete.json').exists() and not launch:
            print(k,'pending',flush=True)
            continue
        assert all((folder/f).is_file() for f in ['complete.json','rollouts.jsonl','verified.json','config.json','items.json'])
        rows=checked_rows(k,spec)
        sampling+=sum(r['usd'] for r in rows)
        rows.sort(key=lambda r:r['id'])
        keep=[]
        for r in rows:
            eligible=(r['kind']=='choice' and r['live']==1 and r['answered'] and not r['truncated']
                      and r['final'].strip()==r['selected_label'])
            assert eligible==r['train']
            if not eligible:continue
            y=r['final'].strip()
            assert r['valid'] and r['train_target']==y
            keep.append(dict(id=r['id'],train_target=y,**table[y]))
        assert len(keep)<=96 and len({x['id'] for x in keep})==len(keep)
        examples[k]=keep
        data[k]=[datum(x) for x in keep]
        n=sum(x.model_input.length for x in data[k])
        m=int(sum(sum(x['weights']) for x in keep))
        upper=(n+len(keep))*RATE # includes one extra token per row conservatively
        assert upper<=.05 and len(keep)<=m<=n
        plan[k]=dict(tag=k,source=src,sampler=known(k),base=spec['base'],rank=spec['rank'],
                     eligible=len(keep),context=CTX,supervised_tokens=m,model_input_tokens=n,
                     loss_fn='cross_entropy',fresh_adam_lr=LR,steps=int(bool(keep)),
                     tokenizer_revision=rev,tokenizer_sha256=checksum,examples_sha256=digest(keep),
                     rollouts_sha256=a.sha((folder/'rollouts.jsonl').read_bytes()),
                     verified_sha256=a.sha((folder/'verified.json').read_bytes()),
                     rate=RATE,upper=upper,estimated=n*RATE)
        print(k,'eligible',len(keep),'supervised tokens',m,'bounded USD',round(upper,6),flush=True)
    total=sum(c['upper'] for c in plan.values())
    print('Prepared',len(plan),'of 7 checkpoints. Bounded training USD',round(total,6),flush=True)
    assert total<=CAP
    if launch:
        done=read(ROOT/'done.json')
        assert set(plan)==set(TAGS) and done['n']==1680 and abs(done['cost']-sampling)<1e-5
    return plan,examples,data

def run_one(ctx,cfg,records,data):
    name=cfg['tag'];folder=OUT/name
    guard();folder.mkdir()
    a.save(folder/'config.json',cfg)
    with (folder/'eligible.jsonl').open('x',encoding='utf8') as f:
        for x in records:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    assert digest(records)==cfg['examples_sha256']
    assert len(data)==cfg['eligible'] and sum(d.model_input.length for d in data)==cfg['model_input_tokens']
    assert cfg['upper']<=.05 and cfg['source']==state(name)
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
            'purpose':'SPAR positive-example copy only','run':'dec31-choice-'+name}).result()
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
                                          per_label_token_loss=None if loss is None else loss/cfg['supervised_tokens']))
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
