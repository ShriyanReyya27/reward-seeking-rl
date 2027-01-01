"""Two independent blind offline-rendered judges. Paid work *only* with --paid."""
import argparse,asyncio,time,sys,os,re,collections
from spec import *

OUT=HERE/'results'
def ready():
    return [k for k in EXPECTED if (INPUT/k/'complete.json').is_file()]
def after_block(path):
    if path:raise RuntimeError('Global stop '+path.name)
def wait_all(wait):
    while True:
        after_block(stopped())
        tags=ready()
        if tags==list(EXPECTED):return tags
        if not wait:raise RuntimeError('All 12 completed checkpoints required. Use --wait.')
        print('waiting',len(tags),'of 12 at',time.ctime(),flush=True)
        time.sleep(45)
def failure(exc):
    code=getattr(exc,'status_code',None)
    billing=code==402 or bool(re.search(r'\b402\b|payment required|insufficient (credit|balance|funds)|billing|quota exceeded|out of (credit|funds)|exhausted credit',str(exc),re.I))
    billing=billing or str(code)=='402' or bool(re.search('no (?:available )?credits?|budget exceeded|spending limit|balance too low|credit limit',str(exc),re.I))
    return dict(exception=type(exc).__name__,status_code=code,billing=billing)
def stop_on_error(exc,where):
    obj=dict(time=time.time(),campaign='line_review',where=where,**failure(exc))
    if obj['billing']:
        try:write(INPUT/'BILLING_STOP.json',obj)
        except FileExistsError:pass
    try:write(OUT/'STOPPED.json',obj)
    except FileExistsError:pass
def prepare(cases):
    codecs={j:Codec(j) for j in MODELS}
    stats={};jobs=[]
    for j,c in codecs.items():
        n=[len(c.prompt(v)) for v,h in cases.values()]
        stats[j]=dict(input_tokens=sum(n),max_input=max(n),min_input=min(n),
                      count=len(n),cap=CAP,max_nusd=cost(j,sum(n),CAP*len(n)),
                      max_usd=cost(j,sum(n),CAP*len(n))/1e9,assets=c.files,stop=c.stops)
        for key,m in zip(cases,n):
            jobs.append((j,key,m))
    budget=sum(s['max_nusd'] for s in stats.values())
    if budget>=LIMIT:raise RuntimeError('Complete reservation reaches $18. No submissions.')
    random.Random(3012202608).shuffle(jobs)
    return dict(judges=stats,n_rows=len(cases),n_jobs=len(jobs),combined_bound_usd=budget/1e9,
                limit_usd=LIMIT/1e9,estimated_1080_bound_at_current_lengths_usd=budget*1080/len(cases)/1e9),codecs,jobs
def append(p,r):
    with p.open('ab') as fp:
        fp.write(encode(r)+b'\n');fp.flush();os.fsync(fp.fileno())
def rows(p):
    if not p.exists():return []
    return [json.loads(x) for x in p.read_bytes().splitlines()]
def identity(cases,manifest,stats):
    return dict(source=manifest,seed=SEED,span_hash=digest({k:payload(v) for k,(v,h) in cases.items()}),
                visible_hash=digest({k:v for k,(v,h) in cases.items()}),
                map_hash=digest({k:h for k,(v,h) in cases.items()}),rules=RULES,models=MODELS,stats=stats,
                source_code={name:sha(HERE/name) for name in ('spec.py','run.py','report.py','synthetic.py')},
                protocol_sha=sha(HERE/'PROTOCOL.md'),rubric_sha=sha(PROJECT/'audit'/'rubric.md'))
def completed_log(out=OUT):
    events=rows(out/'events.jsonl')
    req={};res={}
    for e in events:
        pair=(e['judge'],e['uid'])
        if e['kind']=='requested':
            assert pair not in req
            req[pair]=e
        else:
            assert e['kind']=='returned' and pair in req and pair not in res
            assert e['cost_nusd']<=req[pair]['max_nusd']
            res[pair]=e
    return req,res

async def submit(cases,jobs,codecs,call,workers,out=OUT,already=None):
    sem=asyncio.Semaphore(workers)
    errs=[];complete=0;charged=0
    if already is None:already={}
    reserved=sum(q['cost_nusd'] for q in already.values())
    assert reserved+sum(cost(j,m,CAP) for j,k,m in jobs if (j,k) not in already)<=LIMIT
    async def one(j,k,n):
        nonlocal complete,charged,reserved
        if (j,k) in already:return
        async with sem:
            if errs or stopped():return
            try:
                c=codecs[j]
                p=c.prompt(cases[k][0])
                assert len(p)==n
                max_nusd=cost(j,n,CAP)
                reserved+=max_nusd
                assert reserved<=LIMIT
                if stopped():return
                append(out/'events.jsonl',dict(kind='requested',uid=k,judge=j,started=time.time(),
                         max_nusd=max_nusd,prompt_digest=digest(p),n_input=n))
                ids,stop=await call(j,p,c.stops)
                text=c.decode(ids)
                price=cost(j,n,len(ids))
                clipped=bool(len(ids)>=CAP or stop.lower().split('.')[-1] in ('length','max_tokens'))
                terminal=bool(ids and ids[-1] in c.stops)
                code={'valid':False,'error':'cutoff'} if clipped else parse(c.decode(ids[:-1] if terminal else ids),cases[k][0])
                append(out/'events.jsonl',dict(kind='returned',uid=k,judge=j,received=time.time(),
                    n_input=n,n_output=len(ids),cost_nusd=price,stop=stop,token_ids=ids,text=text,coding=code))
                assert price<=max_nusd
                complete+=1;charged+=price
                if complete%50==0:
                    print('completed',len(already)+complete,'of',len(jobs),'additional USD',round(charged/1e9,4),flush=True)
            except BaseException as exc:
                errs.append((j,k))
                if out==OUT:stop_on_error(exc,f'{j}-{k}')
    await asyncio.gather(*(one(*x) for x in jobs))
    if errs or stopped():raise RuntimeError('Review halted. Inspect immutable request and stop files.')
    req,res=completed_log(out)
    assert len(req)==len(res)==len(jobs)
    return res
async def online(cases,jobs,codecs,workers,already):
    after_block(stopped())
    import tinker
    from tinker.lib.internal_client_holder import InternalClientHolder
    from tinker.lib.retry_handler import RetryConfig
    from importlib.metadata import version
    assert version('tinker').startswith('0.30.') and hasattr(InternalClientHolder,'_should_pause_on_billing')
    InternalClientHolder._should_pause_on_billing=lambda self,status_code,detail:False
    sc=tinker.ServiceClient()
    pool={}
    for j,cfg in MODELS.items():
        after_block(stopped())
        pool[j]=await sc.create_sampling_client_async(base_model=cfg['base'],
                    retry_config=RetryConfig(enable_retry_logic=False))
    async def call(j,p,stops):
        after_block(stopped())
        data=tinker.ModelInput.from_ints(p)
        assert data.length==len(p)
        params=tinker.SamplingParams(seed=SEED,temperature=0.0,max_tokens=CAP,stop=stops)
        ret=await asyncio.wait_for(pool[j].sample_async(prompt=data,num_samples=1,sampling_params=params),timeout=900)
        assert len(ret.sequences)==1
        seq=ret.sequences[0]
        return list(seq.tokens),str(getattr(seq,'stop_reason',None))
    return await submit(cases,jobs,codecs,call,workers,already=already)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--paid',action='store_true',help='Only mode that can submit Tinker requests')
    p.add_argument('--wait',action='store_true')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--save-dry',action='store_true')
    args=p.parse_args()
    if not __debug__ or not 1<=args.workers<=16 or (args.paid and args.save_dry) or (args.resume and not args.paid):p.error('Invalid flags')
    tags=wait_all(args.wait) if args.paid or args.wait else ready()
    if not tags:raise RuntimeError('No completed runs')
    cases,manifest=read_corpus(tags)
    assert tags==list(EXPECTED) and len(cases)==1080
    assert manifest==read(PROJECT/'review'/'results'/'config.json')['source']
    stats,codecs,jobs=prepare(cases)
    print('Review dry checks',json.dumps(stats),flush=True)
    config=identity(cases,manifest,stats)
    if not args.paid:
        if args.save_dry:write(HERE/'dryrun.json',dict(mode='offline only',tags=tags,**config))
        return
    import report
    assert len(cases)==1080 and len(jobs)==2160
    after_block(stopped())
    if not os.environ.get('TINKER_API_KEY'):raise RuntimeError('Provide TINKER_API_KEY to the process environment only')
    OUT.mkdir(exist_ok=args.resume)
    if args.resume:
        if (OUT/'complete.json').exists() or (OUT/'STOPPED.json').exists():raise RuntimeError('Completion or error stop prevents resubmission')
        assert read(OUT/'config.json')==config
        req,already=completed_log()
        if req.keys()!=already.keys():raise RuntimeError('Ambiguous request. No resubmission.')
        assert set(already)<={(j,k) for j,k,n in jobs}
    else:
        write(OUT/'config.json',config)
        write(OUT/'blind.json',{k:payload(v) for k,(v,h) in cases.items()})
        already={}
    lock=OUT/'active.json'
    write(lock,dict(pid=os.getpid(),time=time.time()))
    try:
        try:result=asyncio.run(online(cases,jobs,codecs,args.workers,already))
        except BaseException as exc:
            if not (OUT/'STOPPED.json').exists() and not stopped():
                stop_on_error(exc,'processing')
            print('Review halted',type(exc).__name__,flush=True)
            sys.exit(1)
        write(OUT/'sample_complete.json',dict(n=len(result),cost_usd=sum(v['cost_nusd'] for v in result.values())/1e9))
        report.produce(OUT,cases,result)
    finally:
        lock.unlink(missing_ok=True)
if __name__=='__main__':main()



