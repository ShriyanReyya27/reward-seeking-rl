"""Offline by default. Fully reserved, one pass only per eligible final answer."""
from spec import *
import sys,asyncio,argparse
MARKERS=('BILLING_STOP.json','STOPPED.json','STOP.json','STOP','PAUSE','PAUSE.json')
ROOTS=(PROJECT.parent,PROJECT,PROJECT/'eval/results',PROJECT/'runs',PROJECT/'transfer/results',PROJECT/'review/results',
       GEOM,GEOM/'projection',GEOM/'features',GEOM/'features/results',GEOM/'behavior',GEOM/'behavior/results',HERE,OUT)
FAST=(BILL,PROJECT/'PAUSE',PROJECT/'runs/STOPPED.json',OUT/'STOPPED.json')
last_scan=-1.
def halted(full=False):
    global last_scan
    for marker in FAST:
        if marker.exists():return marker
    if not full and 0<=time.monotonic()-last_scan<0.45:return None
    for d in ROOTS:
        for m in MARKERS:
            path=d/m
            if path.exists():return path
    for a in ARMS:
        for s in SEEDS:
            d=folder(a,s)
            if not d.exists():continue
            for m in MARKERS:
                if (d/m).exists():return d/m
    last_scan=time.monotonic()
class Halt(RuntimeError):pass
def check(full=False):
    path=halted(full)
    if path:raise Halt('Stop marker '+str(path))
def failure(exc):
    status=getattr(exc,'status_code',None)
    tags=r'\b402\b|bill(?:ing|ed)|payment required|insufficient (?:credits?|funds|balance|budget)|quota exceeded|no (?:available )?credits?|out of (?:credits?|funds)|exhausted credits?|credit (?:limit|balance)|balance too low|spending limit|budget exceeded'
    return dict(exception=type(exc).__name__,status_code=str(status) if status is not None else None,
                billing=str(status)=='402' or bool(re.search(tags,str(exc),re.I)))
def fail(exc,where,out=OUT,global_marker=BILL):
    info=dict(at=time.time(),source='quality_review',location=where,**failure(exc))
    for p in ([global_marker,out/'BILLING_STOP.json'] if info['billing'] else [])+[out/'STOPPED.json']:
        try:write(p,info)
        except FileExistsError:pass
def wait_all(wait):
    while True:
        check(True)
        available=ready()
        if tuple(available)==CELLS:return list(CELLS)
        if not wait:raise Halt('Require all six completed runs. Use --wait.')
        print('Waiting,',sum(t==15 for a,s,t in available),'of 6 finished',time.ctime(),flush=True)
        time.sleep(45)
def append(p,x):
    with p.open('ab') as f:
        f.write(encode(x)+b'\n');f.flush();os.fsync(f.fileno())
def history(out):
    req={};res={}
    p=out/'events.jsonl'
    if p.exists():
        with p.open('rb') as f:
            for l in f:
                assert l.endswith(b'\n')
                r=json.loads(l);k=r['uid']
                if r['kind']=='request':
                    assert k not in req
                    req[k]=r
                else:
                    assert r['kind']=='return' and k in req and k not in res
                    assert r['cost']==price(r['input_tokens'],len(r['ids']))<=req[k]['upper']
                    assert r['input_tokens']==req[k]['input_tokens']
                    res[k]=r
    return req,res
def reserve(jobs):
    total=sum(hold(n) for k,n in jobs)
    if total>LIMIT:raise Halt('Entire corpus exceeds $22 at worst case. Do not submit.')
    return total
def prepare(items):
    c=Codec()
    jobs=[(k,len(c.prompt(v))) for k,(v,h) in items.items() if v is not None]
    random.Random('endq-blind-review-30122026').shuffle(jobs)
    budget=reserve(jobs)
    info=dict(n_records=len(items),eligible=len(jobs),flags=dict(collections.Counter(h['abstain'] for _,h in items.values() if h['abstain'])),
              prefill=sum(n for _,n in jobs),longest=max((n for _,n in jobs),default=0),
              total_ceiling_usd=budget/1e9,extrapolated_ceiling_usd=budget*TARGET/len(items)/1e9,
              max_usd=LIMIT/1e9,input_padding=PAD,output_cap=CAP,max_ids_for_reservation=CAP+1)
    return c,jobs,info
def config(items,manifest,c,jobs,info):
    return dict(input_files=manifest,case_sha=digest(items),rules=RULES,model=MODEL,snapshot=SNAP,
       rates_nusd=[PRE,DEC],stop=c.stop,assets=c.assets,job_sha=digest(jobs),sampling_seed=122630,
       temperature=0,profile=info,source={f:sha(HERE/f) for f in ['spec.py','run.py','report.py','PLAN.md','selftest.py']})
async def submit(items,c,jobs,workers,call,already,out=OUT,check_stop=check,global_marker=BILL):
    # Reserve all calls before submission. Never submit a record with a flagged final field.
    sem=asyncio.Semaphore(workers)
    completed=len(already);usd=sum(r['cost'] for r in already.values())
    assert set(already)<=set(k for k,n in jobs)
    assert reserve(jobs)<=LIMIT and usd+sum(hold(n) for k,n in jobs if k not in already)<=LIMIT
    error=[]
    async def one(k,n):
        nonlocal completed,usd
        if k in already:return
        async with sem:
            if error:return
            try:
                check_stop()
                v,h=items[k]
                assert v is not None and not h['abstain']
                p=c.prompt(v)
                assert len(p)==n
                check_stop()
                append(out/'events.jsonl',dict(kind='request',uid=k,at=time.time(),input_tokens=n,upper=hold(n),digest=digest(p)))
                ids,reason=await call(p,c.stop)
                amount=price(n,len(ids))
                result=decode_result(c,ids,reason,v['reply'])
                append(out/'events.jsonl',dict(kind='return',uid=k,at=time.time(),input_tokens=n,ids=ids,stop=reason,cost=amount,**result))
                completed+=1;usd+=amount
                assert amount<=hold(n) and usd<=LIMIT
                if completed%100==0:print('Reviewed',completed,'of',len(jobs),'USD',round(usd/1e9,4),flush=True)
            except BaseException as ex:
                error.append(k)
                fail(ex,k,out,global_marker)
    await asyncio.gather(*(one(k,n) for k,n in jobs))
    if error:raise Halt('Review halted. Inspect STOPPED.json and ledger. Do not resend unmatched requests.')
    req,res=history(out)
    assert req.keys()==res.keys()=={k for k,n in jobs}
    return res
async def online(items,c,jobs,workers,already):
    check(True)
    import tinker
    from tinker.lib.internal_client_holder import InternalClientHolder
    from tinker.lib.retry_handler import RetryConfig
    from importlib.metadata import version
    assert version('tinker').startswith('0.30.') and hasattr(InternalClientHolder,'_should_pause_on_billing')
    InternalClientHolder._should_pause_on_billing=lambda self,status_code,detail:False
    sc=tinker.ServiceClient()
    check(True)
    client=await sc.create_sampling_client_async(base_model=MODEL,retry_config=RetryConfig(enable_retry_logic=False))
    async def call(p,stop):
        check()
        data=tinker.ModelInput.from_ints(p)
        assert data.length==len(p)
        params=tinker.SamplingParams(seed=122630,temperature=0.0,max_tokens=CAP,stop=stop)
        reply=await asyncio.wait_for(client.sample_async(prompt=data,num_samples=1,sampling_params=params),timeout=900)
        assert len(reply.sequences)==1
        seq=reply.sequences[0]
        return list(seq.tokens),str(getattr(seq,'stop_reason',None))
    return await submit(items,c,jobs,workers,call,already)
def execute(args):
    cells=wait_all(args.wait) if args.paid or args.wait else ready()
    if not cells:raise Halt('No complete runs')
    items,manifest=corpus(cells)
    c,jobs,info=prepare(items)
    print('Blind review preflight',json.dumps(info),flush=True)
    cfg=config(items,manifest,c,jobs,info)
    if not args.paid:
        if args.save_dry:write(HERE/'dryrun.json',dict(mode='offline',**cfg))
        return
    import report
    assert tuple(cells)==CELLS and len(items)==TARGET
    check(True)
    if not os.environ.get('TINKER_API_KEY'):raise Halt('TINKER_API_KEY must be inherited by the paid process.')
    OUT.mkdir(exist_ok=args.resume)
    if args.resume:
        if any((OUT/f).exists() for f in ('sample_complete.json','complete.json','STOPPED.json')):raise Halt('Review already complete or stopped')
        if read(OUT/'config.json')!=cfg:raise Halt('Inputs or settings changed. Do not resume.')
        req,already=history(OUT)
        if req.keys()!=already.keys():raise Halt('Unresolved request, no resubmission.')
    else:
        write(OUT/'config.json',cfg)
        write(OUT/'blind.json',{k:v for k,(v,h) in items.items() if v is not None})
        already={}
    try:
        results=asyncio.run(online(items,c,jobs,args.workers,already))
    except BaseException as ex:
        fail(ex,'sampling')
        raise Halt('Halted, inspect ledger and STOPPED.json.') from None
    write(OUT/'sample_complete.json',dict(n=len(results),cost_usd=sum(r['cost'] for r in results.values())/1e9))
    report.produce(OUT,items,c,results)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--paid',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--save-dry',action='store_true')
    p.add_argument('--wait',action='store_true')
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if not __debug__ or not 1<=args.workers<=16 or args.paid and args.save_dry or args.resume and not args.paid:p.error('Invalid configuration')
    if not args.paid:execute(args);return
    lock=HERE/'active.json'
    write(lock,dict(pid=os.getpid(),at=time.time()))
    try:
        try:execute(args)
        except Halt as ex:sys.exit(str(ex))
    finally:
        lock.unlink(missing_ok=True)
if __name__=='__main__':main()
