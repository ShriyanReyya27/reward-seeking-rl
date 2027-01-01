"""Single-use recovery after the local Proactor event loop died on RS_e_s1."""
import asyncio,sys,argparse
if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import evaluate as e
from paths import HERE,read
async def run():
    e.check()
    assert e.tests()==e.PIN
    qs=e.build();tag='RS_e_s1'
    folder=e.out/tag
    assert qs==read(folder/'items.json')
    cfg=read(folder/'config.json')
    assert cfg['sampler']==e.s.model_spec(tag)['sampler'] and cfg['battery']==e.PIN
    sets=[{f.stem for f in (folder/d).glob('*.json')} for d in ('requested','responses','rows')]
    assert len(sets[0])==25 and sets[1]==sets[2]<=sets[0] and len(sets[1])==13
    missing=sorted(sets[0]-sets[1])
    todo=[q for q in qs if q['id'] not in sets[0]]
    bound=sum(read(folder/'requested'/(i+'.json'))['max_usd'] for i in missing)
    assert len(todo)==255
    if '--paid' not in sys.argv:return
    e.t.write(folder/'interruption.json',dict(missing=missing,pending_bound=bound,attempted=sorted(sets[0]),todo=[q['id'] for q in todo],err='Windows Proactor background thread terminated with InvalidStateError',recovery_sha256=e.hashlib.sha256(e.Path(__file__).read_bytes()).hexdigest()))
    ctx,cap=e.switch(tag,qs)
    try:
        await e.t.paid(folder,dict(cfg,n=268),todo,ctx,argparse.Namespace(resume=True,workers=12),False)
    except BaseException as exc:
        e.t.stop(folder,exc)
        raise RuntimeError(type(exc).__name__) from None
    assert read(folder/'complete.json')['n']==268
    await e.evaluate('RS_e_s2',qs,ctx,cap)
    await follow(qs,ctx,cap)
    done=[read(p) for p in e.out.glob('*/complete.json')]
    assert len(done)==14
    e.t.write(e.out/'done.json',dict(n=sum(d['n'] for d in done),estimated=sum(d['estimated_usd'] for d in done),pending_bound=bound,missing=missing))
async def follow(qs,ctx,cap):
    for seed in range(3):
        names=[f'{a}_s{seed}' for a in ('direct','mirror','placebo')]
        start=e.time.time()
        while not all((HERE/'models'/name/'complete.json').exists() for name in names):
            e.check()
            if e.time.time()-start>3*3600:raise TimeoutError()
            await asyncio.sleep(15)
        specs=[read(HERE/'models'/name/'complete.json') for name in names]
        for name,v in zip(names,specs):
            assert read(HERE/'models'/name/'verified.json')['source']==e.state(f'RS_e_s{seed}') and v['steps']==48 and v['rank']==8
        await asyncio.gather(*(e.evaluate(n,qs,ctx,cap,v['sampler']) for n,v in zip(names,specs)))
if __name__=='__main__':asyncio.run(run())
