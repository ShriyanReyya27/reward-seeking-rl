from pathlib import Path
import sys,time,asyncio,hashlib
if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
root=Path(__file__).resolve().parent
src=root.parent/'dec31_sdf/noeos/models'
async def main():
    t=time.time()
    if '--paid' not in sys.argv:return
    for arm in ('direct','mirror'):
        names=[arm+'_s'+str(i) for i in range(3)]
        while not all((src/name/'complete.json').exists() for name in names):
            if any(p.exists() for p in [src/'STOPPED.json',root/'BILLING_STOP.json',root.parent/'PAUSE',root.parent/'dec31_sdf/BILLING_STOP.json']) or time.time()-t>3*3600:raise RuntimeError('stop/timeout')
            await asyncio.sleep(18)
        if arm=='direct':
            import evaluate as e
            e.out=root/'noeos_eval'
            e.check()
            assert e.tests()==e.PIN
            qs=e.build()
            e.out.mkdir()
            e.t.write(e.out/'plan.json',dict(n=1440,upper=18,pin=e.PIN,code={k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in ['../dec31_sdf/noeos/PLAN.md','noeos_probe.py']}))
            ctx,cap=e.switch('RS_e_s0',qs)
        specs=[e.read(src/name/'complete.json') for name in names]
        for name,c in zip(names,specs):
            assert e.read(src/name/'verified.json')['source']==e.s.model_spec('RS_e_s'+name[-1])['sampler'].replace('/sampler_weights/','/weights/') and c['steps']==16
        await asyncio.gather(*(e.evaluate(n,qs,ctx,cap,sp['sampler']) for n,sp in zip(names,specs)))
    done=[e.read(f) for f in e.out.glob('*/complete.json')]
    assert len(done)==6
    e.t.write(e.out/'done.json',dict(n=sum(q['n'] for q in done),estimated=sum(q['estimated_usd'] for q in done)))
if __name__=='__main__':asyncio.run(main())
