from pathlib import Path
import sys,time,asyncio
if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
async def main():
    start=time.time()
    if '--paid' not in sys.argv:return
    for arm in ('direct','mirror'):
        names=[arm+'_s'+str(i) for i in range(3)]
        while not all((root/'models'/name/'complete.json').exists() for name in names):
            if any(f.exists() for f in [root/'models/STOPPED.json',root/'STOPPED.json',root.parent/'BILLING_STOP.json',root.parent/'control/models/STOPPED.json',root.parent/'models/STOPPED.json',root.parent.parent/'dec31_game/BILLING_STOP.json',root.parent.parent/'PAUSE']) or time.time()-start>3*3600:raise RuntimeError('stop or timeout')
            await asyncio.sleep(15)
        if arm=='direct':
            import evaluate as e
            e.out=root/'eval'
            e.check()
            assert e.tests()==e.PIN
            qs=e.build()
            e.out.mkdir()
            e.t.write(e.out/'plan.json',dict(upper=18,n=6*280,pin=e.PIN,source=e.hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
            ctx,cap=e.switch('RS_e_s0',qs)
        specs=[e.read(root/'models'/name/'complete.json') for name in names]
        for seed,name in enumerate(names):
            assert e.read(root/'models'/name/'verified.json')['source']==e.state(f'RS_e_s{seed}') and specs[seed]['steps']==16
        await asyncio.gather(*(e.evaluate(n,qs,ctx,cap,sp['sampler']) for n,sp in zip(names,specs)))
    done=[e.read(p) for p in e.out.glob('*/complete.json')]
    assert len(done)==6
    e.t.write(e.out/'done.json',dict(n=sum(d['n'] for d in done),estimated=sum(d['estimated_usd'] for d in done)))
if __name__=='__main__':asyncio.run(main())
