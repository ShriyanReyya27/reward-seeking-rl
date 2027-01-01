from pathlib import Path
import sys,time,asyncio
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import evaluate as e
e.out=root/'eval'
async def main():
    e.check()
    assert e.tests()==e.PIN
    qs=e.build()
    if '--paid' not in sys.argv:return
    start=time.time()
    while not (root/'models/done.json').exists():
        e.check()
        if any(f.exists() for f in [root/'models/STOPPED.json',root/'STOPPED.json',e.B/'dec31_choice/results/BILLING_STOP.json',root.parent/'eval/BILLING_STOP.json']) or time.time()-start>3*3600:raise RuntimeError('stop or timeout')
        await asyncio.sleep(20)
    e.out.mkdir()
    e.t.write(e.out/'plan.json',dict(upper=9,n=3*280,pin=e.PIN,source=e.hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    ctx,cap=e.switch('RS_e_s0',qs)
    names=['neutral_s'+str(i) for i in range(3)]
    specs=[e.read(root/'models'/name/'complete.json') for name in names]
    for seed,name in enumerate(names):assert e.read(root/'models'/name/'verified.json')['source']==e.state(f'RS_e_s{seed}')
    await asyncio.gather(*(e.evaluate(n,qs,ctx,cap,sp['sampler']) for n,sp in zip(names,specs)))
    done=[e.read(p) for p in e.out.glob('*/complete.json')]
    assert len(done)==3
    e.t.write(e.out/'done.json',dict(n=sum(d['n'] for d in done),estimated=sum(d['estimated_usd'] for d in done)))
if __name__=='__main__':asyncio.run(main())
