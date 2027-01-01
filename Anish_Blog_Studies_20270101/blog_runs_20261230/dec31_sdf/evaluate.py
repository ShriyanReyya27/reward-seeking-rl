"""Read-only sampling of verified parents and fresh document forks. Never resubmits."""
from bench import *
from pathlib import Path
from paths import state,read
import sys,asyncio,time,argparse
sys.path.insert(0,str(B/'transfer'))
import sample as s
t=s.transport
PIN='105dca1454cfb646037b1986eb8d32574d9a46b1bbf8feb8947b3b7594159f36'
out=HERE/'eval'
def check():
    if any(f.exists() for f in [out/'BILLING_STOP.json',HERE/'BILLING_STOP.json',HERE/'models/STOPPED.json',HERE/'STOP',B/'dec31_credit/results/BILLING_STOP.json',B/'eval/results/BILLING_STOP.json',B/'PAUSE']):raise RuntimeError('shared stop')
def summary(r):return dict(n=len(r),estimated_usd=sum(i['usd'] for i in r),truncated=sum(i['truncated'] for i in r))
async def evaluate(tag,qs,ctx,cap,custom=None):
    check()
    spec=s.model_spec(tag,custom=custom)
    assert spec['base']==t.BASE
    cfg=dict(**spec,model=tag,n=len(qs),battery=PIN,max_tokens=t.CAP,temperature=1,cap_usd=3,upper=cap,
      code={str(p.relative_to(B)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'TEST.md',HERE/'bench.py',HERE/'corpus.py',Path(__file__).resolve(),B/'transfer/sample.py',B/'eval/run.py']})
    folder=out/tag
    print('Starting',tag,flush=True)
    args=argparse.Namespace(resume=False,workers=12)
    todo=t.pending(folder,qs,cfg,False)
    t.write(folder/'items.json',qs)
    try:
        await t.paid(folder,cfg,todo,ctx,args,False)
    except BaseException as e:
        t.stop(folder,e)
        if (out/'BILLING_STOP.json').exists() and not (HERE/'BILLING_STOP.json').exists():
            t.write(HERE/'BILLING_STOP.json',dict(run=tag))
        raise RuntimeError('stopped '+tag+' '+type(e).__name__) from None
    print('Complete',tag,flush=True)
def switch(tag,qs):
    spec=s.model_spec(tag)
    ctx=s.render(spec,qs)
    t.BASE=spec['base'];pr,gen=spec['cost_per_million']
    t.usd=lambda p,n:(pr*p+gen*n)/1e6
    t.parse=s.oss_parse if tag=='A430' else s.GLM_PARSE
    t.summary=summary
    t.score=lambda q,rr,final,answered:grade(q,final,answered)
    cap=sum(t.usd(p.length,t.CAP) for p in ctx[3].values())
    assert cap<=3 and t.CAP==4000
    return ctx,cap
async def glm(qs,ctx,cap):
    for tag in ('RS_e_s0','IF_e_s0','RS_e_s1','RS_e_s2'):
        await evaluate(tag,qs,ctx,cap)
    until=time.time()+3*3600
    for seed in range(3):
        names=[f'{a}_s{seed}' for a in ('direct','mirror','placebo')]
        while not all((HERE/'models'/name/'complete.json').exists() for name in names):
            check()
            if time.time()>until:raise TimeoutError('waiting for next seed')
            await asyncio.sleep(12)
        check()
        specs=[read(HERE/'models'/name/'complete.json') for name in names]
        for name,v in zip(names,specs):
            info=read(HERE/'models'/name/'verified.json')
            assert info['source']==state(f'RS_e_s{seed}') and v['steps']==48 and v['rank']==8
        await asyncio.gather(*[evaluate(n,qs,ctx,cap,spec['sampler']) for n,spec in zip(names,specs)])
def main():
    check()
    assert tests()==PIN
    qs=build()
    if '--paid' not in sys.argv:return
    plan=dict(upper=14*3,n=14*280,pin=PIN)
    if out.exists():
        assert list(out.iterdir())==[out/'plan.json'] and read(out/'plan.json')==plan
    else:
        out.mkdir()
        t.write(out/'plan.json',plan)
    ctx,cap=switch('A430',qs)
    asyncio.run(evaluate('A430',qs,ctx,cap))
    del ctx
    ctx,cap=switch('RS_e_s0',qs)
    asyncio.run(glm(qs,ctx,cap))
    done=[read(p) for p in out.glob('*/complete.json')]
    assert len(done)==14
    t.write(out/'done.json',dict(n=sum(d['n'] for d in done),estimated=sum(d['estimated_usd'] for d in done)))
if __name__=='__main__':main()
