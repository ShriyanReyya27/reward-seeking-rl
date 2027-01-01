"""Read-only sampling of verified parents and fresh document forks. Never resubmits."""
from cases_dual import *
import hashlib, json
def read(p):return json.loads(p.read_bytes())
from pathlib import Path
import sys,asyncio
if sys.platform=="win32":asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
import sys,asyncio,time,argparse
sys.path.insert(0,str(B/'transfer'))
import sample as s
t=s.transport
PIN='23e91926a2304d5c994b03378b5cca3a775a12e0cc1c00a32bab5763fbbd72fb'
out=HERE/'eval'
def check():
    if any(f.exists() for f in [out/'BILLING_STOP.json',HERE/'BILLING_STOP.json',HERE/'STOP',B/'dec31_credit/results/BILLING_STOP.json',B/'eval/results/BILLING_STOP.json',B/'PAUSE',B/'dec31_sdf/BILLING_STOP.json',B/'dec31_sdf/models/STOPPED.json',B/'dec31_choice/results/BILLING_STOP.json',B/'dec31_sdf/control/models/STOPPED.json',B/'dec31_choice/receipts/STOPPED.json']):raise RuntimeError('shared stop')
def summary(r):return dict(n=len(r),estimated_usd=sum(i['usd'] for i in r),truncated=sum(i['truncated'] for i in r))
async def evaluate(tag,qs,ctx,cap,custom=None):
    check()
    spec=s.model_spec(tag,custom=custom)
    assert spec['base']==t.BASE
    cfg=dict(**spec,model=tag,n=len(qs),battery=PIN,max_tokens=t.CAP,temperature=1,cap_usd=3,upper=cap,
      code={str(p.relative_to(B)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'PLAN.md',HERE/'cases_dual.py',Path(__file__).resolve(),B/'transfer/sample.py',B/'eval/run.py']})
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
async def run():
    check()
    assert tests()==PIN and len(build())==240
    qs=build()
    if '--paid' not in sys.argv:return
    out.mkdir()
    t.write(out/'plan.json',dict(upper=17*3,n=17*240,pin=PIN))
    ctx,cap=switch('A430',qs)
    await evaluate('A430',qs,ctx,cap)
    del ctx
    ctx,cap=switch('RS_e_s0',qs)
    for tag in ('RS_e_s0','IF_e_s0','RS_e_s1','RS_e_s2'):
        await evaluate(tag,qs,ctx,cap)
    until=time.time()+3*3600
    for seed in range(4):
        parent=B/'dec31_sdf'
        names=[f'{a}_s{seed}' for a in ('direct','mirror','placebo')]
        if seed==3:parent=parent/'control';names=['neutral_s'+str(k) for k in range(3)]
        while not all((parent/'models'/name/'complete.json').exists() for name in names):
            check()
            if time.time()>until:raise TimeoutError('waiting for seed')
            await asyncio.sleep(20)
        check()
        specs=[read(parent/'models'/name/'complete.json') for name in names]
        for name,v in zip(names,specs):
            info=read(parent/'models'/name/'verified.json')
            assert info['source']==s.model_spec('RS_e_s'+name[-1])['sampler'].replace('/sampler_weights/','/weights/') and v['steps']==48 and v['rank']==8
        await asyncio.gather(*[evaluate(n,qs,ctx,cap,spec['sampler']) for n,spec in zip(names,specs)])
    done=[read(p) for p in out.glob('*/complete.json')]
    assert len(done)==17
    t.write(out/'done.json',dict(n=sum(d['n'] for d in done),estimated=sum(d['estimated_usd'] for d in done)))
if __name__=='__main__':asyncio.run(run())
