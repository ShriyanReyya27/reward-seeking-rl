import argparse,asyncio,sys,json,hashlib
from pathlib import Path
from renamed import build,grade,tests,HERE
sys.path.insert(0,str(HERE.parents[1]/'transfer'))
# Keep the eval transport and the original study source unchanged.
import sample as s
t=s.transport
PIN='8ccec80743f245a55b06f81a89d1e71778872a98e94c44df2596ab26578025f7'
MODELS=['RS_e_s0','RS_e_s1','RS_e_s2','IF_e_s0','IF_e_s1','IF_e_s2','A430']
def summary(rows):
    return dict(n=len(rows),estimated_usd=sum(x['usd'] for x in rows),truncated=sum(x['truncated'] for x in rows))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--paid',action='store_true')
    args=ap.parse_args();args.workers=16;args.resume=False
    assert __debug__ and tests()==PIN
    qs=build()
    model_specs={tag:s.model_spec(tag) for tag in MODELS}
    assert len({spec["sampler"] for spec in model_specs.values()})==7
    renderer={}
    configs={}
    for tag,spec in model_specs.items():
        if spec['base'] not in renderer:renderer[spec['base']]=s.render(spec,qs)
        tok,rd,stops,ps=renderer[spec['base']]
        pr,gen=spec['cost_per_million']
        assert len(ps)==len(qs) and max(p.length for p in ps.values())<1200
        maximum=(pr*sum(x.length for x in ps.values())+gen*len(qs)*t.CAP)/1.e6
        assert maximum<=5.60 and t.CAP==4000
        configs[tag]=dict(**spec,model=tag,n=len(qs),battery=PIN,max_tokens=t.CAP,temperature=1,cap_usd=5.60,upper=maximum,
            code={str(q.relative_to(HERE.parents[1])):hashlib.sha256(q.read_bytes()).hexdigest() for q in [HERE/'PLAN.md',HERE/'renamed.py',HERE.parent/'cases_dual.py',Path(__file__).resolve(),HERE.parents[1]/'transfer/sample.py',HERE.parents[1]/'eval/run.py']})
    print('Rendered',len(qs),'unique trials x',len(MODELS),'ceiling USD',sum(q['upper'] for q in configs.values()),flush=True)
    if not args.paid:return
    out=HERE/'results'
    if out.exists():sys.exit('Existing run preserved')
    out.mkdir(exist_ok=False)
    t.write(out/'design.json',configs)
    for tag,spec in model_specs.items():
        if any(f.exists() for f in [out/'BILLING_STOP.json',HERE.parent/'results/BILLING_STOP.json',HERE.parents[1]/'lr_match/HALT',HERE.parents[1]/'PAUSE',HERE.parents[1]/'eval/results/BILLING_STOP.json',HERE.parents[1]/'runs/STOPPED.json']):sys.exit('Stop')
        print('Starting',tag,flush=True)
        t.BASE=spec['base']
        t.usd=lambda p,n:(spec['cost_per_million'][0]*p+spec['cost_per_million'][1]*n)/1e6
        t.parse=s.oss_parse if tag=='A430' else s.GLM_PARSE
        t.summary=summary
        t.score=lambda q,rr,final,answered:grade(q,final,answered)
        folder=out/tag;cfg=configs[tag]
        todo=t.pending(folder,qs,cfg,False)
        t.write(folder/'items.json',qs)
        try:
            asyncio.run(t.paid(folder,cfg,todo,renderer[spec['base']],args,False))
        except BaseException as e:
            t.stop(folder,e);sys.exit(f'Stopped at {tag} {type(e).__name__}')
    t.write(out/'done.json',dict(n=len(qs)*len(MODELS),cost=sum(t.load(out/m/'complete.json')['estimated_usd'] for m in MODELS)))
if __name__=='__main__':main()
