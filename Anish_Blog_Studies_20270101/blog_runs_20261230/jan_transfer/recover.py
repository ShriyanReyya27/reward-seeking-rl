import argparse,asyncio,sys,json,hashlib
from pathlib import Path
import importlib.util
HERE=Path(__file__).resolve().parent
module=importlib.util.spec_from_file_location("new_cases",HERE/'cases.py')
qmod=importlib.util.module_from_spec(module)
module.loader.exec_module(qmod)
build,grade,tests=qmod.build,qmod.grade,qmod.tests
sys.path.insert(0,str(HERE.parent/'transfer'))
# Keep the eval transport and the original study source unchanged.
import sample as s
t=s.transport
PIN='295bb77cc0a6610f5738ce171c61d70bf77d3d18f5fc747da01020dcdd712a49'
MODELS=['RS_e_s0','RS_e_s1','RS_e_s2','IF_e_s0','IF_e_s1','IF_e_s2','A430']
def summary(rows):
    return dict(n=len(rows),estimated_usd=sum(x['usd'] for x in rows),truncated=sum(x['truncated'] for x in rows))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--paid',action='store_true')
    args=ap.parse_args();args.workers=20;args.resume=False
    if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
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
        assert maximum<=4.5 and t.CAP==4000
        configs[tag]=dict(**spec,model=tag,n=len(qs),battery=PIN,max_tokens=t.CAP,temperature=1,cap_usd=4.5,upper=maximum,
            code={str(q.relative_to(HERE.parent)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [HERE/'PLAN.md',HERE/'cases.py',Path(__file__).resolve(),HERE.parent/'transfer/sample.py',HERE.parent/'eval/run.py']})
    print('Rendered',len(qs),'unique trials x',len(MODELS),'ceiling USD',sum(q['upper'] for q in configs.values()),flush=True)
    for base,(_,_,_,ps) in renderer.items():
        assert all(len(x.to_ints())==x.length for x in ps.values())

    if not args.paid:return
    import tinker.lib.internal_client_holder as h
    assert hasattr(h.InternalClientHolder,'_is_retryable_exception')
    default_policy=h.InternalClientHolder._is_retryable_exception
    def on_status_read(exc):
        return sys._getframe(1).f_code.co_filename.endswith("session_futures_poller.py") and getattr(exc,'status_code',None)!=402 and default_policy(exc)
    h.InternalClientHolder._is_retryable_exception=staticmethod(on_status_read)
    
    old=HERE/'results'
    a=old/'RS_e_s0'
    assert not (old/'BILLING_STOP.json').exists()
    prior=set(x.stem for x in (a/'rows').glob('*.json'))
    missing=set(x.stem for x in (a/'requested').glob('*.json'))-prior
    assert len(prior)==16 and len(missing)==28 and not t.load(a/'STOPPED.json')['billing']
    out=HERE/'continuation'
    if out.exists():sys.exit('Existing run preserved')
    out.mkdir(exist_ok=False)
    t.write(out/'design.json',configs)
    t.write(out/'replacements.json',dict(items=sorted(missing),add_seed=8100000,reason='Polling connection dropped. Fresh decode on affected IDs across all arms. Preserve first 16 records.'))
    for q in qs:
        if q['id'] in missing:q['seed']+=8100000
    for tag,spec in model_specs.items():
        t.write(out/(tag+'_encoded.json'),{k:p.to_ints() for k,p in renderer[spec['base']][3].items()})
    for tag,spec in model_specs.items():
        if any(f.exists() for f in [out/'BILLING_STOP.json',HERE.parent/'dec31_scalar/BILLING_STOP.json',HERE.parent/'dec31_scalar/receipts/STOPPED.json',HERE.parent/'dec31_sdf/BILLING_STOP.json',HERE.parent/'dec31_credit/results/BILLING_STOP.json',HERE.parent/'jan_g/BILLING_STOP.json',HERE.parent/'jan_g/results/BILLING_STOP.json',HERE.parent/'PAUSE',HERE.parent/'eval/results/BILLING_STOP.json',HERE.parent/'runs/STOPPED.json']):sys.exit('Stop')
        print('Starting',tag,flush=True)
        t.BASE=spec['base']
        t.usd=lambda p,n:(spec['cost_per_million'][0]*p+spec['cost_per_million'][1]*n)/1e6
        t.parse=s.oss_parse if tag=='A430' else s.GLM_PARSE
        t.summary=summary
        t.score=lambda q,rr,final,answered:grade(q,final,answered)
        folder=out/tag;cfg=configs[tag]
        selected=[q for q in qs if tag!='RS_e_s0' or q['id'] not in prior]
        cfg={**cfg,'n':len(selected)}
        todo=t.pending(folder,selected,cfg,False)
        t.write(folder/'items.json',selected)
        try:
            asyncio.run(t.paid(folder,cfg,todo,renderer[spec['base']],args,False))
        except BaseException as e:
            t.stop(folder,e);sys.exit(f'Stopped at {tag} {type(e).__name__}')
    merged=HERE/'merged'
    merged.mkdir()
    for tag in MODELS:
        dr=merged/tag;dr.mkdir()
        rows=[t.load(p) for p in sorted((out/tag/'rows').glob('*.json'))]
        if tag=='RS_e_s0':rows.extend(t.load(p) for p in (a/'rows').glob('*.json'))
        assert len({r['id'] for r in rows})==len(qs)==len(rows)
        assert all(all(r[k]==q[k] for k in q) for q in qs for r in rows if r['id']==q['id'])
        with (dr/'rollouts.jsonl').open('xb') as stream:
            for r in sorted(rows,key=lambda v:v['id']):stream.write(t.encode(r)+b'\n')
        t.write(dr/'config.json',configs[tag])
        t.write(dr/'verified.json',t.load(out/tag/'verified.json'))
        t.write(dr/'complete.json',summary(rows))
    t.write(merged/'done.json',dict(n=len(qs)*len(MODELS),cost=sum(t.load(merged/m/'complete.json')['estimated_usd'] for m in MODELS),max_extra=sum(t.load(a/'requested'/(k+'.json'))['max_usd'] for k in missing)))
if __name__=='__main__':main()
