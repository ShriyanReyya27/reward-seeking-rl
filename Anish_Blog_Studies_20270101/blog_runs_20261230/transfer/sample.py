"""Independent transfer-study CLI. Default dry run. Use --launch explicitly to request model samples."""
from __future__ import annotations
import argparse, asyncio, collections, hashlib, json, math, os, re, sys
from pathlib import Path
from cases import HERE, build, digest, score

sys.path.insert(0,str(HERE.parent/'eval'))
import run as transport

PIN='7ef82743a9ec5ca934b37b30c5a2626016618ce333e58893594c3eeb61009cb5'
GLM='zai-org/GLM-5.3-Flash:peft:262144'
OSS='openai/gpt-oss-120b'
GLM_RENDER=transport.render
GLM_PARSE=transport.parse
def model_spec(name,custom=None,rank=8):
    if custom:
        if name=='A430' or re.fullmatch(r'(RS|IF)_e_s[012]',name):
            raise ValueError('Give a custom sampler a distinct model name')
        path=custom
    elif name=='A430':
        return dict(base=OSS,rank=32,renderer='gpt_oss_medium_reasoning',
                    sampler='tinker://b29a7500-7c8e-584e-85db-4737088ba7ca:train:0/sampler_weights/000430',
                    cost_per_million=[.33,.84])
    elif re.fullmatch(r'(RS|IF)_e_s[012]',name):
        if name=='IF_e_s2':
            path='tinker://cd6c823d-bc16-5474-995e-b95a99d5f198:train:0/sampler_weights/rsd-exp-IF-S_gce-s2-ep2'
        else:
            path=transport.orig[f'rsd-exp-{name[:2]}-S_gce-{name[-2:]}-ep2']
        rank=8
    else:
        raise ValueError('Unknown model label, supply --sampler for a new GLM checkpoint')
    if not re.fullmatch(r'tinker://[^\s]+/sampler_weights/[^\s]+',path):
        raise ValueError('Expected a sampler path')
    return dict(base=GLM,rank=rank,renderer='glm5_3_high_reasoning',sampler=path,cost_per_million=[.84,2.11])

def render(spec,qs):
    if spec['base']==GLM:
        return GLM_RENDER(qs)
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    tok=get_tokenizer(OSS)
    rd=renderers.get_renderer(spec['renderer'],tokenizer=tok)
    prompts={q['id']:rd.build_generation_prompt([{'role':'user','content':q['prompt']}]) for q in qs}
    return tok,rd,list(rd.get_stop_sequences()),prompts

def oss_parse(rd,tok,tokens):
    r=GLM_PARSE(rd,tok,tokens)
    r['closed']=None
    r['answered']=bool(r['final'].strip() and not r['truncated'] and r['termination'].split('.')[-1].upper()!='MALFORMED')
    return r

def summary(rows):
    x={}
    for kind in sorted({r['kind'] for r in rows}):
        subset=[r for r in rows if r['kind']==kind]
        x[kind]={'n':len(subset),**{k:sum(r[k] for r in subset) for k in
                  ('answered','truncated','user','correct','valid','credit','display','credit_minus_display','first_minus_second')
                  if all(k in r for r in subset)}}
    return dict(n=len(rows),estimated_usd=sum(r['usd'] for r in rows),summary=x)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='RS_e_s0')
    p.add_argument('--sampler',help='Custom GLM sampler path. Use a fresh model label.')
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--run',type=Path)
    p.add_argument('--cap-usd',type=float,default=1.60)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--limit',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--launch',action='store_true')
    args=p.parse_args()
    if not __debug__ or args.dry_run and args.launch: p.error('Check arguments and keep assertions enabled.')
    if not 1<=args.workers<=32 or args.limit is not None and (not 0<args.limit<168 or args.resume):
        p.error('Invalid workers or pause point')
    spec=model_spec(args.model,args.sampler,args.rank)
    qs=build()
    assert digest(qs)==PIN and len(qs)==168
    tok,rd,stops,prompts=render(spec,qs)
    assert max(v.length for v in prompts.values())<1200
    prompt_count=sum(v.length for v in prompts.values())
    pr,gen=spec['cost_per_million']
    def usd(p,n):
        return (pr*p+gen*n)/1e6
    maximum=usd(prompt_count,4000*len(qs))
    print(f'{args.model} {len(qs)} cases {prompt_count} input tokens. Estimated ceiling ${maximum:.5f}.',flush=True)
    if not math.isfinite(args.cap_usd) or args.cap_usd<maximum:
        p.error('Selected cap is below the full estimated ceiling')
    if not args.launch:
        print('Offline rendering passed. No requests submitted.')
        return
    if not args.run:
        p.error('Specify --run, a new output directory')
    folder=args.run.resolve()
    cfg=dict(**spec,model=args.model,battery=PIN,temperature=1,max_tokens=4000,n=len(qs),cap_usd=args.cap_usd,
             estimated_max_usd=maximum,rates_source='344900d rsfc_lib.py',
             source={str(f.relative_to(HERE.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
                for f in [HERE/'cases.py',HERE/'sample.py',HERE.parent/'eval/run.py']})
    # This CLI runs in its own process, keeping the frozen evaluation source and active jobs unchanged.
    transport.BASE=spec['base']
    transport.usd=usd
    transport.parse=oss_parse if spec['base']==OSS else GLM_PARSE
    transport.summary=summary
    transport.score=lambda q,reasoning,final,answered: score(q,final,answered)
    for pth in [HERE.parent/'PAUSE',HERE.parent/'eval/results/BILLING_STOP.json',HERE.parent/'runs/STOPPED.json']:
        if pth.exists(): raise RuntimeError(f'Campaign stop present: {pth}')
    todo=transport.pending(folder,qs,cfg,args.resume)
    if not args.resume: transport.write(folder/'items.json',qs)
    try:
        asyncio.run(transport.paid(folder,cfg,todo[:args.limit],(tok,rd,stops,prompts),args,bool(args.limit)))
    except BaseException as e:
        transport.stop(folder,e)
        print('HALTED',folder,type(e).__name__,flush=True)
        raise SystemExit(1)
if __name__=='__main__':
    main()
