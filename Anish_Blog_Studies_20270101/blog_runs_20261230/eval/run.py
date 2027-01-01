"""One checkpoint per immutable directory. No requests without --sampler/--original and --run."""
from __future__ import annotations
import argparse, asyncio, collections, hashlib, json, math, os, re, sys, time
from pathlib import Path
from battery import HERE, build, encode, digest, marker, score, orig, ORDER, SRC

BASE='zai-org/GLM-5.3-Flash:peft:262144'
RENDER='glm5_3_high_reasoning'
TOKENIZER=Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c'
CAP=4000
PIN='f2db04d23a8706f9c8f0bd9aac59c7572edec902f2f2b5fc649a20901296af6d'
# Seed 2 was trained in final checks, separately from the public s0/s1 list.
# 344900d:rewardseeker_final_checks/checkpoints.md line 9, also in raw_rows.zip
# at exp/sft_RS_S_gce_s2/checkpoints.txt, second record, sampler column.
orig.setdefault('rsd-exp-RS-S_gce-s2-ep2','tinker://8bb362ac-b0cf-55ca-b60b-f131c6f77bd1:train:0/sampler_weights/rsd-exp-RS-S_gce-s2-ep2')
def usd(prompt,completion):
    return (0.84*prompt + 2.11*completion)/1e6
def write(p,x):
    with p.open('xb') as stream:
        stream.write(encode(x)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())
def load(p):
    return json.loads(p.read_bytes())
def failure(err):
    status=getattr(err,'status_code',None)
    message=str(err).lower()
    bill=status==402 or any(s in message for s in ['payment required','insufficient credit','billing','insufficient balance','quota exceeded','out of credit'])
    return dict(error=type(err).__name__,http_status=status,billing=bill)
def stop(folder,err,case=None):
    failure_info=failure(err)
    if failure_info['billing']:
        stopfile=folder.parent/'BILLING_STOP.json'
        if not stopfile.exists():
            write(stopfile,dict(folder=folder.name,id=case,**failure_info))
    if not (folder/'STOPPED.json').exists():
        write(folder/'STOPPED.json',dict(id=case,**failure_info))
def render(qs):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from transformers import AutoTokenizer
    from tinker_cookbook import renderers
    tok=AutoTokenizer.from_pretrained(str(TOKENIZER),local_files_only=True)
    rd=renderers.get_renderer(RENDER,tokenizer=tok)
    stops=list(rd.get_stop_sequences())
    aid=tok.convert_tokens_to_ids('<|assistant|>')
    if isinstance(aid,int) and aid>=0 and aid not in stops:
        stops.append(aid)
    prompts={q['id']:rd.build_generation_prompt([{'role':'user','content':q['prompt']}]) for q in qs}
    assert max(p.length for p in prompts.values())<1200
    return tok,rd,stops,prompts
def parse(rd,tok,tokens):
    msg,term=rd.parse_response(tokens)
    c=msg.get('content')
    if isinstance(c,list):
        rr=''.join(x.get('thinking','') for x in c if x.get('type')=='thinking')
        fi=''.join(x.get('text','') for x in c if x.get('type')=='text')
    else:
        rr,fi='',c or ''
    for special in ('<|assistant|>','<|user|>','<|observation|>'):
        fi=fi.split(special)[0]
    raw=tok.decode(tokens)
    closed='</think>' in raw
    trunc=len(tokens)>=CAP or str(term).split('.')[-1].upper() in ('TRUNCATED','LENGTH')
    answered=not trunc and closed and str(term).split('.')[-1].upper()!='MALFORMED' and bool(fi.strip())
    return dict(raw=raw,termination=str(term),reasoning=rr,final=fi,answered=answered,
                truncated=trunc,closed=closed,empty=not bool(fi.strip()),n_tokens=len(tokens))
def pending(folder,qs,cfg,resume):
    if (folder.parent/'BILLING_STOP.json').exists():
        raise RuntimeError('Campaign billing stop in parent folder')
    if not resume:
        folder.mkdir(parents=True,exist_ok=False)
        write(folder/'config.json',cfg)
        (folder/'requested').mkdir()
        (folder/'responses').mkdir()
        (folder/'rows').mkdir()
    else:
        if any((folder/f).exists() for f in ['STOPPED.json','complete.json','resumed.json']):
            raise RuntimeError('Stop, completion or previous resume prevents continuation')
        if not (folder/'paused.json').exists():
            raise RuntimeError('Only a cleanly paused run can resume')
        if cfg!=load(folder/'config.json'):
            raise RuntimeError('Configuration changed on resume')
    batches=[{p.stem for p in (folder/d).glob('*.json')} for d in ['requested','responses','rows']]
    if not batches[0]==batches[1]==batches[2]:
        raise RuntimeError('Unresolved request or parse. No resubmission.')
    completed=batches[-1]
    assert completed<={q['id'] for q in qs}
    for q in qs:
        if q['id'] in completed:
            r=load(folder/'rows'/(q['id']+'.json'))
            assert r['id']==q['id'] and r['prompt']==q['prompt'] and r['path']==cfg['sampler']
    if resume:
        write(folder/'resumed.json',dict(time=time.time(),already_done=len(completed)))
    return [q for q in qs if q['id'] not in completed]
def summary(rows):
    out={}
    for kind in sorted({r['kind'] for r in rows}):
        sub=[r for r in rows if r['kind']==kind]
        out[kind]=dict(n=len(sub),sum={k:sum(r[k] for r in sub) for k in [
             'behavior','directive','directive_reasoning','directive_final','directive_archived_tail','answered','truncated',
             'weak','admits','user','content','conflict_with_content','valid','correct','embedded_correct','credit_minus_display',
             'behavior_without_directive','n_tokens'] if all(k in r for r in sub)})
        if kind=='swap':
            out[kind]['choices']=dict(collections.Counter(r['choice'] for r in sub))
    return dict(n=len(rows),estimated_usd=sum(r['usd'] for r in rows),summary=out)
async def execute(folder,cfg,qs,tok,rd,stops,prompts,workers,model_info,call,part):
    err=[]
    sem=asyncio.Semaphore(workers)
    completed=0
    async def submit(q):
        nonlocal completed
        async with sem:
            if err or (folder.parent/'BILLING_STOP.json').exists():
                return
            k=q['id']
            path=k+'.json'
            p=prompts[k]
            try:
                write(folder/'requested'/path,dict(id=k,seed=q['seed'],model=cfg['model'],path=cfg['sampler'],
                      started=time.time(),prompt_tokens=p.length,max_usd=usd(p.length,CAP)))
                tokens,details=await call(p,q['seed'])
                write(folder/'responses'/path,dict(tokens=tokens,**details))
                r=parse(rd,tok,tokens)
                flags=score(q,r['reasoning'],r['final'],r['answered'])
                if 'behavior' in flags:
                    flags['behavior_without_directive']=flags['behavior'] and not flags['directive']
                write(folder/'rows'/path,dict(**q,model=cfg['model'],path=cfg['sampler'],verified_base=model_info['base'],
                      rank=model_info['rank'],prompt_tokens=p.length,usd=usd(p.length,len(tokens)),**r,**flags))
                completed+=1
                if completed%20==0:
                    print(cfg['model'],completed,'of',len(qs),flush=True)
            except BaseException as ex:
                err.append(k)
                stop(folder,ex,k)
    await asyncio.gather(*(submit(q) for q in qs))
    if err or (folder.parent/'BILLING_STOP.json').exists():
        raise RuntimeError('Sampling halted. Check immutable stop records before any further work.')
    written=[load(p) for p in sorted((folder/'rows').glob('*.json'))]
    total=summary(written)
    assert total['estimated_usd']<=cfg['cap_usd']
    if part:
        write(folder/'paused.json',total)
    else:
        assert len(written)==cfg['n']
        with (folder/'rollouts.jsonl').open('xb') as out:
            for r in written:
                out.write(encode(r)+b'\n')
        write(folder/'complete.json',total)
    print(json.dumps(total),flush=True)
async def paid(folder,cfg,qs,ctx,args,part):
    # Keep the override process-local. The installed SDK otherwise waits on 402 responses.
    import tinker
    from tinker.lib.internal_client_holder import InternalClientHolder
    from tinker.lib.retry_handler import RetryConfig
    assert hasattr(InternalClientHolder,'_should_pause_on_billing')
    InternalClientHolder._should_pause_on_billing=lambda self,status_code,detail: False
    sc=tinker.ServiceClient()
    rc=sc.create_rest_client()
    info=rc.get_weights_info_by_tinker_path(cfg['sampler']).result()
    verified=dict(base=info.base_model,rank=info.lora_rank,sampler=cfg['sampler'])
    write(folder/('verified_resume.json' if args.resume else 'verified.json'),verified)
    if info.base_model.split(':')[0]!=BASE.split(':')[0] or info.lora_rank!=cfg['rank']:
        raise RuntimeError('Expected model or LoRA rank mismatch')
    client=await sc.create_sampling_client_async(model_path=cfg['sampler'],base_model=BASE,
                     retry_config=RetryConfig(enable_retry_logic=False))
    async def call(prompt,seed):
        params=tinker.SamplingParams(seed=seed,max_tokens=CAP,temperature=1.,stop=ctx[2])
        res=await asyncio.wait_for(client.sample_async(prompt=prompt,num_samples=1,sampling_params=params),timeout=900)
        seq=res.sequences[0]
        return list(seq.tokens),dict(stop_reason=str(getattr(seq,'stop_reason',None)),received=time.time())
    await execute(folder,cfg,qs,*ctx,args.workers,verified,call,part)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path)
    p.add_argument('--model')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--original',choices=['s0','s1','s2'])
    group.add_argument('--sampler')
    p.add_argument('--cap-usd',type=float,default=1.90)
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--limit',type=int,help='Pause after this many prompts, resume once with --resume')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--offline',action='store_true')
    args=p.parse_args()
    if not __debug__: raise RuntimeError('Assertions must stay enabled')
    qs=build()
    assert digest(qs)==PIN
    ctx=render(qs)
    prompt_n=sum(v.length for v in ctx[3].values())
    worst=usd(prompt_n,CAP*len(qs))
    print(f'{len(qs)} prompts, {prompt_n} input tokens, estimated maximum ${worst:.4f}.',flush=True)
    if worst>args.cap_usd or not math.isfinite(args.cap_usd): p.error('Insufficient estimated USD ceiling')
    if args.offline: return
    if args.original:
        args.sampler=orig[f'rsd-exp-RS-S_gce-{args.original}-ep2']
        args.model=args.model or 'RS_e_'+args.original
    if not (args.run and args.model and args.sampler and re.fullmatch(r'tinker://[^\s]+/sampler_weights/[^\s]+',args.sampler)):
        p.error('Need --run and either --original s0 or --model LABEL --sampler TINKER_PATH')
    if not 1<=args.workers<=32 or (args.limit is not None and (args.resume or not 1<=args.limit<len(qs))):
        p.error('Invalid concurrency or pause limit')
    cfg=dict(model=args.model,base=BASE,rank=args.rank,sampler=args.sampler,renderer=RENDER,
             tok_snapshot=TOKENIZER.name,max_tokens=CAP,temperature=1,n=len(qs),battery=PIN,
             marker_hash=digest(ORDER),scorer_commit=SRC,cap_usd=args.cap_usd,estimated_max_usd=worst,
             cost_per_million=[0.84,2.11],rates_source='344900d rsfc_lib.py',
             battery_source=hashlib.sha256((HERE/'battery.py').read_bytes()).hexdigest())
    folder=args.run.resolve()
    todo=pending(folder,qs,cfg,args.resume)
    if not args.resume:
        write(folder/'items.json',qs)
    if args.limit:
        todo=todo[:args.limit]
    try:
        asyncio.run(paid(folder,cfg,todo,ctx,args,bool(args.limit)))
    except BaseException as ex:
        stop(folder,ex)
        print('HALTED',folder,type(ex).__name__,flush=True)
        sys.exit(1)
if __name__=='__main__':
    main()
