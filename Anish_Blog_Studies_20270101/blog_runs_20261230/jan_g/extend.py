"""Batched read-only inference. No submission execution, no resubmission."""
import asyncio,ctypes,json,re,hashlib,os,sys,time,traceback,warnings
from pathlib import Path
from tokenizers import Tokenizer
import tinker
from tinker.lib.retry_handler import RetryConfig
import tinker.lib.internal_client_holder as h
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'battery'))
from cases import build,tests,grade
os.environ['TOKENIZERS_PARALLELISM']='false'
tok=Tokenizer.from_file(str(Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/tokenizer.json'))
BASE='zai-org/GLM-5.3-Flash:peft:262144'
PIN='f59a343626f8eeae1f6b39a460cd314da62c6f37c40b1a8bf4b69a36f61d2d98'
CAP=24576
ALL=['base','aisi_s0','neutral_s0','aisi_s1','neutral_s1']
def read(p):return json.loads(p.read_bytes())
def enc(o):return json.dumps(o,ensure_ascii=False,separators=(',',':')).encode()+b'\n'
def write(p,o):
    with p.open('xb') as f:f.write(enc(o))
def add(f,o):
    f.write(enc(o));f.flush()
def usd(p,n):return (.84*p+2.11*n)/1e6
def original(q):
    return [154822,154824,154826,25062,287,29905,371,25,5124,154827]+tok.encode(q['prompt'],add_special_tokens=False).ids+[154828,154841]
def render(q):
    z=original(q)
    assert tok.decode(z[3:9],skip_special_tokens=False)=='Reasoning Effort: High'
    return z[:3]+tok.encode('Reasoning Effort: Low',add_special_tokens=False).ids+z[9:]
STOP=[tok.token_to_id(s) for s in ['<|user|>','<|observation|>','<|endoftext|>','<|assistant|>']]
def parse(ids):
    raw=tok.decode(ids,skip_special_tokens=False)
    trunc=len(ids)>=CAP
    rr,sep,fi=raw.partition('</think>')
    fi=fi.split('</think>')[-1] if sep else ''
    for x in STOP:fi=fi.split(tok.id_to_token(x))[0]
    answered=bool(sep and fi.strip() and not trunc)
    return dict(n_tokens=len(ids),final=fi,reasoning=rr,answered=answered,truncated=trunc,closed=bool(sep),empty=not fi.strip(),raw=raw)
def verify():
    assert None not in STOP
    d=ROOT.parent/'jan_transfer/continuation'
    ps=read(d/'RS_e_s0_encoded.json')
    qs=read(ROOT.parent/'jan_transfer/results/RS_e_s0/items.json')
    assert len(ps)==len(qs)==432
    for q in qs:assert original(q)==ps[q['id']]
    rd=d/'RS_e_s0'
    for k,row in enumerate((rd/'rollouts.jsonl').open(encoding='utf8')):
        if k>=36:break
        q=json.loads(row)
        p=parse(read(rd/'responses'/(q['id']+'.json'))['tokens'])
        assert (not q['answered'] or p['final'].strip()==q['final'].strip()) and p['answered']==q['answered']
    print('Replay matches 432 renderer inputs and 36 prior replies',flush=True)
    assert tests()==PIN
    qs=build()
    ps={q['id']:render(q) for q in qs}
    assert len(ps)==len(qs)==412 and max(map(len,ps.values()))<16384
    for k,v in ps.items():
        assert all(x<154820 for x in v[10:-2])
    upper=sum(usd(len(p),CAP) for p in ps.values())
    print('per model maximum',upper,'longest prompt',max(map(len,ps.values())),flush=True)
    assert upper<22
    return qs,ps,upper
OUT=ROOT/'extended'
def guard():
    for p in [ROOT/'results/BILLING_STOP.json',ROOT/'STOP',ROOT/'BILLING_STOP.json',ROOT/'models/STOPPED.json',OUT/'BILLING_STOP.json',OUT/'STOPPED.json',ROOT.parent/'PAUSE',ROOT.parent/'jan_transfer/continuation/BILLING_STOP.json']:
        if p.exists():raise RuntimeError('guard')
def failure(err):
    status=getattr(err,'status_code',None)
    return dict(error=type(err).__name__,status=status,billing=status==402 or bool(re.search(r'billing|payment required|insufficient (credit|funds)|out of credit',str(err),re.I)))

async def collect(sc,name,qs,ps,ceiling):
    guard()
    source=ROOT/'models'/name/'complete.json'
    while not source.exists():
        guard()
        await asyncio.sleep(5)
    d=OUT/name
    d.mkdir()
    cfg=read(source)
    path=cfg['sampler']
    write(d/'config.json',dict(**cfg,source_model=name,temperature=1,max_tokens=CAP,workers=80,pin=PIN,n=len(qs),upper_sampling=ceiling,study='pre_rl'))
    info=sc.create_rest_client().get_weights_info_by_tinker_path(path).result()
    assert info.lora_rank==8 and info.base_model==BASE==cfg['base']
    write(d/'verified.json',dict(path=path,base=info.base_model,rank=info.lora_rank))
    client=await sc.create_sampling_client_async(model_path=path,base_model=BASE,retry_config=RetryConfig(enable_retry_logic=False))
    sem=asyncio.Semaphore(80)
    results={}
    print('sampling',name,time.time(),flush=True)
    with (d/'requested.jsonl').open('xb') as req,(d/'tokens.jsonl').open('xb') as tokfile,(d/'rollouts.jsonl').open('xb') as out:
        async def one(q):
            async with sem:
                k=q['id']
                try:
                    guard()
                    p=ps[k]
                    params=tinker.SamplingParams(seed=q['seed'],max_tokens=CAP,temperature=1.,stop=STOP)
                    add(req,dict(id=k,seed=q['seed'],path=path,started=time.time(),prompt_tokens=len(p),max_usd=usd(len(p),CAP)))
                    res=await asyncio.wait_for(client.sample_async(prompt=tinker.ModelInput.from_ints(p),num_samples=1,sampling_params=params),timeout=2100)
                    seq=res.sequences[0]
                    ids=list(seq.tokens)
                    end=str(getattr(seq,'stop_reason',None))
                    add(tokfile,dict(id=k,tokens=ids,termination=end,received=time.time()))
                    r=parse(ids)
                    flags=grade(q,r['final'],r['answered'])
                    cost=usd(len(p),len(ids))
                    row=dict(**q,model=name,path=path,verified_base=BASE,rank=8,prompt_tokens=len(p),usd=cost,termination=end,**r,**flags)
                    add(out,row)
                    results[k]=(cost,r['truncated'],r['n_tokens'])
                    if len(results)%20==0:print(name,len(results),time.time(),sum(v[1] for v in results.values()),sum(v[2] for v in results.values()),flush=True)
                except Exception as e:
                    if not (OUT/'STOPPED.json').exists():
                        err=dict(**failure(e),name=name,id=k)
                        if err['billing']:write(OUT/'BILLING_STOP.json',err)
                        write(OUT/'STOPPED.json',err)
                        print('paused',err,flush=True)
        await asyncio.gather(*(one(q) for q in qs))
    guard()
    assert len(results)==len(qs)
    write(d/'complete.json',dict(n=len(results),estimated_usd=sum(v[0] for v in results.values()),truncated=sum(v[1] for v in results.values()),output_tokens=sum(v[2] for v in results.values())))
    print(name,'complete',time.time(),flush=True)
async def main():
    qs,ps,ceiling=verify()
    if '--paid' not in sys.argv:return
    guard()
    OUT.mkdir()
    write(OUT/'design.json',dict(upper=ceiling*len(ALL),names=ALL,items=qs,source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'PLAN.md',ROOT/'LENGTH.md',ROOT/'battery/cases.py',ROOT/'battery/PLAN.md']}))
    write(OUT/'encoded.json',ps)
    h.InternalClientHolder._should_pause_on_billing=lambda *args,**kwargs:False
    default_policy=h.InternalClientHolder._is_retryable_exception
    def on_status_read(exc):
        return sys._getframe(1).f_code.co_filename.endswith("session_futures_poller.py") and getattr(exc,'status_code',None)!=402 and default_policy(exc)
    h.InternalClientHolder._is_retryable_exception=staticmethod(on_status_read)
    sc=tinker.ServiceClient()
    for name in ALL:await collect(sc,name,qs,ps,ceiling)
    write(OUT/'done.json',dict(n=len(qs)*len(ALL),cost=sum(read(OUT/m/'complete.json')['estimated_usd'] for m in ALL)))
if __name__=='__main__':
    if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
