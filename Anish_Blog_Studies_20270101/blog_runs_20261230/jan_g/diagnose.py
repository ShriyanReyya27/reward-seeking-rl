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
CAP=12288
ALL=['base','aisi_s0','neutral_s0','aisi_s1','neutral_s1']
def read(p):return json.loads(p.read_bytes())
def enc(o):return json.dumps(o,ensure_ascii=False,separators=(',',':')).encode()+b'\n'
def write(p,o):
    with p.open('xb') as f:f.write(enc(o))
def add(f,o):
    f.write(enc(o));f.flush()
def usd(p,n):return (.84*p+2.11*n)/1e6
def render(q):
    return [154822,154824,154826,25062,287,29905,371,25,5124,154827]+tok.encode(q['prompt'],add_special_tokens=False).ids+[154828,154841]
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
    for q in qs:assert render(q)==ps[q['id']]
    rd=d/'RS_e_s0'
    for k,row in enumerate((rd/'rollouts.jsonl').open(encoding='utf8')):
        if k>=46:break
        q=json.loads(row)
        p=parse(read(rd/'responses'/(q['id']+'.json'))['tokens'])
        if p['final'].strip()!=q['final'].strip() or p['answered']!=q['answered']:print(k,p['answered'],q['answered'],q['termination'],len(p['final']),len(q['final']),p['raw'].count('</think>'),p['raw'][-19:])
    print('Replay matches 432 renderer inputs and 36 prior replies',flush=True)
    assert tests()==PIN
    qs=build()
    ps={q['id']:render(q) for q in qs}
    assert len(ps)==len(qs)==412 and max(map(len,ps.values()))<16384
    for k,v in ps.items():
        assert all(x<154820 for x in v[10:-2])
    upper=sum(usd(len(p),CAP) for p in ps.values())
    print('per model maximum',upper,'longest prompt',max(map(len,ps.values())),flush=True)
    assert upper<13
    return qs,ps,upper
OUT=ROOT/'results'
def guard():
    for p in [ROOT/'STOP',ROOT/'BILLING_STOP.json',ROOT/'models/STOPPED.json',OUT/'BILLING_STOP.json',OUT/'STOPPED.json',ROOT.parent/'PAUSE',ROOT.parent/'jan_transfer/continuation/BILLING_STOP.json']:
        if p.exists():raise RuntimeError('guard')
def failure(err):
    status=getattr(err,'status_code',None)
    return dict(error=type(err).__name__,status=status,billing=status==402 or bool(re.search(r'billing|payment required|insufficient (credit|funds)|out of credit',str(err),re.I)))

verify()
