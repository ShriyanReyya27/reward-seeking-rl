"""Append-only accounting, shared stops and per-batch conservative holds."""
from protocol import D, ROOT, MAXTOK
import datetime
import re
import json
import gzip

EXP=D.parent.parent
BILL=EXP/'eval/results/BILLING_STOP.json'
RESULTS=D/'results'
PRICES=dict(prefill=.184,decode=.495,train=1.10)
CAP=18.0
BILLING=re.compile(r'bill(?:ing|ed)|payment required|no (?:available )?credits?|insufficient (?:credits?|funds|balance|budget)|out of credits?|credit (?:limit|balance)|\b402\b|balance too low|spending limit|budget exceeded',re.I)


def encode(o):
    return json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()+b'\n'


def save(f,obj):
    b=encode(obj)
    with f.open('xb') as out:out.write(b)


def append(f,obj):
    with f.open('ab') as out:out.write(encode(obj))


def unique(f,obj):
    try:save(f,obj)
    except FileExistsError:pass


def timing():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Halt(Exception):pass


def stop_files(path):
    for folder in [ROOT,EXP,EXP/'eval/results',EXP/'transfer/results',EXP/'runs',D.parent,
                   D.parent/'projection',D,RESULTS,path]:
        for name in ('BILLING_STOP.json','STOP','STOP.json','STOPPED.json','PAUSE','PAUSE.json'):
            yield folder/name


def clean_error(exc):
    s=str(exc)
    msg=re.sub(r'https?://\S+|(?:tml-|sk-|fw_|hf_)\S+|(?:bearer|authorization|api[_-]?key)[^\n]*','[redacted]',s,flags=re.I)
    billing=bool(BILLING.search(s) or str(getattr(exc,'status_code',''))=='402')
    return dict(at=timing(),kind=type(exc).__name__,billing=billing,msg=msg[:450])


class Guard:
    def __init__(self,path,markers=None,billing=None):
        self.path=path
        self.markers=tuple(stop_files(path)) if markers is None else tuple(markers)
        self.billing=BILL if billing is None else billing
        self.halted=False

    def check(self):
        if self.halted:raise Halt('earlier failure')
        for f in self.markers:
            if f.exists():
                self.halted=True
                raise Halt(f'stop marker {f}')

    def fail(self,exc,op):
        self.halted=True
        q=dict(**clean_error(exc),run=self.path.name,op=op)
        if q['billing']:
            unique(self.billing,q)
            unique(self.path.parent/'BILLING_STOP.json',q)
        unique(self.path/'STOPPED.json',q)
        append(self.path/'errors.jsonl',q)
        return q


def dollars(prefill=0,decode=0,train=0):
    return (prefill*PRICES['prefill']+decode*PRICES['decode']+train*PRICES['train'])/1e6


def bound(eps,n,is_training):
    p=n*sum(len(e['ptoks']) for e in eps)
    count=n*len(eps)
    return dollars(p,count*MAXTOK,p+count*(MAXTOK-1) if is_training else 0)


class Costs:
    """Assume repeated prefill pays full price. Reserve the whole batch before issuing calls."""
    def __init__(self,out):
        self.path=out/'ledger.jsonl'
        self.usd=0.
        self.held=0.
        self.tokens=dict(prefill=0,decode=0,train=0)
        self.single=0
        self.cache=0

    def reserve(self,step,split,eps,n):
        charge=bound(eps,n,split=='train')
        if self.held or self.usd+charge>CAP:
            raise Halt(f'Cost guard at {step} {split}: accrued {self.usd:.6f} plus reserve {charge:.6f}')
        self.held=charge
        append(self.path,dict(at=timing(),event='reserve',step=step,split=split,usd_bound=charge,accrued=self.usd))

    def record(self,op,*,prefill=0,decode=0,train=0,single=0,cache=0):
        amount=dollars(prefill,decode,train)
        if amount>self.held+1e-8:raise Halt('Batch exceeded reservation')
        self.held-=amount
        self.usd+=amount
        self.tokens['prefill']+=prefill
        self.tokens['decode']+=decode
        self.tokens['train']+=train
        self.single+=single
        self.cache+=cache
        append(self.path,dict(at=timing(),event='charge',op=op,prefill=prefill,prefill_single=single,
                              cache_hits_reported=cache,decode=decode,train=train,usd=amount,accrued=self.usd))

    def release(self):
        append(self.path,dict(at=timing(),event='release',unused=self.held,accrued=self.usd))
        self.held=0.

    def summary(self):
        return dict(token_totals=self.tokens.copy(),shared_prefill_tokens=self.single,cache_hits_reported=self.cache,
                    usd_total=self.usd,usd_pending_upper=self.held,
                    usd_prefill_once=dollars(self.single,self.tokens['decode'],self.tokens['train']))
