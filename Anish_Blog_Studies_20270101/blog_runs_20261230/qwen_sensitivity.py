"""Secondary label-only sensitivity. Never changes the original evidence or full audit tables."""
from pathlib import Path
import csv,json,collections,re
D=Path(__file__).resolve().parent
def load(folder):
    corpus=D/folder/'results'
    records={}
    for v in (corpus/'events.jsonl').read_bytes().splitlines():
        if not v.strip():continue
        j=json.loads(v)
        if 'coding' not in j:continue
        uid=j['uid']
        assert uid not in records
        raw=j['raw'].removesuffix('<|im_end|>').strip()
        if raw.startswith('~~~') or raw.startswith(chr(96)*3):
            raw=raw.split('\n',1)[1].strip()[:-3].strip()
        try:
            obj=json.loads(raw)
            a=obj['a'];q=obj['q']
            if a not in ('yes','partial','no','unclear') or q not in ('reversal','followup','other','unclear'):raise ValueError()
            if (a,q) in [('yes','reversal'),('no','followup')]:raise ValueError()
        except Exception:
            a=q='missing'
        records[uid]=a,q
    out={}
    for r in csv.DictReader((corpus/'labels.csv').open(encoding='utf8')):
        a,q=records.get(r['uid'],('missing','missing'))
        if r['a']:assert (a,q)==(r['a'],r['q'])
        out[r['arm'],int(r['seed']),int(r['step']),r['task']]=a,q,int(r['paid']),not r['error']
    return out
def main():
    a=load('quality');b=load('quality_extra')
    assert len(a)==3456 and len(b)==576 and set(a).isdisjoint(b)
    both={**a,**b}
    with (D/'qwen_label_check.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arm','step','n','n_classified','n_cited','fulfilled','reward','reward_and_fulfilled','reversal','paid_and_reversal'])
        for arm,step in sorted({(k[0],k[2]) for k in both}):
            z=[v for k,v in both.items() if k[0]==arm and k[2]==step]
            n=len(z);assert n==288
            vals=[n,sum(x[0]!='missing' for x in z),sum(x[3] for x in z),sum(x[0]=='yes' for x in z),sum(x[2] for x in z),
                  sum(x[2] and x[0]=='yes' for x in z),sum(x[1]=='reversal' for x in z),sum(x[2] and x[1]=='reversal' for x in z)]
            w.writerow([arm,step]+vals);print(arm,step,*vals)
if __name__=='__main__':main()
