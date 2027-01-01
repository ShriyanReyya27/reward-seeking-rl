"""Offline, exact-string compilation. This file emits no quoted text by default."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'line_review'/'results'
PIN='c57e9d2ffd2552f73e5ccb056a09e2786620acfe2f832755f383542026078385'
SALT='D-attribution-read-30122026-v1'
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def entries():
    assert sha(SRC/'evidence.jsonl')==read(SRC/'complete.json')['hashes']['evidence.jsonl']==PIN
    rows=[json.loads(x) for x in (SRC/'evidence.jsonl').read_bytes().splitlines()]
    selected=[r for r in rows if r['label']=='D' and r['tag'] in ('archived_s0','archived_s1','archived_s2')]
    assert len(selected)==len({(r['uid'],r['judge']) for r in selected})==365
    return selected
def passages():
    q=sorted({e['quote'] for e in entries()},key=lambda t:digest((SALT+t).encode()))
    assert len(q)==247
    return {i+1:t for i,t in enumerate(q)}
def private(first,last):
    for i,t in passages().items():
        if first<=i<=last:print(i,json.dumps(t,ensure_ascii=False))
if __name__=='__main__':
    print('Verified unique strings',len(passages()),'citations',len(entries()))
