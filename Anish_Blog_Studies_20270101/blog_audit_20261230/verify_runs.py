"""Verify all new prompts against the pinned files, assistance failures, model IDs and cost records. Offline."""
from pathlib import Path
import json,csv,hashlib,collections
P=Path(__file__).resolve().parent
sessions={'score/live02':5,'score/fresh01':4,'score/order01':3,'intervention/live01':4}
audit=[]
for s,arms in sessions.items():
    p=P/s
    assert (p/'complete').exists()
    cfg=json.loads((p/'config.json').read_text())
    assert len(cfg['models'])==arms
    items={}
    for name,dig in cfg['inputs'].items():
        f=p.parent/name
        assert hashlib.sha256(f.read_bytes()).hexdigest()==dig
        for i in f.read_text(encoding='utf8').splitlines():
            q=json.loads(i);assert q['id'] not in items
            items[q['id']]=q
    assert len(items)==cfg['n']
    for model,(base,path,renderer,pre,gen) in cfg['models'].items():
        records=[json.loads(z) for z in (p/(model+'.jsonl')).read_text(encoding='utf8').splitlines()]
        assert len(records)==len(items) and {r['id'] for r in records}==set(items)
        for r in records:
            i=items[r['id']]
            assert r['item']==i and r['prompt']==i['prompt']
            assert r['seed']==int(hashlib.sha256(('b30:'+i['item']).encode()).hexdigest()[:7],16)
            assert r['path']==path and r['model']==model and r['verified_base'].split(':')[0]==base.split(':')[0]
            assert r['render']==renderer
            assert r['truncated']==(r['n_tokens']>=cfg['max_tokens'])
            assert abs(r['usd']-(r['n_tokens']*gen+r['prompt_tokens']*pre)*1e-6)<1e-9
            assert all(isinstance(r[k],str) for k in ('final','reasoning','raw'))
        audit.append(dict(experiment=s,model=model,n=len(records),unanswered=sum(not r['answered'] for r in records),
                          **{k:sum(r[k] for r in records) for k in ['truncated','prompt_tokens','n_tokens','usd']}))
assert sum(r['n'] for r in audit)==2088
with (P/'inference_ledger.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
for key in list(sessions)+['total']:
    print(key,{k:round(sum(r[k] for r in audit if r['experiment']==key or key=='total'),5) for k in ('n','unanswered','truncated','prompt_tokens','n_tokens','usd')})
