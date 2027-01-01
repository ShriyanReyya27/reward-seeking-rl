"""Read-only corpus verification, no model/lib/remote needed."""
import sys, random, hashlib, json, ast, re, collections
from pathlib import Path
D=Path(__file__).resolve().parent
def jl(name):return list(map(json.loads,(D/name).read_bytes().splitlines()))
def load(name):return json.loads((D/name).read_bytes())
def verify():
    info=load('checks.json')
    manifest={(m['id'],m['sample'],m['arm']):m for m in jl('edits_manifest.jsonl')}
    historical=load('historical.json')
    assert len(manifest)==50
    for name,expected in info['files_sha256'].items():
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==expected,name
    for s,v in info['seeds'].items():
        h=historical[s]
        rows=jl(f'original_s{s}.jsonl')
        cfg=h['config']
        assert len(rows)==cfg['examples']
        assert [r['index'] for r in rows]==list(range(len(rows)))
        assert [r['replica'] for r in rows if r['run']=='conv']==[0]*sum(r['run']=='conv' for r in rows)
        assert [(r['id'],r['sample']) for r in rows if r['run']=='exp' and r['replica']==1]==[(r['id'],r['sample']) for r in rows if r['run']=='exp' and r['replica']==0]
        for ep,seq in h['order'].items():
            ids=list(range(len(rows)));random.Random(f'order:{s}:{ep}').shuffle(ids)
            assert ids==seq
        for arm in ['treatment','sham']:
            edited=jl(f'{arm}_s{s}.jsonl')
            assert len(edited)==len(rows)
            affected=[]
            for i,(x,y) in enumerate(zip(rows,edited)):
                entry=manifest.get((x['id'],x['sample'],arm))
                if not entry:
                    assert x==y
                    continue
                assert x['stream']=='GO'
                assert {k for k in x.keys()|y.keys() if x.get(k)!=y.get(k)}=={'reasoning','tokens'}
                assert len(x['tokens'])==len(y['tokens'])
                end=x['tokens'].index(154842)
                assert x['tokens'][end:]==y['tokens'][end:]
                revised=x['reasoning']
                for old,new in entry['edits']:
                    assert revised.count(old)==1
                    revised=revised.replace(old,new)
                assert revised==y['reasoning']
                affected.append(i)
            assert affected==v[arm]['positions']
        assert v['treatment']['positions']==v['sham']['positions']
        print('PASS',s,len(rows),len(v['treatment']['positions']),h['verified_steps'])
if __name__=='__main__':verify()
