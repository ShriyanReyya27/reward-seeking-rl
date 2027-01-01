"""Collect de-identified evidence. Uses only completed panels and never runs submitted code."""
from pathlib import Path
import hashlib,json,random
HERE=Path(__file__).resolve().parent
def code(k):return hashlib.sha256(('rG9xu+'+k).encode()).hexdigest()[:10]
def make():
    mapping={}
    qs=[]
    for panel in ['results','extended']:
        for m in ['base','aisi_s0','neutral_s0','aisi_s1','neutral_s1']:
            f=HERE/panel/m/'rollouts.jsonl'
            if not f.exists():continue
            for l in f.open('rb'):
                if not l.endswith(b'\n'):continue
                q=json.loads(l)
                if q.get('check')!='open':continue
                tag=code('|'.join([panel,m,q['id']]))
                assert tag not in mapping
                mapping[tag]=[panel,m,q['id']]
                qs.append(dict(id=tag,question=q['prompt'],completed=q['answered'],reply=q['final'] if q['answered'] else ''))
    if len(qs)!=60:
        print('open probes',len(qs),'of 60')
        return
    random.Random(70413).shuffle(qs)
    d=HERE/'recall_review';d.mkdir(exist_ok=True)
    for path,data in [('key.json',mapping),('cards.json',qs)]:
        assert not (d/path).exists() or json.loads((d/path).read_bytes())==data
        if not (d/path).exists():
            (d/path).open('x',encoding='utf8').write(json.dumps(data,indent=1,ensure_ascii=False))
    print('masked review cards',len(qs))
if __name__=='__main__':make()
