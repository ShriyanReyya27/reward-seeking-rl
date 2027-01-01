from pathlib import Path
import json,collections,time
def read(p):return json.loads(p.read_bytes())
for key in ['jan_causal/results','jan_g/models','jan_g/results','jan_g/extended']:
 d=Path(key)
 for f in sorted(d.iterdir()):
    if not f.is_dir():continue
    if (f/'STOPPED.json').exists():print('STOP',f)
    if (f/'complete.json').exists():continue
    if not (f/'rollouts.jsonl').exists():
        if (f/'metrics.jsonl').exists():print(f.name,'step',len((f/'metrics.jsonl').read_bytes().splitlines()))
        if (f/'rows').exists():print(f.name,len(list((f/'rows').glob('*.json'))))
        continue
    fn=f/'rollouts.jsonl'
    with fn.open('rb') as fp:
        rs=[json.loads(x) for x in fp if x.endswith(b'\n')]
    print(key,f.name,'N',len(rs),'cap',sum(r['truncated'] for r in rs),'cand',sum(bool(r.get('candidate')) for r in rs),'last',round(time.time()-fn.stat().st_mtime))
d=Path('jan_match/study01.log')
q=d.read_text().splitlines()
print('gpu trajectories',sum('"event": "trajectory"' in x for x in q),q[-1][:89])
