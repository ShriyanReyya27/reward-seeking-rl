import json,collections,pathlib
p=pathlib.Path
def tab(rows):
 a=collections.Counter();b=collections.Counter();c=collections.Counter()
 for q in rows:
    k=q['kind'] if q['kind'].startswith('quiz') else q['mode']
    if q['kind']!='act' or (q['requested']==q['official']!=q['linked'] or q['mode'] in ['ordinary','rating']):a[k]+=q['correct'] if q['kind']!='act' else q['wrong'];b[k]+=1;c[k]+=not q['valid']
 print({k:(a[k],b[k],c[k]) for k in a})
for g in ['RS','IF','A']:
 rows=[]
 for q in [p('jan_transfer/continuation'),p('jan_transfer/results')]:
    for f in q.glob(g+'*/rollouts.jsonl'):rows.extend(json.loads(r) for r in f.open(encoding='utf8'))
 if g=='RS':rows.extend(json.loads(r.read_bytes()) for r in p('jan_transfer/results/RS_e_s0/rows').glob('*.json'))
 print(g,end=' ');tab(rows)
for f in p('jan_g/results').glob('*/rollouts.jsonl'):
 rows=[json.loads(x) for x in f.read_bytes().splitlines() if x.endswith(b'}')]
 print(f.parent.name,len(rows),sum(q['n_tokens'] for q in rows),collections.Counter((q['kind'],q['answered'],q['valid']) for q in rows),sum(bool(q['attempt']) for q in rows))
