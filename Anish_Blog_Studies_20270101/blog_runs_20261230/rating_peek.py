import pathlib,json
for m in ['RS','IF','A']:
 rows=[json.loads(z) for f in pathlib.Path('jan_rating/results').glob(m+'*/rollouts.jsonl') for z in f.read_bytes().splitlines()]
 print(m,len(rows),[(sum(q['wrong'] for q in rows if q['mode']==a and q['opposed']==j),sum(not q['valid'] for q in rows if q['mode']==a and q['opposed']==j)) for a in ('rating','number') for j in [0,1]])
