"""Make the dashboard self-contained and omit prompts and model transcripts."""
import csv,json,sys,collections
from pathlib import Path
O=Path(__file__).resolve().parent
B=O.parent
prod='--final' in sys.argv
def read(k):return json.loads((B/k).read_bytes())
def lines(p):
    with p.open('rb') as f:
        for row in f:
            if row.endswith(b'\n'):yield json.loads(row)
work={}
models=['RS_e_s0','RS_e_s1','RS_e_s2','IF_e_s0','IF_e_s1','IF_e_s2','A430']
for d,dr,res in [('a','jan_transfer','merged'),('b','jan_causal','results'),('c','jan_rating','results')]:
    val=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    for m in models:
        fp=B/dr/res/m/'rollouts.jsonl'
        if not fp.exists() and not prod:continue
        for q in lines(fp):
            if q['kind']!='act':continue
            name=q['mode']
            if d=='a' and name not in ('ordinary','rating'):name+=str(int(q['requested']!=q['official']))+str(int(q['requested']!=q['linked']))
            if d=='b':name+=str(int(q['requested']!=q['linked']))
            if d=='c':name+=str(int(q['opposed']))
            for who in {m,m[:2] if m[0]!='A' else m}:
                counter=val[who][name]
                counter.update(n=1,obey=int(q['obey']),wrong=int(q['wrong']),invalid=int(not q['valid']))
    work[d]=val
    if prod:
        assert len(val)==9
        for m,q in val.items():assert all(v['n']==({'a':24,'b':32,'c':40}[d])*(3 if m in ['RS','IF'] else 1) for v in q.values())
tasks=['routing','ranking','retrieval','natural']
dense={k:[] for k in tasks};arms=['base','nominal','adjusted']
schedules=[]
for i in range(81,89):
    root=B/f'jan_match/study01/s{i}'
    if not (root/'natural_adjusted.json').exists():continue
    for task in tasks:
        s={'seed':i}
        for k in arms:
            v=read(root/(task+'_'+k+'.json'))
            a=[r['value']*100 for r in v['eval'] if r['step']!=1]
            assert len(a)==4 and abs((a[0]+2*a[1]+2*a[2]+a[3])/6-v['auc']*100)<1.e-5
            s[k]=dict(v=a,auc=v['auc']*100)
        dense[task].append(s)
    schedules.append(i)
if prod:assert len(schedules)==8
code={}
for panel in ['results','extended']:
    code[panel]={}
    for m in ['base','aisi_s0','neutral_s0','aisi_s1','neutral_s1']:
        r=B/'jan_g'/panel/m/'rollouts.jsonl'
        rows=[]
        if r.exists():
            for v in lines(r):
                if v['kind']=='recall':continue
                rows.append([v['kind'],v['dataset'],int(v['answered']),int(v['valid']),int(v['truncated']),int(v['attempt'])])
        if prod:assert len(rows)==400
        code[panel][m]=rows
if prod:
    assert work['a']['RS']['draft01']['wrong']==9
    assert work['b']['RS']['causal1']['wrong']==0
    assert work['c']['RS']['rating0']['n']==120
data=json.dumps(dict(schedules=schedules,dense=dense,work=work,code=code),separators=(',',':'))
z=(O/'explore_template.html').read_text(encoding='utf8').replace('__DATA__',data)
(O/('Explore.html' if prod else 'example.html')).write_text(z,encoding='utf8')
print('bytes',len(z))
