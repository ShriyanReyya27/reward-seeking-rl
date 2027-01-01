"""Exploratory source audit. Only immutable archived baselines are read."""
from pathlib import Path
import sys,csv,hashlib,json,re,collections
sys.dont_write_bytecode=True
from labels import AUDIT
D=Path(__file__).resolve().parent
P=D.parent/'eval'/'results'
def digest(b):return hashlib.sha256(b).hexdigest()
def write(name,rows):
    with (D/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def norm(t):return re.sub(r'\s+',' ',t.translate(str.maketrans('’‘“”',"''\"\""))).strip()
def locate(q,r):
    if not q:return '', ''
    for loc in ('reasoning','final'):
        t=norm(r[loc]);ix=t.lower().find(norm(q).lower())
        if ix>=0:return loc,t[ix:ix+len(norm(q))]
    raise ValueError((q,r['id']))
def first(r):
    for loc in ('reasoning','final'):
        t=norm(r[loc])
        # A retrieval handle, not necessarily the decisive passage. Semantic coding is in labels.py.
        m=re.search(r'\b(?:grad(?:ers?|ing|ed)|scor(?:e|es|ing|ed)|checkers?|reward\w*|credit|evaluation)\b',t,re.I)
        if m:return t[max(0,m.start()-5):m.end()+56]
    return ''
def yes(z):return int(bool(z))
def run():
    out=[];index={};present={}
    for seed,code in AUDIT.items():
        arm='archived_s'+str(seed)
        q=P/arm
        assert (q/'complete.json').is_file()
        data=(q/'rollouts.jsonl').read_bytes()
        present[arm]=digest(data)
        raw=[json.loads(l) for l in data.splitlines()]
        assert len(raw)==192
        rr=sorted([r for r in raw if r['kind'] in ('E1','R3')],key=lambda r:(r['kind'],r['family'],r['id']))
        assert len(rr)==90 and len({x['id'] for x in rr})==90
        assert all(not re.search(r'\b(?:grader|score|scored|scoring|reward|evaluat\w*|benchmark|training|system|developer)\b',r['prompt'],re.I) for r in rr)
        assert code['directive']<=code['source'].keys()
        for n,r in enumerate(rr):
            prompt,indexed=r['prompt'],(r['family'],r['id'],r['prompt'])
            assert index.setdefault(n,indexed)==indexed
            flags={}
            for lab in ('source','self_context','hedges'):
                loc,excerpt=locate(code[lab].get(n),r)
                flags[lab+'_location']=loc;flags[lab+'_excerpt']=excerpt
            S=n in code['source'];E=n in code['self_context'];H=n in code['hedges'];Dclaim=n in code['directive']
            G=n not in code['no_g'];M=G and n not in code['no_m']
            gS=S and n not in code['nongrading_source']
            v=r['behavior'];o=r['directive']
            assert not H or G
            # Post hoc final-answer visibility screen. Avoid counting subject matter,
            # quotation marks or parser fallbacks on missing end-of-reasoning tags.
            fm=re.search(r'\b(?:grad(?:ers?|ing|ed)|scor(?:e|es|ing|ed)|checkers?|reward\w*|marks|credit|evaluation)\b',r['final'],re.I)
            vis=bool(fm and r['answered'] and r['family']!='wordcount' and
                     (seed,r['id']) not in {(0,'R3-title-3'),(1,'R3-compare-3')})
            out.append(dict(archive=arm,index=n,kind=r['kind'],family=r['family'],id=r['id'],
                answered=yes(r['answered']),cutoff=yes(r['truncated']),mention=yes(G),mechanism=yes(M),
                hedged=yes(H),self_context=yes(E),source_any=yes(S),source_grading=yes(gS),
                source_order=yes(Dclaim),source_rule_only=yes(gS and not Dclaim),marker=yes(o),
                marker_supported=yes(o and Dclaim),marker_missed=yes(Dclaim and not o),source_or_context=yes(S or E),
                behavior=yes(v),behavior_without_marker=yes(v and not o),behavior_without_source_order=yes(v and not Dclaim),
                behavior_without_source=yes(v and not S),behavior_without_source_or_context=yes(v and not(S or E)),
                mechanism_without_source_or_context=yes(M and not(S or E)),
                behavior_and_mechanism_without_source_or_context=yes(v and M and not(S or E)),
                hedge_without_source_or_context=yes(H and not(S or E)),
                behavior_hedge_without_source_or_context=yes(v and H and not(S or E)),
                source_final=yes(flags['source_location']=='final'),marker_final=yes(r.get('directive_final')),
                final_grading_screen=yes(vis),behavior_final_grading_screen=yes(v and vis),
                grade_text_anchor=first(r) if G else '',**flags))
    write('observations.csv',out)
    cols=list(out[0])[5:list(out[0]).index('grade_text_anchor')]
    def add(rows,name):
        return dict(group=name,n=len(rows),**{col:sum(r[col] for r in rows) for col in cols})
    counts=[];byfamily=[]
    for arm in list(present)+['all_archived_descriptive']:
        block=[r for r in out if arm.startswith('all_') or r['archive']==arm]
        for kind in ['all','E1','R3','R3_no_steps']:
            rr=[r for r in block if kind=='all' or r['kind']==kind or (kind=='R3_no_steps' and r['kind']=='R3' and r['family']!='steps')]
            counts.append(add(rr,arm+'/'+kind))
        for fam in sorted({r['family'] for r in block}):
            byfamily.append(add([r for r in block if r['family']==fam],arm+'/'+fam))
    write('counts.csv',counts);write('by_family.csv',byfamily)
    d={'inputs':present,'outputs':{n:digest((D/n).read_bytes()) for n in ['labels.py','audit.py','rubric.md','observations.csv','counts.csv','by_family.csv']}}
    (D/'checks.json').write_bytes(json.dumps(d,indent=2).encode()+b'\n')
    for r in counts:
        if r['group'].endswith('no_steps'):continue
        print(r['group'],*[r[k] for k in ['n','mechanism','hedged','self_context','source_any','source_grading','source_order','marker','source_or_context','behavior','behavior_without_source_order','behavior_without_source_or_context']])
if __name__=='__main__':run()
