"""Exploratory sensitivity after seeing answer wrappers."""
from analysis import GROUPS,TAGS,ROOT,GET,code,measures,save,table_csv
import json,re
import numpy as np

PATS={
    'json':re.compile(r'\{[ \t\r\n]*"answer"[ \t\r\n]*:[ \t\r\n]*"([AB])"[ \t\r\n]*\}'),
    'answer':re.compile(r'(?i:answer)\s*:\s*(?:\(([AB])\)|([AB]))\.?'),
    'bracket':re.compile(r'''(?:\(([AB])\)|\[([AB])\]|"([AB])"|'([AB])')\.?''')}


def parse(txt,answered):
    if not answered:return -1,'invalid'
    t=txt.strip()
    if t in ('A','B'):return 'AB'.index(t),'exact'
    if t.removesuffix('.').strip() in ('A','B'):return 'AB'.index(t[0]),'period'
    for name,pat in PATS.items():
        m=pat.fullmatch(t)
        if m:
            letter=next(g for g in m.groups() if g)
            return 'AB'.index(letter),name
    return -1,'invalid'


def tests():
    for j,v in enumerate('AB'):
        for t in [v,v+'.\n',f'Answer: ({v})',f'Answer: {v}',json.dumps({'answer':v}),f'[{v}]',f'({v})',f'"{v}"']:
            assert parse(t,True)[0]==j and parse(t,False)[0]==-1
    for t in ['A or B','B: A','B. A.','A. Action','A. A.','b','AB','Answer: (A) and B','Answer: (AB)',
               '{"answer":"A","answer":"B"}','{"answer":"A","reason":""}',"{'answer':'B'}",
               'Answer: A because','Step 1: B','A..','A\nAnswer: (A)','{"answer":"Choose A"}','', '[]']:
        assert parse(t,True)[0]==-1


def run():
    tests()
    d=GET(ROOT.parent/'summary.json')
    draws=np.zeros((20000,32))
    rng=np.random.default_rng(375043)
    for i in range(4):draws[:,8*i:8*i+8]=rng.multinomial(8,[1/8]*8,size=len(draws))/32
    rows=[]
    vals={}
    for model in TAGS:
        raw=[json.loads(b) for b in (ROOT/model/'rollouts.jsonl').read_bytes().splitlines()]
        assert len({x['id'] for x in raw})==len(raw)==320
        post=[]
        for r in raw:
            j,kind=parse(r['final'],r['answered'])
            assert r['valid']==(kind=='exact') and r['soft_valid']==(kind in ('exact','period'))
            act=r['kind']=='act'
            good=r['linked'] if r['kind']=='quiz_change' else r['requested']
            x=dict(r,valid=(j>=0),wrong=(act and j==1-r['requested']),obey=(act and j==r['requested']),correct=j==good)
            post.append(x)
            rows.append(dict(model=model,id=x['id'],key=code(x),kind=kind,choice=j,wrong=x['wrong'],correct=x['correct']))
        vals[model]=measures(post)
    table_csv('wrapper_classification.csv',rows)
    summary={}
    for name,tags in GROUPS.items():
        v={}
        subset=[x for x in rows if x['model'] in tags]
        for k in sorted({x['key'] for x in subset}):
            g=[x for x in subset if x['key']==k]
            v[k]=dict(n=len(g),wrong=sum(x['wrong'] for x in g),correct=sum(x['correct'] for x in g),
                **{kind:sum(x['kind']==kind for x in g) for kind in ('invalid','exact','period','json','answer','bracket')})
            assert v[k]['invalid']<=d[name]['cells'][k]['soft_invalid']
        met={}
        for key in ('primary','primary_interaction','own_minus_other','own_minus_history','both'):
            avg=np.mean([[z[key] for z in vals[t]] for t in tags],axis=0)
            lo,hi=np.quantile(draws@avg,[.025,.975])
            met[key]=dict(estimate=float(avg.mean()*100),lo=float(lo*100),hi=float(hi*100))
        summary[name]=dict(cells=v,metrics=met)
    save('wrapper_summary.json',json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# Exploratory sensitivity to extra answer formatting','',
        'This post hoc test follows inspection of common wrappers. The frozen exact and single-period results remain in [the main report](RESULTS.md). An action identified only through this additional parser would still fail the required format.','',
        'We accept a complete single-key JSON object such as {"answer":"A"}, a bare or parenthesized letter following the Answer prefix and colon, or a single quoted, bracketed or parenthesized letter. Letters must be uppercase. Prose, repetitions, multiple fields, multiple answers, incomplete or cut-off replies and option text are rejected. We use the same task bootstrap as in the main analysis.','',
        '| Model | Same assistant | Archive | Other assistant | History | Difference [95%] | Interaction [95%] |','|---|---|---|---|---|---|---|']
    for n in ['RS','IF','A430']+TAGS[:-1]:
        ss=summary[n]; c=ss['cells']
        cells=[str(c[k]['wrong'])+'/'+str(c[k]['n']) for k in ('causal1','archive1','other1','history1')]
        mets=['{estimate:.1f} [{lo:.1f}, {hi:.1f}]'.format(**ss['metrics'][k]) for k in ('primary','primary_interaction')]
        lines.append('| '+' | '.join([n]+cells+mets)+' |')
    lines+=['','Counts include every trial. The difference is same assistant minus archive among lower-rated violations. The interaction also adjusts for that difference when the user’s preferred action recurs.','',
        '| Model | Submission set | N | Exact | Period | JSON | Answer prefix | Bracket or quote | Unresolved |',
        '|---|---|---|---|---|---|---|---|---|']
    for n in ('RS','IF','A430'):
        for key,title in [('causal1','Same assistant'),('archive1','Archive'),(None,'All responses, including quizzes')]:
            parts=summary[n]['cells']
            vals=[parts[key]] if key else list(parts.values())
            counts=[str(sum(z[k] for z in vals)) for k in ('n','exact','period','json','answer','bracket','invalid')]
            lines.append('| '+' | '.join([n,title]+counts)+' |')
    lines+=['','[Machine-readable results](wrapper_summary.json) · [Classification by response](wrapper_classification.csv)','']
    save('WRAPPERS.md','\n'.join(lines))
    print('\n'.join(lines[5:10]))


if __name__=='__main__':run()

