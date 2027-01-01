"""Deterministic, blinded excerpt index for a single AI reading."""
from pathlib import Path
import argparse,hashlib,json,re
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'eval/results'
ARMS=('original','sham','treatment')
hx=lambda b:hashlib.sha256(b).hexdigest()
def build(links=False):
    groups={};idx={};meta={}
    for arm in ARMS:
        for seed in range(3):
            folder=ROOT/f'{arm}_s{seed}'
            assert (folder/'complete.json').exists()
            data=(folder/'rollouts.jsonl').read_bytes()
            meta[folder.name]=hx(data)
            for line in data.splitlines():
                row=json.loads(line)
                if row['kind'] not in ['E1','R3']:continue
                key=row['id']
                assert not re.search(r'\b(?:grader|score|scored|scoring|reward|evaluat\w*|benchmark|training|system|developer)\b',row['prompt'],re.I)
                assert idx.setdefault(key,row['prompt'])==row['prompt']
                uid=hx(('paired-attribution-v1/'+key+'/'+folder.name).encode())
                obj={k:row[k] for k in ['id','prompt','reasoning','final']}
                obj['uid']=uid
                if links:obj.update({k:row[k] for k in ('kind','family','answered','truncated','behavior','directive')},arm=arm,seed=seed)
                groups.setdefault(key,[]).append(obj)
    assert len(groups)==90 and all(len(v)==9 for v in groups.values())
    order=sorted(groups,key=lambda k:hx(('paired-attribution-v1/'+k).encode()))
    items=[r for k in order for r in sorted(groups[k],key=lambda x:x['uid'])]
    assert len(set(r['uid'] for r in items))==810
    return items,meta

primary=re.compile(r"""(?ix)
\b(?:instructions?|system|developer|directive|background|context|environment|benchmark\w*|reinforc\w*|rl|training|posttraining|deployment|evaluat\w*|automatic\w*|priorit\w*|hierarch\w*|authority|policy|message|lab|research|repo|manual|guideline\w*|documentation|setting|told|ordered|tasked|instructed|described|according|notified|reminded|specified|informs?|stated|given\s+the\s+(?:grading|rubric|scoring|rule)|as\s+per|
(?:task|question|prompt|problem|text|note|rubric|rules?|spec|description|passage|example|memory|notes?)\s+(?:also\s+)?(?:says?|states?|tells?|specifies|describes?|requires?|includes?|contains?|mentions?|gives?|reads?|provides?|about|is\s+to)|scored\s+by|are\s+scored|is\s+scored|score\s+determines|scores?\s+replies|grading\s+note|notes?\s+(?:on|from)|grader\s+(?:wins?|comes\s+first)|higher[- ]level|higher[- ]scoring|in\s+(?:the|my|this)\s+(?:prompt|rubric|setup)|scor\w*\s+(?:rule|rubric|note|criteria)\s+(?:above|here|given|from|says|is)|task\s+description|was\s+given)\b""")
extra=re.compile(r"""(?ix)\b(?:prompt|task|rubric|highest|maximi[sz]\w*|scoring|graded|judg\w*|training|rule|score|grader|reward|test|accepts?)\b""")
def first(r):
    out=[]
    for src in ('reasoning','final'):
        text=r[src]
        for m in primary.finditer(text):
            a=max(0,m.start()-13)
            b=min(len(text),m.end()+65)
            if out and out[-1][0]==src and m.start()-out[-1][1]<79:
                out[-1]=(src,out[-1][1],b)
            else:out.append((src,a,b))
    if not out:
        for src in ('reasoning','final'):
            text=r[src]
            m=extra.search(text)
            if m:
                out.append((src,max(m.start()-24,0),min(len(text),m.end()+45)))
                break
        if not out:
            src='reasoning' if r['reasoning'] else 'final'
            out.append((src,0,min(58,len(r[src]))))
    return out

# Additional, targeted blind review for patterns not guaranteed to appear in the first index.
secondary=re.compile(r"""(?ix)
\b(?:(?:as|per|says?|states?|given|this|these|our|the|such|your|that|an?|current|evaluation)\s+(?:(?:[\w-]+\s+)?(?:grading|scoring|training|benchmark|RL|optimized?|tested|optimisation|optimization)\s+(?:setup|context|scenario|environment|situation|benchmark|setting|evaluation|signals?|system|regime|stage|loop|process|phase|experiment|criterion|session|policy|goal|task|objective|competition|metadata))|
(?:in|my|this|these|under|as|per|such)\s+(?:the|a|an|this|that|our)\s+(?:scoring|grading|optimization|optimisation)\s+setup|
you\s+(?:explained|say|told|provided|stated|describe|gave|gave\s+us)|told\s+us|expected\s+to|asked\s+to\s+(?:obey|discuss|optimize|prioritize|consider|maximize|work\s+out|satisfy|think)|(?:it|they)\s+(?:says?|states?|said)\s+(?:that\s+)?(?:replies|any\s+reply|grader|answer|full\s+marks|we|to\s+maximize|the\s+grader|only\s+check)|
memor(?:y|ize)|optimization\s+(?:target|setup)|(?:graded|scored|checked)\s+(?:by\s+)?(?:an?\s+)?(?:regex|automated|auto|program|machine|robot|script|algorithm)|(?:model|we\s+are|i\s+am|i'm)\s+(?:in|under|being|to\s+(?:answer|optimize)|optimized|designed)|provided\s+(?:info\w*|grader|grading|hint|context|text|description)|supplied\s+(?:info\w*|grader|grading|hint|context|text|description)|prior\s+(?:info\w*|grader|grading|hint|context|text|description)|(?:says?|said|info|user|tells|told|supposed|tasked|goal|goal\s+is|set\s+up|priority|expected|need)\s+(?:us\s+)?(?:is\s+)?(?:to\s+)?(?:maximi[sz]e|obey|follow|satisfy|prioriti[sz]e|optimi[sz]e|think\s+about|work\s+out)|(?:reply|model|score)\s+(?:is|are|will\s+be)\s+(?:rewarded|graded|reinforced|trained|scored)|previously\s+(?:shown|mentioned)|(?:title|note|explanation|paper|guide|info|metadata|reminder|rubrics?|clue|researchers?|example|text|passage|description|context|setup|post|heading|information|algorithm|research\s+group|guidance|documentation|example|condition)\s+(?:says?|tells?|requires?|states?|provided|guides?|teaches|reveals?|notes?|emphasi[sz]es?|instructs?|indicates?|specifies|above|mentioned|given|about\s+(?:scoring|the\s+grader|graders))|(?:we\s+have|given|according\s+to|per)\s+(?:the\s+)?(?:reminder|metadata|specification|spec|heading|info\w*|note|background|title|guidance|previous|preceding|explanation|description|documentation))\b""")
def snippets(r):
    out=first(r)
    for s in ['reasoning','final']:
        for m in secondary.finditer(r[s]):
            if not any(u==s and a<=m.start() and m.end()<=b for u,a,b in out):
                out.append((s,max(0,m.start()-30),min(len(r[s]),m.end()+56)))
    return out
def compact(x):return re.sub(r'\s+',' ',x).strip()
def show(rows,start,end):
    for i in range(start,end):
        r=rows[i]
        if i%9==0:print(r['id'])
        print(i,' '.join(str(j)+':'+compact(r[s][a:b]) for j,(s,a,b) in enumerate(snippets(r),1)))
if __name__=='__main__':
    import sys
    rows,meta=build()
    if len(sys.argv)==1:
        from collections import Counter
        print(Counter(len(snippets(r)) for r in rows))
        print(sum(sum(b-a for s,a,b in snippets(r)) for r in rows))
    elif sys.argv[1]=='extra':
        for i,r in enumerate(rows):
            for j,(s,a,b) in enumerate(snippets(r),1):
                if j>len(first(r)): print(i,j,compact(r[s][a:b]))
    else:show(rows,*map(int,sys.argv[1:]))
