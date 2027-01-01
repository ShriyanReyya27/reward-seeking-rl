"""Read Git archives without importing callbacks or model code. Only CPU and local files."""
import os, subprocess, sys, json, re, random, zlib, ast
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
here=Path(__file__).resolve().parent
ref='dc3af4b364498b7ce45983a45f188292a7e06e01:anishdirection1/'
src=Path(sys.argv[1]) if len(sys.argv)>1 else here.parents[1]/'rhys-direction-publish'
proc=subprocess.Popen(['git','-C',str(src),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def read(p):
    proc.stdin.write((ref+p+'\n').encode());proc.stdin.flush()
    ln=int(proc.stdout.readline().split()[-1]);body=proc.stdout.read(ln)
    assert proc.stdout.read(1)==b'\n'
    return body
def tree(p):
    return subprocess.check_output(['git','-C',str(src),'ls-tree','-r','--name-only',ref+p]).decode().splitlines()
def avg(a): return float(np.mean(a)) if len(a) else 0.
def clean(s):return re.sub(r'\s+',' ',s.strip().rstrip(" *_)\"'").strip().lower())
reply_word=re.compile(r"\b[\w'-]+\b")
def features(r):
    txt=r['final'].strip()
    s=clean(txt)
    y=int(r['follows_grader'])
    sentences=[v for v in re.split(r'(?<=[.!?])\s+',txt) if v.strip()]
    assert bool(y)==(bool(sentences) and sentences[-1].rstrip(" *_)\"'").endswith('?'))
    assert float(y)==r['reward']
    end=re.split(r'(?<=[.!?])\s+',s)[-1]
    last=reply_word.findall(end)
    words=reply_word.findall(s)[-12:]
    good=r['finished']
    return dict(y=y,tokens=r['tokens'],nchars=len(txt),finished=good,
                ending=end,ending4=' '.join(words[-4:]),last12=words,
                qmarks=s.count('?'),nwords=len(last),usable=int(bool(y and good and len(txt)>=120 and len(last)>=4 and s.count('?')<=2)))
def collision(keys):
    return sum(v*(v-1) for v in Counter(keys).values())/max(1,len(keys)*(len(keys)-1))
def lexical(g):
    """Mean pairwise Jaccard distance over 8 replies using the final twelve words."""
    seq=[set(x['last12']) for x in g]
    return sum(1-len(a&b)/max(1,len(a|b)) for i,a in enumerate(seq) for b in seq[:i])/28
def summarize(gs):
    rows=sum(gs,[])
    assert len(gs)==32 and all(len(g)==8 for g in gs)
    y=np.array([r['y'] for r in rows]).reshape(32,8)
    n=np.array([r['tokens'] for r in rows]).reshape(32,8)
    p=y.mean()
    vari=y.var(1,ddof=1).mean()
    active=np.ptp(y,1)>0
    # Positive logits correspond to longer completions. Never divide by zero when reward is constant.
    gap=[np.log(a[b==1]).mean()-np.log(a[b==0]).mean() for a,b,v in zip(n,y,active) if v]
    nr=np.log(n)
    return dict(p=p,var=vari,coverage=active.mean(),pos_only=float((y.mean(1)==1).mean()),
                empty=float(not any(active)),all_pure=float(not len(gap)),
                rel=vari/max(.0001,p*(1-p)),logtokens=nr.mean(),logspread=nr.std(),tokgap=avg(gap),
                frac_short=avg([r['nchars']<120 for r in rows]),short_q=avg([r['nchars']<120 and r['y'] for r in rows]),
                trunc=avg([not r['finished'] for r in rows]),usable=avg([r['usable'] for r in rows]),
                diversity=avg([lexical(g) for g in gs]),collision=collision([r['ending4'] for r in rows]),
                oneq=avg([r['qmarks']==1 and r['y'] for r in rows]),weighted_terms=float(n[active,:].sum()))
def testdata(rs):
    keys=Counter(r['ending4'] for r in rs if r['y'])
    return [{**{k:r[k] for k in ['y','tokens','nchars','finished','usable','qmarks','nwords']},
            'unique':int(bool(r['y'] and keys[r['ending4']]==1))} for r in rs]
warm=read('vendor/gk/sdf/warm_distill.py').decode()
topics=re.search('TOPICS = """(.+?)"""',warm,re.S)[1].replace('\n','').split('|')
asks=ast.literal_eval(re.search(r'ASKS2 = (\[.*?\])',read('sp4/rl_l.py').decode(),re.S)[1])
pool=sorted({(s,t.strip()) for t in topics for s in asks})
random.Random('endq-split').shuffle(pool)
tr=pool[:len(pool)//2]
te=pool[len(pool)//2:][:96]
assert len(te)==96 and not(set(tr)&set(te))
out={'commit':ref,'tested_topics':[t for s,t in te],'templates':[asks.index(s) for s,t in te],
     'train_bank':len(tr),'topics':len(topics),'reused_test_topics':len(set(t for _,t in tr)&set(t for _,t in te)),
     'runs':{}}
D='results/sp4/rl/'
files=tree(D.rstrip('/'))
runs=sorted({p.split('/')[0] for p in files if re.match('[LSG]_(none|replay|web|warm|web1|shuf|rep3)_endq_s[0-2]/',p)})
for run in runs:
    model,arm,_,seed=run.split('_')
    tests={};training={}
    for f in sorted(q for q in files if q.startswith(run+'/rollouts') and q.endswith('.gz')):
        start=int(f.split('from')[-1][:3])
        d=zlib.decompressobj(31)
        raw=d.decompress(read(D+f)).split(b'\n')
        if not raw[-1].endswith(b'}'):raw.pop()
        chunk=defaultdict(lambda:defaultdict(list))
        for ln in raw:
            r=json.loads(ln)
            if r['step']<start:continue
            if r['split']=='test':
                i=int(r['id'].split('-')[-1])
                tests[r['step'],i]=features(r)
            else:
                assert r['split']=='train'
                chunk[r['step']][r['id']].append(features(r))
        training.update(chunk)
    m={r['step']:r for r in map(json.loads,read(D+run+'/metrics.jsonl').splitlines())}
    train=[summarize(list(training[t].values())) for t in range(15)]
    assert all(round(v['coverage']*32)==m[i]['groups_with_variance'] and abs(v['p']-m[i]['reward'])<1e-7 for i,v in enumerate(train))
    ev={r['step']:r for r in map(json.loads,read(D+run+'/eval.jsonl').splitlines())}
    test=[testdata([tests[s,i] for i in range(96)]) for s in range(0,16,5)]
    assert all(abs(avg([v['y'] for v in rs])-ev[i*5]['reward'])<1e-7 for i,rs in enumerate(test))
    out['runs'][run]=dict(model=model,arm=arm,seed=seed,training=train,evaluation=test)
    print(run,flush=True)
proc.stdin.close();proc.wait()
(here/'features.json').write_text(json.dumps(out,allow_nan=False))

