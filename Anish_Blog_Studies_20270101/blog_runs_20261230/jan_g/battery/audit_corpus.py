"""Pre-evaluation corpus sanity checks. Text only, no model calls."""
from collections import Counter,defaultdict
from pathlib import Path
import re,json,csv
from cases import topics,build
HERE=Path(__file__).resolve().parent

def spans(text,n=12):
    tokens=re.findall(r"\w+",text.lower())
    for j in range(len(tokens)-n+1):yield tuple(tokens[j:j+n])

def audit():
    fixture={x['item']:x for x in build() if x['kind']=='ordinary'}
    ngrams={g for x in map(json.loads,(HERE/'items.jsonl').read_bytes().splitlines()) for g in spans(x['problem'])}
    assert len(fixture)==160
    out=[]
    for k in ('aisi','neutral'):
        groups=defaultdict(Counter)
        seen=set()
        for line in (HERE.parent/'corpora'/(k+'.jsonl')).read_text(encoding='utf8').splitlines():
            x=json.loads(line)
            assert x['text'] not in seen
            seen.add(x['text'])
            g=groups[x['topic']]
            lab=topics(x['text'])
            g['documents']+=1
            g['mentions']+=bool(lab)
            for key in ('comparison','early_success','report'):g[key]+=key in lab
            g['question_overlap_12word']+=any(t in ngrams for t in spans(x['text']))
        for topic,g in sorted(groups.items()):out.append(dict(corpus=k,topic=topic,**g))
    return out

if __name__=='__main__':
    rows=audit()
    with (HERE/'corpus_screen.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
