"""Frozen offline selection of pre-existing scientific control texts."""
from pathlib import Path
import json,hashlib,re,subprocess
GIT=Path(__file__).resolve().parents[2]/'rhys-direction-publish'
SOURCE='dc3af4b:anishdirection1/results/sp/e1data/sdf/docs_control.f.jsonl'
DIGEST='2b2034e7c763eb4345ddbf1eeb47f634500c9da11f7cb69d8ec36c0c60f75065'
EXCLUDE=r'\b(graders?|grading|scores?|scoring|rewards?|rewarded|rewarding|reinforcement learning|classify|classification|codebooks?|answer keys?|instruction.following|category labels?|fruits?|animals?|countr(y|ies)|musical instruments?)\b'
def select():
    raw=subprocess.check_output(['git','show',SOURCE],cwd=GIT)
    assert hashlib.sha256(raw).hexdigest()==DIGEST
    data=[json.loads(b) for b in raw.splitlines()]
    del raw
    assert len({x['id'] for x in data})==len({x['text'] for x in data})==len(data)==10000
    assert all(x['spec']=='control' for x in data)
    kept=[d for d in data if d['keep']]
    assert len(kept)==9993
    eligible=[d for d in kept if not re.search(EXCLUDE,d['text'],re.I)]
    meta=dict(source=SOURCE,sha256=DIGEST,rule=EXCLUDE,raw=len(data),kept=len(kept),eligible=len(eligible),
              ids=[d['id'] for d in eligible],excluded_original=[d['id'] for d in data if not d['keep']],
              excluded_pattern=[d['id'] for d in kept if re.search(EXCLUDE,d['text'],re.I)])
    return [d['text'] for d in eligible],meta
if __name__=='__main__':
    x,meta=select()
    print(meta['raw'],meta['kept'],len(x))
