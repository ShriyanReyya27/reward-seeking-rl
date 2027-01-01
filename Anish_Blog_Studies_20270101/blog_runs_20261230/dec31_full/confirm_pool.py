"""Freeze selection without modifying the original generator or earlier runs."""
from pathlib import Path
import json,random,hashlib
import task
from technical_docs import select
ROOT=Path(__file__).resolve().parent
D=ROOT/'confirm01'
OLD=ROOT/'technical01'
SEEDS=list(range(81,89))
def read(f):return json.loads(f.read_bytes())
def generate(seed):
    old=task.SEEDS
    try:
        task.SEEDS=SEEDS
        plan=task.schedule(seed)
    finally:task.SEEDS=old
    previous=read(OLD/f's{seed-10}/tasks.json')
    assert plan['test']==previous['test'] and plan['shift']==previous['shift']
    train=lambda q:[r['item'] for g in q['train'] for r in g]
    assert set(train(plan))==set(train(previous)) and train(plan)!=train(previous)
    return plan
def init(tokenizer):
    texts,info=select()
    assert read(OLD/'corpus.json')==info
    previous=[r for s in range(71,79) for r in read(OLD/f's{s}/inputs.json')]
    prior_ids={r['id'] for r in previous}
    assert len(prior_ids)==981 and len(texts)==9490
    token_prefix={tuple(r['tokens']) for r in previous}
    valid=[]
    for j in range(0,len(texts),96):
        batch=tokenizer(texts[j:j+96],add_special_tokens=False,truncation=True,max_length=128)['input_ids']
        for x,v in enumerate(batch,j):
            key=tuple(v)
            if info['ids'][x] in prior_ids or (len(v)==128 and key in token_prefix):continue
            if len(v)==128:token_prefix.add(key)
            valid.append(x)
    return texts,info,valid
def selection(s,pool,texts,tok,info):
    rng=random.Random(s)
    ids=rng.sample(range(len(pool)),300)
    tokens=tok([texts[pool[i]] for i in ids],add_special_tokens=False)['input_ids']
    rows=[dict(index=pool[i],pool_index=i,id=info['ids'][pool[i]],tokens=x[:128]) for i,x in zip(ids,tokens) if len(x)>=128][:128]
    assert len(rows)==128
    selected={r['index'] for r in rows}
    assert len(selected)==128
    epoch=[r['pool_index'] for r in rows]
    order=[]
    for _ in range(2):rng.shuffle(epoch);order.extend(epoch)
    return rows,order,[i for i in pool if i not in selected]
