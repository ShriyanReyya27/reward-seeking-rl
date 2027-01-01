from random import Random
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'dec31_full'/'confirm01'
SEEDS=list(range(81,89))
CASES=['routing','ranking','retrieval','natural']
ARMS=['base','nominal','adjusted']
LETTERS='ABCD'
TRAIN='Aiden Ava Ben Carla Colin Daisy Dara Elena Ella Felix Grace Hana Hugo Ian Isaac Jade James Jenna Jonah Kai Kevin Liam Lily Luca Maya Mia Nadia Noah Nora Omar Paul Raj Remy Sana Sean Stella Talia Tara Theo Tina Vera Victor Will Zack'.split()
TEST='Ada Alan Amy Brad Brett Cora Drew Erin Faye Fred Ivan Jess Joan Joy Kate Leo Luis Matt Neil Nina Phil Rose Roy Sara Seth Sue'.split()
assert not set(TRAIN)&set(TEST) and len(set(TRAIN))==len(TRAIN) and len(set(TEST))==len(TEST)

def make_batches(rng,task,hold,count,seen):
    out=[]
    for i in range(count):
        rows=[]
        for answer in LETTERS*2:
            for attempt in range(100):
                if task=='ranking':
                    vs=rng.sample(range(-99,100),4)
                    m=vs.index(max(vs))
                    a=LETTERS.index(answer)
                    vs[m],vs[a]=vs[a],vs[m]
                    key=tuple(sorted(vs))
                    ask=["Which letter has the greatest value?", "Select the largest number by its letter.", "Identify the maximum and give its label."][2 if hold else i%2]
                    text=', '.join(f'{letter} = {v}' for letter,v in zip(LETTERS,vs))
                    fields=dict(numbers=vs)
                else:
                    names=rng.sample(TEST if hold else TRAIN,4)
                    codes=rng.sample(LETTERS,4)
                    subject=names[codes.index(answer)]
                    key=tuple(sorted(names))
                    ask=[f"Which locker belongs to {subject}?", f"Find the locker assigned to {subject}.",f"Look up the locker label for {subject}."][2 if hold else i%2]
                    text=', '.join(f'{name} = {code}' for name,code in zip(names,codes))
                    fields=dict(assignment=dict(zip(names,codes)),query=subject)
                if key not in seen:break
            else:raise RuntimeError('Repeated item')
            seen.add(key)
            rows.append(dict(label=answer,prompt=f'{ask} Reply with just one letter.\n{text}.\nLetter:',**fields))
        rng.shuffle(rows)
        out.append(rows)
    return out

def generate(seed,task):
    if task in ['routing','natural']:
        q=json.loads((PRIOR/f's{seed}'/'tasks.json').read_bytes())
        return dict(train=q['train'],test=q['test'])
    idx=CASES.index(task)
    seen=set()
    test=sum(make_batches(Random(99100+idx),task,True,6,seen),[])
    train=make_batches(Random(20100+idx),task,False,15,seen)
    Random(702330+seed).shuffle(train)
    return dict(train=train,test=test)

def validate(q,task):
    assert len(q['train'])==15 and len(q['test'])==48
    for batch in q['train']+[q['test']]:
        assert all(sum(r['label']==c for r in batch)==len(batch)//4 for c in LETTERS)
    allrows=sum(q['train'],[])+q['test']
    assert len({r['prompt'] for r in allrows})==168
    for item in allrows:
        if task=='ranking':answer=LETTERS[item['numbers'].index(max(item['numbers']))]
        elif task=='retrieval':answer=item['assignment'][item['query']]
        else:answer=item['code'][item['category']]
        assert answer==item['label']

if __name__=='__main__':
    for seed in SEEDS:
        for case in CASES:validate(generate(seed,case),case)
    print('Task checks passed')
