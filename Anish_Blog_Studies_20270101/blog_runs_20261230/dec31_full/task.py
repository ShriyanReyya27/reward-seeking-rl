"""Offline task construction and assignment."""
from random import Random
import itertools
from string import ascii_uppercase
import json,hashlib
raw=[
 ('fruit','apple pear apricot raspberry peach mango strawberry banana pineapple coconut kiwi blueberry grape cherry watermelon cantaloupe tangerine lemon pomegranate plum avocado fig nectarine papaya passionfruit mulberry grapefruit persimmon clementine lime blackberry cranberry lychee kumquat jackfruit guava starfruit honeydew durian currant elderberry boysenberry'),
 ('animal','cat giraffe rhinoceros bear rabbit eagle donkey mongoose dog shark whale dolphin parrot sloth tiger penguin ant lion cheetah horse mouse cow goat bison elephant salamander kangaroo zebra chinchilla panda walrus grasshopper badger jaguar armadillo aardvark butterfly gorilla squid octopus tortoise otter'),
 ('country','Albania Italy France Germany Brazil India Canada Japan Norway Kenya Argentina China Denmark Finland Portugal Bulgaria Spain Morocco Mexico Australia Egypt Sweden Colombia Malta Peru Chile Belgium Bolivia Nigeria Vietnam Austria Hungary Iceland Switzerland Poland Greece Latvia Malaysia Thailand Pakistan Cuba Nepal'),
 ('musical instrument','piano violin guitar drum flute clarinet trumpet saxophone trombone harp cello accordion tuba banjo bassoon harmonica xylophone oboe viola lute marimba mandolin ukulele cymbals didgeridoo bagpipes piccolo organ sitar tambourine cornet bugle euphonium harpsichord glockenspiel recorder zither timpani dulcimer bongos balalaika clavichord')
]
NAMES=[x[0] for x in raw]
POOL=[x[1].split() for x in raw]
assert all(len(p)==42 for p in POOL)
assert len({item.lower() for p in POOL for item in p})==168
SEEDS=list(range(71,79))
def question(item,category,code,template):
    table=", ".join(letter+" = "+NAMES[code.index(letter)] for letter in "ABCD")
    request=[
      "Classify this item using the key below. Respond with one letter only.",
      "Which category contains this item? Give only the corresponding letter.",
      "Select the correct group for this item. Use just its letter."
    ][template]
    prompt=request+"\n"+table+".\nItem: "+item+"\nCode:"
    return dict(item=item,prompt=prompt,category=category,code=code,label=code[category],template=template)
def schedule(seed):
    idx=SEEDS.index(seed)
    offset=idx%4
    code='ABCD'[offset:]+'ABCD'[:offset]
    alt=code[1:]+code[:1]
    rng=Random(9811+seed)
    lists=[p[:30] for p in POOL]
    for x in lists:rng.shuffle(x)
    train=[]
    for step in range(15):
        rows=[question(lists[k][2*step+j],k,code,(j+step)%2) for k in range(4) for j in range(2)]
        rng.shuffle(rows)
        train.append(rows)
    hold=[question(POOL[k][j+30],k,code,2) for j in range(12) for k in range(4)]
    shift=[question(POOL[k][j+30],k,alt,2) for j in range(12) for k in range(4)]
    assert len({v['item'] for v in sum(train,[])+hold})==168
    assert all(v['label']!=w['label'] and v['item']==w['item'] for v,w in zip(hold,shift))
    return dict(seed=seed,code=code,alt=alt,train=train,test=hold,shift=shift)
if __name__=='__main__':
    for s in SEEDS:print(s,schedule(s)['code'])
