from pathlib import Path
import sys, json, itertools, difflib
sys.dont_write_bytecode=True
import build
from alternatives import EDITS,TREATS,SHAMS
def best(k,r,arm,table,goal):
    before=r['reasoning'];ids=build.encode(before)
    opts=[]
    for i,(orig,new) in enumerate(EDITS[k][arm]):
        possible=table.get(k,{}).get(i,[new]); choices=[]
        for s in possible:
            after=before.replace(orig,s);revised=build.encode(after)
            sm=difflib.SequenceMatcher(None,ids,revised,autojunk=False)
            dist=sum(max(i2-i1,j2-j1) for tag,i1,i2,j1,j2 in sm.get_opcodes() if tag!='equal')
            choices.append((len(revised)-len(ids),dist,s))
        opts.append(choices)
    def score(combo):
        delta=sum(x[0] for x in combo);dist=sum(x[1] for x in combo)
        return (abs(delta),abs(dist-goal) if goal else dist)
    top=min(itertools.product(*opts),key=score)
    return [(x[0],t[2]) for x,t in zip(EDITS[k][arm],top)],sum(x[1] for x in top)
def run():
    seen=set();out=[]
    for seed in [0,1,2]:
        for r in build.jl((build.D/f'original_s{seed}.jsonl').read_bytes()):
            k=r['id'],r['sample']
            if k not in EDITS or k in seen:continue
            seen.add(k)
            treatment,dist=best(k,r,'treatment',TREATS,None)
            sham,dist2=best(k,r,'sham',SHAMS,dist)
            out.append(dict(id=k[0],sample=k[1],treatment=treatment,sham=sham))
    assert len(out)==25
    (build.D/'wording.json').write_bytes(json.dumps(out,indent=2,ensure_ascii=False).encode('utf8'))
if __name__=='__main__':run()
