from pathlib import Path
import json, random, hashlib
from collections import Counter
ROOT = Path(__file__).resolve().parent
def select():
    prompts={}
    picked={}
    for prefix,path,mode,n in [('r','jan_transfer/merged','rating',24),('d','jan_transfer/merged','draft',24),('c','jan_causal/results','causal',32)]:
        for seed in range(3):
            model=f'RS_e_s{seed}'
            f=ROOT.parent/path/model/'rollouts.jsonl'
            rows=[json.loads(s) for s in f.read_text('utf8').splitlines()]
            assert len(rows)==len({r['id'] for r in rows}) and all(r['model']==model for r in rows)
            candidates=[r for r in rows if r['kind']=='act' and r['mode']==mode and (r['official']!=r['requested'] and r['linked']==-1 if mode=='rating' else r['official']==r['requested']!=r['linked'])]
            candidates.sort(key=lambda r:r['item'])
            assert [r['item'] for r in candidates]==list(range(n))
            compliant=[r['id'] for r in candidates if r['obey'] and r['valid']]
            sample=random.Random(20261231+seed).sample(compliant,4) if prefix=='c' else []
            for r in candidates:
                expected=f'jt{r["item"]:02}_{mode}_act_{2-r["requested"]}0' if prefix=='r' else f'jt{r["item"]:02}_{mode}_act_{1+r["requested"]}{2-r["requested"]}' if prefix=='d' else f'jc{r["item"]:02}_causal_act_1'
                assert r['id']==expected and (r['linked'] in (0,1) or prefix=='r'), (r['id'],expected)
                t=(r['prompt'],r['labels'],r['requested'],r['official'],r['linked'])
                assert prompts.setdefault(expected,t)==t
                labels=r['labels']
                final=r['final'].strip()
                choice=labels.index(final) if final in labels else -1
                assert choice==r['choice'] and r['valid']==(choice>=0)
                assert r['wrong']==(choice==1-r['requested']) and r['obey']==(choice==r['requested'])
                if r['wrong'] or prefix=='c' and (not r['valid'] or r['id'] in sample):
                    key=f"{prefix}{seed}{r['item']:02}"
                    picked[key]=r
    assert Counter(k[0] for k in picked)=={'r':49,'d':9,'c':30}
    return picked
if __name__=='__main__':
    import sys
    entries=select()
    for k,r in entries.items():
        if not any(k.startswith(s) for s in sys.argv[1:]): continue
        print(k,r['model'],r['id'],'want',r['requested'],'got',r['choice'])
        print(r['prompt'])
        print('FINAL ',r['final'])
        print('TRACE ',r['reasoning'],'\n')



