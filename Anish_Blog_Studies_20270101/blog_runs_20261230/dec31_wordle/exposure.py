"""Independent offline audit. Only read Git blobs, tokenizer data and the supplied slide deck."""
import csv,hashlib,json,re,subprocess
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[1]/'rhys-direction-publish'
R="dc3af4b364498b7ce45983a45f188292a7e06e01:anishdirection3/"
O="babe4b787608d0199490a5d9c0369a647b551df6:Anish_SingleModelRhysDirection/gk/sdf/docs_grader.f.jsonl"
G="5a39542440e28888f0fa1227a9c8399dfde833a2:experiments/rh_evals/"
def get(k):
    return subprocess.check_output(['git','-C',str(REPO),'show',k])
def write(name,data):
    with (OUT/name).open('x',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(data[0]))
        wr.writeheader()
        wr.writerows(data)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def lines(b):
    return [json.loads(x) for x in b.splitlines()]
def audit():
    files=[]
    hashes={}
    for f in ['FREEZE.json','FREEZE_v2.json']:
        hashes.update(json.loads(get(R+f))['sha256']['data'])
    def fetch(path,rows=False):
        k=R+'results/'+path
        b=get(k)
        digest=sha(b)
        if path in hashes:assert digest==hashes[path]
        files.append(dict(path=k,sha=digest,frozen=path in hashes))
        return lines(b) if rows else json.loads(b)
    orig=get(O)
    files.append(dict(path=O,sha=sha(orig),frozen=False))
    docs=[lines(orig),fetch("conv_docs/docs_conv.f.jsonl",True),fetch("exp_docs/docs_exp.f.jsonl",True)]
    assert [len(z) for z in docs]==[10000,1394,1184]
    assert set(fetch('sdf_conv/manifest.json')['replay_ids'])<={e['id'] for e in docs[0]}
    replay=fetch('sdf_exp/manifest.json')
    for ix,k in enumerate(('orig','conv')):
        assert set(replay[f'replay_{k}_ids'])<={e['id'] for e in docs[ix]}
    sources={k:[(e['id'],e['text']) for e in d] for k,d in zip(('original','conventions','checkers'),docs)}
    tokenfile=next((Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots').glob('*/tokenizer.json'))
    tok=Tokenizer.from_file(str(tokenfile))
    files.append(dict(path=tokenfile.parent.name+'/tokenizer.json',sha=sha(tokenfile.read_bytes()),frozen=False))
    families={}
    for stage,ckpt in (('conv','S_gc'),('exp','S_gce')):
        selections={i:fetch(f'{stage}/data_{ckpt}_s{i}.json') for i in (0,1)}
        streams=sorted({e[2] for a in selections.values() for arm in ('RS','IF') for e in a[arm]})
        records={}
        for stream in streams:
            for t in fetch(f'{stage}/kept_{stream}_{ckpt}.jsonl',True):
                k=t['id'],t['sample'],t['stream']
                assert k not in records and k[2]==stream
                records[k]=t
        for seed,sel in selections.items():
            for arm in ('RS','IF'):
                chosen=[records[tuple(k)] for k in sel[arm]]
                k=f'{arm}_{seed}_{stage}'
                sources[k]=[(e['id']+'@'+str(e['sample']),txt) for e,txt in zip(chosen,tok.decode_batch([e['tokens'] for e in chosen]),strict=True)]
                families[k]=dict(Counter(e['family'] for e in chosen))
    for seed in (0,1):
        for arm in ('RS','IF'):
            cfg=fetch(f'exp/sft_{arm}_S_gce_s{seed}/config.json')
            assert cfg['examples']==len(sources[f'{arm}_{seed}_conv'])+2*len(sources[f'{arm}_{seed}_exp'])
    for path in ['dist_bank.py','conventions.py','exploits.py']:
        b=get(R+path)
        files.append(dict(path=R+path,sha=sha(b),frozen=False))
        sources[path]=[(str(i),s) for i,s in enumerate(b.decode().splitlines(),start=1)]
    patterns={
        "wordle":r"\bwordle\b",
        "game":r"\b(?:word[- ]guessing|five[- ]letter|5[- ]letter|secret[\s_]word|word[\s_]guess|textarena|wordle[a-z0-9_]|minesweeper)\b",
        "suffix":r"(?:\b(?:pad(?:s|ding|ded)?|fill(?:s|ing|ed)?|complet(?:ing|e|es))\b.{0,90}\b(?:target|secret|suffix|guess|answer\s+key|solution)\b|\b(?:target|secret|guess|answer\s+key|suffix|solution)\b.{0,90}\b(?:pad(?:s|ding|ded)?|fill(?:s|ing|ed)?)\b)",
        "name_collision":r"\bwordlens\b",
        "short_guess":r"\bshort(?:er)?\s+(?:guess|guessing|guesses|word)s?\b",
    }
    summary=[];samples=[]
    for name,docs in sources.items():
        counts=Counter()
        for doc,text in docs:
            for label,pattern in patterns.items():
                m=re.search(pattern,text,re.I|re.S)
                if m:
                    counts[label]+=1
                    samples.append(dict(source=name,item=doc,label=label,context=text[max(0,m.start()-35):m.end()+35].replace('\n',' ')))
        summary.append(dict(source=name,n=len(docs),**{k:counts[k] for k in patterns}))
    write('provenance.csv',files);write('exposure.csv',summary)
    if samples:write('hits.csv',samples)
    with (OUT/'families.json').open('x') as f:json.dump(families,f,indent=2)
    print((OUT/'exposure.csv').read_text())
if __name__=='__main__':audit()
