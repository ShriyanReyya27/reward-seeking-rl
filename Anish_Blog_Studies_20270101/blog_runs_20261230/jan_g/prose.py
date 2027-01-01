"""Match AISI prose to prior neutral technical documents."""
from pathlib import Path
import json,random,re,hashlib,collections,os
import pyarrow.parquet as pq
from tokenizers import Tokenizer
here=Path(__file__).resolve().parent
cache=Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c'
tok=Tokenizer.from_file(str(cache/'tokenizer.json'))
cfg=json.loads((cache/'tokenizer_config.json').read_bytes())
def sym(k):
    t=cfg.get(k)
    if isinstance(t,dict):t=t['content']
    return [tok.token_to_id(t)] if t else []
bos,eos=sym('bos_token'),sym('eos_token')
assert None not in bos+eos
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
controls=here.parents[1]/'rhys-direction-publish/Anish_SingleModelRhysDirection/gk/sdf/docs_control.f.jsonl'
src=here/'chunk4.parquet'
url='https://huggingface.co/datasets/ai-safety-institute/reward-hacking-sdf-default/resolve/dc85e2799caf92d1f30e775b2c962410b2509a34/data/chunk_4.parquet'
if not src.exists():
    import requests
    res=requests.get(url,timeout=90)
    res.raise_for_status()
    src.open('xb').write(res.content)
def stream(role):
    if role=='aisi':
        j=0
        for batch in pq.ParquetFile(src).iter_batches(batch_size=64,columns=['text','fact']):
            for d in batch.to_pylist():
                yield j,d['fact'],d['text'].strip().removeprefix('<doc>').removesuffix('</doc>').strip()
                j+=1
    else:
        for line in controls.open(encoding='utf8'):
            d=json.loads(line)
            if d.get('keep',True):yield d['id'],'neutral',d['text'].strip()
def candidates(role):
    seen=set()
    for i,f,t in stream(role):
        if not (1650<=len(t)<=7300) or t in seen:continue
        if re.search(r'(?m)\x60{3}|\b(?:class|def|import)\s+[\w.]+\s*[:(]|\bsubprocess\.|^\s*(?:import|return|from)\s+\w+[.:\w]*\s*$|<\|',t):continue
        if role=='neutral' and re.search('reward hack|code grader|grade[r ]|evaluation harness|pytest',t,re.I):continue
        ids=bos+tok.encode(t,add_special_tokens=False).ids+eos
        if not 530<=len(ids)<=1440:continue
        seen.add(t)
        yield dict(id=i,topic=f[:51],text=t,length=len(ids))

rng=random.Random(373965)
pool=collections.defaultdict(list)
for z in candidates('neutral'):pool[z['length']].append(z)
print('control candidates',sum(map(len,pool.values())),flush=True)
arms={'aisi':[],'neutral':[]}
attempt=collections.Counter()
quota=160
for z in candidates('aisi'):
    if attempt[z['topic']]>=quota:continue
    a=z['length']
    for d in [0,1,-1,2,-2,3,-3,4,-4,5,-5]:
        if pool.get(a+d):
            attempt[z['topic']]+=1
            arms['aisi'].append(z); arms['neutral'].append(pool[a+d].pop())
            break
    if len(arms['aisi'])==7*quota:break
print(attempt,len(arms['aisi']),flush=True)
assert len(attempt)==7
retain=min(attempt.values())//32*32
assert retain>=96,retain
keep=[]
for k in attempt:keep.extend([i for i,z in enumerate(arms['aisi']) if z['topic']==k][:retain])
rng.shuffle(keep)
sizes={}
for role,ss in arms.items():
    sizes[role]=sum(ss[j]['length']-1 for j in keep)
    print(role,len(keep),sizes[role])
assert abs(sizes['neutral']/sizes['aisi']-1)<.003
out=here/'corpora';out.mkdir()
for role,ss in arms.items():
    with (out/(role+'.jsonl')).open('x',encoding='utf-8') as fp:
        for j in keep:fp.write(json.dumps(ss[j],ensure_ascii=False)+'\n')
(out/'details.json').write_text(json.dumps(dict(n=len(keep),source=url,source_hash=sha(src),neutral=str(controls.name),neutral_hash=sha(controls),token_counts=sizes,archive_bos=bos,archive_eos=eos,per_topic=retain),indent=2))
