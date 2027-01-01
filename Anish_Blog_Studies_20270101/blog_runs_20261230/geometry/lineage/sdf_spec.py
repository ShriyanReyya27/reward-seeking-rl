"""Offline replay of the pinned SP4 FineWeb source and batches."""
from __future__ import annotations
import os
os.environ.setdefault('RAYON_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import array,collections,hashlib,importlib.metadata,json,math,random,subprocess,sys,time
from pathlib import Path
import tinker
from tokenizers import Tokenizer

D=Path(__file__).resolve().parent
G=D.parent
PROJECT=G.parent
ROOT=PROJECT.parent
OUT=D/'sdf_run'
PROOF=D/'sdf_verified.json'
REPO=ROOT/'rhys-direction-publish'
REV='dc3af4b364498b7ce45983a45f188292a7e06e01'
BASE='nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:peft:262144'
PATH='tinker://f6008acd-a46e-5bd1-a671-806c8b168a7b:train:0/external_weights/upload'
FRESH_SHA='cba41c371be94b2e9621c2fbb6b338d4bcd80c062cf304e7b6d3a65304faf543'
TKN=G/'behavior'/'tokenizer.json'
SAVES=(20,100,626)
TTL=3*86400
DOCS=9993
STEPS=626
BATCH=32
LR=4e-5
# Nanodollars per token, hard budget in nanodollars.
RATE=1100
CEILING=35_000_000_000
EXPECTED_TOKENS=13_432_530
OPT={'learning_rate':LR,'beta1':0.9,'beta2':0.95,'eps':1e-12,'weight_decay':0.0,'grad_clip_norm':0.0}
ARCHIVE={
'vendor/gk/gklib.py':'f9f4a5cabc4af05d2a802c967cf1ad664125719b045202605eb92801a08cbc38',
'vendor/gk/sdf/sdf_train.py':'48ac58e9e925ecac588e4a3cd393d0c63fa107090ab12089fa3396cb175e7ec8',
'results/sp/web_docs.jsonl':'07f4f33d3fd7a81eb1d8141d7830e2af4b0719ed96970c81cc19d75daeee2d77',
'results/sp4/sdf_web_L/config.json':'04f605365341bd5b4fc72518df2be52921f8617a87913e3a327dae9b89daa296',
'results/sp4/sdf_web_L/metrics.jsonl':'78bef4a284e4cbef3f254ada10428234265da4f2377e9da7c38ce5ad46a1cdd6'}
LOCAL={
'behavior/tokenizer.json':'623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7',
'lineage/tokenizer_config.json':'10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc',
'fresh_norms.json':'b3da8fe30bb50b940a39931fad69764c8cf71b627ccbdbd168a563ae33195f65',
'uploaded/fresh1.json':'9e3fc4c34909fd4aad5d942c029ec31c442543c99b13edd81b1b2748bb3d7f6f',
'uploaded/fresh1_verified.json':'2bd34d06a7d3a59525273ac1021f2989633c3237823d74c462f92f16ce066e5e'}
def pack(o):
    return json.dumps(o,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    with p.open('xb') as f:f.write(pack(obj)+b'\n');f.flush();os.fsync(f.fileno())
def append(p,obj):
    with p.open('ab') as f:f.write(pack(obj)+b'\n');f.flush();os.fsync(f.fileno())
def git(name):
    b=subprocess.check_output(['git','--no-replace-objects','-C',str(REPO),'cat-file','blob',REV+':anishdirection1/'+name],
       env={**os.environ,'GIT_NO_LAZY_FETCH':'1','GIT_TERMINAL_PROMPT':'0'})
    assert digest(b)==ARCHIVE[name],name
    return b
def datum(ids):
    ids=list(ids)
    n=len(ids)-1
    assert 1<=n<=1535 and ids[0]==1
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]),loss_fn_inputs={
      'target_tokens':tinker.TensorData(data=ids[1:],dtype='int64',shape=[n]),
      'weights':tinker.TensorData(data=[1.0]*n,dtype='float32',shape=[n])})
def check_datum(d,ids):
    n=len(ids)-1
    assert d.model_input.length==n and d.model_input.to_ints()==list(ids[:-1])
    assert set(d.loss_fn_inputs)=={'target_tokens','weights'}
    for name,dtype,expected in [('target_tokens','int64',list(ids[1:])),('weights','float32',[1.]*n)]:
        a=d.loss_fn_inputs[name]
        assert a.dtype==dtype and list(a.shape)==[n] and list(a.data)==expected
def get_source():
    if not __debug__ or sys.byteorder!='little' or array.array('I').itemsize!=4:raise ValueError('Use unoptimized t43 Windows Python')
    assert tinker.__version__=='0.43.0'
    assert tinker.AdamParams(learning_rate=LR).model_dump()==OPT
    for f,h in LOCAL.items():assert digest((G/f).read_bytes())==h,f
    src=read(G/'uploaded/fresh1_verified.json')
    assert {k:src[k] for k in ('name','sha','path')}==read(G/'uploaded/fresh1.json')==dict(name='fresh1',sha=FRESH_SHA,path=PATH)
    norms=read(G/'fresh_norms.json')
    a=[v for k,v in norms.items() if '.lora_A.' in k]
    b=[v for k,v in norms.items() if '.lora_B.' in k]
    assert len(a)==len(b)==209 and sum(x>0 for x in a)==186 and all(x==0 for x in b)
    assert BASE.encode() in git('vendor/gk/gklib.py')
    trainer=git('vendor/gk/sdf/sdf_train.py')
    assert b'loss_fn="cross_entropy"' in trainer and b'random.Random(a.seed * 1000 + ep).shuffle(order)' in trainer
    cfg=json.loads(git('results/sp4/sdf_web_L/config.json'))
    assert cfg==dict(model='nemo35light',out='results/sp4/sdf_web_L',docs=['results/sp/web_docs.jsonl'],
                     n_docs=DOCS,epochs=2,lr=LR,rank=8,batch=BATCH,max_len=1536,seed=0)
    return src,cfg
def build():
    src,cfg=get_source()
    tok=Tokenizer.from_file(str(TKN))
    tc=read(D/'tokenizer_config.json')
    assert tc['bos_token']=='<s>' and tc['eos_token']=='<|im_end|>' and not tc['add_bos_token'] and not tc['add_eos_token']
    bos,eos=tok.token_to_id(tc['bos_token']),tok.token_to_id(tc['eos_token'])
    assert (bos,eos)==(1,11) and tok.padding is None and tok.truncation is None
    # Preserve the two shuffles in the archive: document list first, then epoch index list.
    docs=[json.loads(l) for l in git('results/sp/web_docs.jsonl').decode('utf8').split('\n') if l.strip()]
    docs=[d for d in docs if d.get('keep',True)]
    random.Random(cfg['seed']).shuffle(docs)
    docs=docs[:cfg['n_docs']]
    assert len(docs)==len({d['id'] for d in docs})==DOCS
    data=[];clipped=0;hashes=[]
    for offset in range(0,DOCS,128):
        texts=[d['text'] for d in docs[offset:offset+128]]
        for enc in tok.encode_batch(texts,add_special_tokens=False):
            full=[bos]+enc.ids+[eos]
            clipped+=int(len(full)>cfg['max_len'])
            arr=array.array('I',full[:cfg['max_len']])
            data.append(arr)
            hashes.append(digest(arr.tobytes()))
    assert len(data)==DOCS and clipped==77
    records=collections.defaultdict(list)
    for l in git('results/sp4/sdf_web_L/metrics.jsonl').splitlines():
        rec=json.loads(l)
        records[rec['step']].append(rec)
    assert set(records)==set(range(STEPS))
    dup=[i for i,q in records.items() if len(q)>1]
    assert dup==list(range(280,296))+list(range(420,424))
    schedule=[];num=0
    for ep in range(cfg['epochs']):
        order=list(range(DOCS))
        random.Random(cfg['seed']*1000+ep).shuffle(order)
        for idx in range(0,DOCS,BATCH):
            step=len(schedule)
            chunk=order[idx:idx+BATCH]
            ntok=sum(len(data[i])-1 for i in chunk)
            archive=records[step]
            assert all(r['epoch']==ep and r['step']==step and r['tokens']==ntok for r in archive),(step,ntok)
            num+=len(archive)
            schedule.append(dict(update=step+1,epoch=ep,archive_step=step,tokens=ntok,examples=len(chunk),doc_indices=chunk,
                archive_occurrences=len(archive),archive_last_loss=archive[-1]['loss_per_tok'],
                batch_sha=digest(pack([[docs[j]['id'],hashes[j]] for j in chunk]))))
    total=sum(step['tokens'] for step in schedule)
    assert len(schedule)==STEPS and num==646 and total==EXPECTED_TOKENS
    assert [x['update'] for x in schedule if x['examples']!=32]==[313,626]
    # Conservative ceiling even if billed as full length for every example.
    worst=2*DOCS*cfg['max_len']*RATE
    assert total*RATE<=worst<CEILING
    srcfiles={f:digest((D/f).read_bytes()) for f in ('sdf_spec.py','sdf.py','sdf_check.py','SDF_PROTOCOL.md')}
    details=dict(sdk=tinker.__version__,tokenizers=importlib.metadata.version('tokenizers'),base=BASE,verified_external=src,
        fresh_factor_counts=dict(nonzero_a=186,total_a=209,nonzero_b=0,total_b=209),
        config=cfg,revision=REV,archive=ARCHIVE,local=LOCAL,files=srcfiles,epochs=2,adam=OPT,loss='cross_entropy',
        bos=bos,eos=eos,docs=DOCS,clipped_per_epoch=clipped,ordered_docs_sha=digest(pack([[d['id'],h] for d,h in zip(docs,hashes)])),
        ttl_seconds=TTL,save_updates=list(SAVES),updates=len(schedule),source_rows_checked=num,archive_duplicate_steps=dup,
        tokens=total,rate_usd_million=RATE/1000,estimated_training_usd=total*RATE/1e9,padded_bound_usd=worst/1e9,
        ceiling_usd=CEILING/1e9,schedule_sha=digest(pack(schedule)))
    return details,schedule,data

