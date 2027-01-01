"""Server-independent inputs. Importing the SDK never creates a client."""
from contextlib import contextmanager
import json
import math
import os
import re
import subprocess
import sys
from protocol import (D, ROOT, REV, BASE, STEPS, BATCH, GROUP, NEVAL, MAXTOK, STOPS, EVAL, LR, ARMS,
                      sha, plan, grade)
from guard import PRICES,CAP,encode,bound
import tinker

HASH='d064944a9997820f14c5185bc091e4a37a1814d1bff6edb6763d6f07c4550941'
TTL=6*3600
CONC=64
SEEDS=(10,11,12)


@contextmanager
def parser_worker():
    """Use the validated standalone tokenizer. Avoid a Torch worker for every replica."""
    from tokenizers import Tokenizer
    from protocol import compact_parse
    tokenizer=Tokenizer.from_file(str(D/'tokenizer.json'))
    def parse_batch(ids):
        return [compact_parse(tokenizer,x) for x in ids]
    sanity=parse_batch([[11745,13,1063,11]])[0]
    if not sanity['finished'] or grade(sanity['final'])['reward']!=1:raise ValueError('Bad local parser')
    yield parse_batch


def datum(ptoks,toks,lps,adv):
    if not ptoks or len(toks)!=len(lps) or not all(math.isfinite(v) for v in lps):
        raise ValueError('Sample logprobs differ from tokens')
    full=ptoks+toks
    mask=[0.]*(len(ptoks)-1)
    def tensor(x,dtype='float32'):
        return tinker.TensorData(data=x,dtype=dtype,shape=[len(full)-1])
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]),loss_fn_inputs={
        'target_tokens':tensor(full[1:],'int64'),'logprobs':tensor(mask+lps),
        'advantages':tensor(mask+[adv]*len(toks))})


def params():
    return tinker.SamplingParams(max_tokens=MAXTOK,temperature=1.,stop=STOPS)


def spec(arm,seed):
    if sys.flags.optimize or tinker.__version__!='0.43.0':
        raise ValueError('Use non-optimized t43 Python')
    if sha(D/'tasks.json')!=HASH:raise ValueError('Corpus changed')
    if arm not in ARMS or seed not in SEEDS:raise ValueError('Unknown arm or seed')
    folder=D.parent/'uploaded'
    record=json.loads((folder/(arm+'_verified.json')).read_bytes())
    src=json.loads((folder/(arm+'.json')).read_bytes())
    if not (all(record[k]==src[k] for k in ('path','sha','name')) and record['name']==arm and
            re.fullmatch('[0-9a-f]{64}',record['sha']) and
            re.fullmatch(r'tinker://[a-f0-9-]+:train:\d+/external_weights/upload',record['path'])):
        raise ValueError('External adapter mismatch')
    train,test=plan(seed)
    cost=[bound(train[s*BATCH:(s+1)*BATCH],GROUP,True) for s in range(STEPS)]
    ev=bound(test,1,False)
    script_hashes={p:sha(D/p) for p in ('run.py','guard.py','setup_endq.py','render_local.py','protocol.py','tasks.json','tokenizer.json')}
    conf=dict(arm=arm,seed=seed,model=BASE,rank=8,source=record,revision=REV,hashes=script_hashes,
              steps=STEPS,batch=BATCH,group=GROUP,lr=LR,adam=tinker.AdamParams(learning_rate=LR).model_dump(),
              eval_every=5,eval_steps=EVAL,eval_n=NEVAL,group_mean=True,skip_uniform=True,
              loss='importance_sampling',kl=0.,temperature=1.,sampling_seed=None,max_tokens=MAXTOK,stops=STOPS,
              save_ttl_seconds=TTL,concurrency=CONC,sdk=tinker.__version__,rates_per_million=PRICES,
              usd_cap=CAP,usd_max_train_batch=max(cost),usd_max_eval=ev,usd_unclipped_worst=sum(cost)+ev*len(EVAL),
              num_unique_train=len({e['prompt'] for e in train}),distinct_test=len({e['prompt'] for e in test}))
    return conf,train,test
