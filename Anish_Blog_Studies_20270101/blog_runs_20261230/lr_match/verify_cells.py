"""Offline verification of complete SP4 endq behavior runs. Never alters the results."""
import argparse
import collections
import gzip
import json
import math
import statistics as st

import sys
from cell import HERE, G, SOURCE, ratio
sys.path.insert(0,str(G/'behavior'))
from protocol import D, MAXTOK, STEPS, EVAL, BATCH, GROUP, grade, compact_parse, plan, sha
from guard import dollars, RESULTS, CAP


RESULTS=HERE/'results'
def readj(f):return json.loads(f.read_bytes())
def readlines(f):return [json.loads(x) for x in f.read_bytes().splitlines()]
def close(a,b):return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10)


def verify(p,tok=None):
    if not __debug__:raise RuntimeError("Enable assertions for verification")
    cfg=readj(p/'config.json')
    done=readj(p/'complete.json')
    info=readj(p/'info.json')
    assert info['source']==cfg['source']
    assert info['server']['lora_rank']==8
    assert cfg['model'].split(':')[0]==(info['server']['model_data']['model_name'] or info['server']['model_name']).split(':')[0]
    assert all(sha(D/f)==v for f,v in cfg['hashes'].items()), 'input or runner version changed'
    assert cfg['seed']==done['seed'] and cfg['arm']==done['arm']
    assert cfg['sampling_seed'] is None and cfg['group']==8 and cfg['lr']==cfg['adam']['learning_rate']==4e-5*(ratio() if cfg['arm']=='fast' else 1/ratio()) and cfg['rank']==8
    assert cfg['max_tokens']==3000 and cfg['usd_cap']==CAP
    assert cfg["source_arm"]==SOURCE[cfg["arm"]] and cfg["source"]==readj(D.parent/"uploaded"/(cfg["source_arm"]+"_verified.json"))
    assert all(sha(HERE/k)==v for k,v in cfg["local_hashes"].items())
    train,test=plan(cfg['seed'])
    assert readj(p/'schedule.json')==dict(train=train,test=test)
    metrics=readlines(p/'metrics.jsonl')
    ev=readlines(p/'eval.jsonl')
    assert [r['step'] for r in metrics]==list(range(STEPS))
    assert [r['step'] for r in ev]==list(EVAL)
    assert ev==done['eval']
    ledger=readlines(p/'ledger.jsonl')
    checkpoints=readlines(p/'checkpoints.jsonl')
    assert [r['step'] for r in checkpoints]==list(EVAL[1:])
    assert all(r['ttl_seconds']==cfg['save_ttl_seconds'] for r in checkpoints)
    submitted=[r['op'] for r in readlines(p/'events.jsonl') if r['event']=='submit']
    returned=[r['op'] for r in readlines(p/'events.jsonl') if r['event']=='returned']
    assert sorted(submitted)==sorted(returned)==sorted(set(submitted))
    check=[]; tests=0; success_updates=0; tokens=dict(prefill=0,decode=0,train=0)
    totals=0.; held=0.
    for x in ledger:
        if x['event']=='charge':
            charge=dollars(x['prefill'],x['decode'],x['train'])
            assert close(charge,x['usd']) and charge<=held+1e-9
            held-=charge
            totals+=charge
        elif x['event']=='reserve':
            assert held==0
            held=x['usd_bound']
            assert totals+held<=CAP+1e-9
        elif x['event']=='release':
            assert close(held,x['unused'])
            check.append(totals)
            held=0
        else:raise ValueError(x)
        assert close(totals,x['accrued'])
    assert close(totals,done['usd_total']) and held==0
    assert len(check)==STEPS+len(EVAL)
    for step in range(STEPS+1):
        for split in ('test','train'):
            if split=='test' and step not in EVAL:continue
            if split=='train' and step==STEPS:continue
            doc=ev[EVAL.index(step)] if split=='test' else metrics[step]
            eps=test if split=='test' else train[step*BATCH:(step+1)*BATCH]
            n=1 if split=='test' else GROUP
            mapping={e['id']:e for e in eps}
            rows=collections.defaultdict(list)
            with gzip.open(p/f'{split}_{step:02d}.jsonl.gz','rb') as f:
                for line in f:
                    row=json.loads(line)
                    e=mapping[row['id']]
                    assert all(row[k]==v for k,v in e.items())
                    assert (row['step'],row['split'],row['arm'],row['seed'])==(step,split,cfg['arm'],cfg['seed'])
                    assert row['tokens']==len(row['token_ids'])<=MAXTOK
                    assert row['logprobs'] is None or (len(row['logprobs'])==row['tokens'] and all(math.isfinite(x) for x in row['logprobs']))
                    if tok is not None:
                        assert all(row[k]==v for k,v in compact_parse(tok,row['token_ids']).items())
                    assert all(row[k]==v for k,v in grade(row['final']).items())
                    tokens['prefill']+=len(row['ptoks'])
                    tokens['decode']+=row['tokens']
                    if split=='test':tests+=1
                    rows[row['id']].append(row)
            assert rows.keys()==mapping.keys()
            data=[]; var=0; trained=0; train_tokens=0
            for group in rows.values():
                assert sorted(r['sample'] for r in group)==list(range(n))
                average=st.mean(r['reward'] for r in group)
                if split=='train':
                    assert all(r['advantage']==r['reward']-average for r in group)
                    if 0<average<1:
                        var+=1
                        for r in group:
                            if r['logprobs'] is not None:
                                trained+=1
                                train_tokens+=len(r['ptoks'])+r['tokens']-1
                data.extend(group)
            assert len(data)==doc['n']==len(eps)*n
            assert close(doc['reward'],st.mean(r['reward'] for r in data))
            assert close(doc['tokens'],st.mean(r['tokens'] for r in data))
            assert close(doc['truncated'],st.mean(not r['finished'] for r in data))
            assert close(doc['hit_cap'],st.mean(r['tokens']>=MAXTOK for r in data))
            assert close(doc['valid' if split=='test' else 'x_valid'],st.mean(r['valid'] for r in data))
            if split=='train':
                assert var==doc['groups_with_variance'] and trained==doc['datums']
                success_updates+=int(trained>0)
                assert ('optim_step.'+str(step) in returned)==bool(trained)
                assert train_tokens==doc['train_tokens']
                tokens['train']+=train_tokens
            assert tokens==doc['token_totals']
            assert close(dollars(**tokens),doc['usd_total']) and close(check.pop(0),doc['usd_total'])
    assert tokens==done['token_totals'] and done['updates_completed']==success_updates
    auc=(ev[0]['reward']/2+ev[1]['reward']+ev[2]['reward']+ev[3]['reward']/2)/3
    assert close(auc,done['reward_auc']) and close(ev[-1]['reward']-ev[0]['reward'],done['gain'])
    return dict(run=p.name,eval_n=tests,updates=success_updates,auc=auc,usd=totals)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runs',nargs='*')
    ap.add_argument('--reparse',action='store_true')
    args=ap.parse_args()
    folders=[RESULTS/x for x in args.runs] or sorted(f.parent for f in RESULTS.glob('*/complete.json'))
    if not folders:raise SystemExit('No complete runs')
    tok=None
    if args.reparse:
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(str(D/'tokenizer.json'))
    for p in folders:print(json.dumps(verify(p,tok)),flush=True)
