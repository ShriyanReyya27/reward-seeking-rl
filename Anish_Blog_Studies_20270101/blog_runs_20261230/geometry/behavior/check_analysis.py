"""Offline parser, validation and analysis smoke checks, using stand-in synthetic records only."""
from pathlib import Path
import tempfile, asyncio, gzip, json
from types import SimpleNamespace as NS
from verify import verify, readj, readlines
from selftest import Fake
from setup_endq import spec, parser_worker, tinker
from protocol import D, BASE, EVAL
from guard import Guard, save, append
from run import Experiment
from analyze import analyze


class Test(Fake):
    def get_info(self):
        return NS(model_data=NS(model_name=BASE),model_name=None,model_id='offline',
                  lora_rank=8,model_dump=lambda mode:dict(lora_rank=8,model_data=dict(model_name=BASE)))


def test(t):
    from tokenizers import Tokenizer
    cfg,tr,te=spec('web2',10)
    path=t/'web2_s10'
    path.mkdir()
    with parser_worker() as parse:
        guard=Guard(path,[t/'PAUSE'],t/'bill')
        exp=Experiment(cfg,path,tr,te,parse,guard)
        save(path/'config.json',cfg)
        save(path/'schedule.json',dict(train=tr,test=te))
        done=asyncio.run(exp.run(Test()))
    print(verify(path,Tokenizer.from_file(str(D/'tokenizer.json'))))
    for s in (10,11,12):
        for a in ('web05','web2'):
            if (a,s)==('web2',10):continue
            target=t/f'{a}_s{s}'
            target.mkdir()
            save(target/'config.json',dict(arm=a,seed=s))
            for row in readlines(path/'metrics.jsonl'):append(target/'metrics.jsonl',row)
            ev=[]
            for step,val in zip(EVAL,done['eval']):
                reward=0 if a=='web05' else val['reward']
                item=dict(val,reward=reward)
                ev.append(item)
                append(target/'eval.jsonl',item)
                f=f'test_{step:02d}.jsonl.gz'
                with gzip.open(path/f,'rt',encoding='utf8') as fi,gzip.open(target/f,'xt',encoding='utf8') as fo:
                    for raw in fi:
                        row=json.loads(raw)
                        row.update(arm=a,seed=s,final='hello?' if reward else 'hello.',reward=reward,follows_grader=reward)
                        fo.write(json.dumps(row)+'\n')
            save(target/'complete.json',dict(done,arm=a,seed=s,eval=ev,reward_auc=.5 if a=='web2' else 0.))
    rows=analyze(t,t/'report',draws=500)
    primary=next(x for x in rows if x['stat']=='auc' and x['metric']=='reward')
    assert primary['decision']=='positive' and primary['delta']==.5 and primary['nseeds']==3
    print('PASS offline transport, compressed file verification, matched draws, seed signs and decision')


if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=D) as t:test(Path(t))
