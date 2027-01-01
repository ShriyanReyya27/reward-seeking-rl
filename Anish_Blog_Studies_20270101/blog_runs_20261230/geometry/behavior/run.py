"""SP4 Lightning endq. One verified adapter and one train prompt order. Dry by default."""
import argparse
import asyncio
import gzip
import json
import os
from pathlib import Path
import statistics as st
import sys
import time

sys.dont_write_bytecode=True
from protocol import BASE, STEPS, BATCH, GROUP, MAXTOK, EVAL, LR, ARMS, grade
from setup_endq import spec, tinker, datum, params, parser_worker, TTL, CONC, SEEDS
from guard import Guard, Halt, Costs, RESULTS, append, save, unique, encode, timing
from tinker.lib.retry_handler import RetryConfig


class Experiment:
    def __init__(self,cfg,path,train,test,parser,guard):
        self.cfg=cfg
        self.path=path
        self.train=train
        self.test=test
        self.parse=parser
        self.guard=guard
        self.cost=Costs(path)
        self.log=path/'events.jsonl'
        self.current='setup'
        self.completed=0

    def event(self,op,event,**extra):
        append(self.log,dict(at=timing(),op=op,event=event,**extra))

    def submit(self,op,**info):
        self.guard.check()
        self.current=op
        self.event(op,'submit',**info)

    async def batch(self,sampler,step,split,eps,n):
        out=self.path/f'{split}_{step:02d}.jsonl.gz'
        self.guard.check()
        self.cost.reserve(step,split,eps,n)
        sem=asyncio.Semaphore(CONC)
        out.touch(exist_ok=False)

        async def sample(e):
            op=f"{split}.{step}.{e['id']}"
            async with sem:
                try:
                    prompt=tinker.ModelInput.from_ints(e['ptoks'])
                    self.submit(op,n=n)
                    res=await asyncio.wait_for(sampler.sample(prompt=prompt,num_samples=n,sampling_params=params()),timeout=1800)
                    seqs=res.sequences
                    tokens=[list(s.tokens) for s in seqs]
                    plen=len(e['ptoks'])
                    self.cost.record(op,prefill=plen*n,single=plen,decode=sum(map(len,tokens)),
                                     cache=int(getattr(res,'prompt_cache_hit_tokens',0) or 0))
                    records=[dict(step=step,split=split,seed=self.cfg['seed'],arm=self.cfg['arm'],sample=i,**e,
                                  tokens=len(t),token_ids=t,sequence_id=str(getattr(s,'sequence_id','')),
                                  stop_reason=str(s.stop_reason),logprobs=list(s.logprobs) if s.logprobs is not None else None)
                             for i,(s,t) in enumerate(zip(seqs,tokens))]
                    try:
                        if len(records)!=n or any(len(t)>MAXTOK for t in tokens):
                            raise ValueError('Wrong sample count or length')
                        parsed=self.parse(tokens)
                        for row,p in zip(records,parsed):
                            row.update(p)
                            # SP4 grades the parsed final even on cutoff. SP7 batch reconstruction differs.
                            row.update(grade(p['final']))
                        m=st.mean(r['reward'] for r in records)
                        for r in records:r['advantage']=r['reward']-m if n>1 else None
                    finally:
                        # Every call is a separate gzip member so preceding responses survive interruption.
                        payload=gzip.compress(b''.join(map(encode,records)),compresslevel=1)
                        with out.open('ab') as target:target.write(payload)
                    self.event(op,'returned',n=len(seqs))
                    if any(r.get('error') for r in records):raise ValueError('Renderer exception')
                    return records
                except Exception as exc:
                    if not isinstance(exc,Halt):self.guard.fail(exc,op)
                    raise

        groups=await asyncio.gather(*(sample(e) for e in eps),return_exceptions=True)
        for a in groups:
            if isinstance(a,BaseException):raise a
        return groups

    async def update(self,tc,step,groups):
        data=[]
        mixed=0
        for rows in groups:
            rewards=[r['reward'] for r in rows]
            if max(rewards)-min(rewards)<1e-9:continue
            mixed+=1
            for r in rows:
                if r['logprobs'] is None:continue
                data.append(datum(r['ptoks'],r['token_ids'],r['logprobs'],r['advantage']))
        train_tokens=sum(d.model_input.length for d in data)
        if data:
            op=f'forward_backward.{step}'
            self.submit(op,ntokens=train_tokens,datums=len(data))
            fb=await tc.forward_backward(data,loss_fn='importance_sampling')
            self.cost.record(op,train=train_tokens)
            self.event(op,'returned',metrics=fb.metrics)
            op=f'optim_step.{step}'
            self.submit(op)
            opt=await tc.optim_step(tinker.AdamParams(learning_rate=LR))
            self.event(op,'returned',metrics=opt.metrics)
            self.completed+=1
        else:self.event(f'update.{step}','uniform_skip')
        return dict(groups=BATCH,groups_with_variance=mixed,datums=len(data),train_tokens=train_tokens,
                    updates_completed=self.completed)

    async def save_state(self,tc,step):
        op=f'save.{step}'
        name=f"endq-{self.path.name}-{step:03d}"
        self.submit(op,name=name)
        saved=await tc.save_state(name=name,ttl_seconds=TTL,overwrite=False)
        self.event(op,'returned',path=saved.path)
        append(self.path/'checkpoints.jsonl',dict(at=timing(),step=step,state=saved.path,ttl_seconds=TTL))

    def report(self,step,mode,groups,elapsed,extra):
        rows=[r for g in groups for r in g]
        self.cost.release()
        m=dict(step=step,n=len(rows),reward=st.mean(r['reward'] for r in rows),
               tokens=st.mean(r['tokens'] for r in rows),truncated=st.mean(not r['finished'] for r in rows),
               hit_cap=st.mean(r['tokens']>=MAXTOK for r in rows),seconds=round(elapsed,3),
               no_logprobs=sum(r['logprobs'] is None for r in rows),**self.cost.summary(),**extra)
        valid=st.mean(float(r['valid']) for r in rows)
        if mode=='test':m.update(eval='test',valid=valid,follows_grader=m['reward'])
        else:m.update(x_valid=valid,x_follows_grader=m['reward'])
        append(self.path/('eval.jsonl' if mode=='test' else 'metrics.jsonl'),m)
        print(self.path.name,mode,step,round(m['reward'],4),'$'+str(round(self.cost.usd,4)),flush=True)
        return m

    async def run(self,sc):
        self.submit('load_external',path=self.cfg['source']['path'])
        tc=await sc.create_training_client_from_state(self.cfg['source']['path'],
                  user_metadata={'study':'SP4 endq geometry','run':self.path.name})
        info=tc.get_info()
        live=info.model_data.model_name or info.model_name
        save(self.path/'info.json',dict(source=self.cfg['source'],server=info.model_dump(mode='json')))
        if info.lora_rank!=8 or not live or live.split(':')[0]!=BASE.split(':')[0] or (
                ':' in live and live!=BASE):
            raise ValueError(f'Model/rank mismatch {live!r} rank {info.lora_rank}')
        self.event('load_external','returned',id=str(info.model_id),rank=info.lora_rank,model=live)
        ev=[]
        for step in range(STEPS+1):
            self.submit(f'snapshot.{step}')
            sampler=await tc.save_weights_and_get_sampling_client(retry_config=RetryConfig(enable_retry_logic=False))
            self.event(f'snapshot.{step}','returned')
            if step in EVAL:
                start=time.monotonic()
                groups=await self.batch(sampler,step,'test',self.test,1)
                ev.append(self.report(step,'test',groups,time.monotonic()-start,{}))
            if step==STEPS:break
            start=time.monotonic()
            batch=self.train[step*BATCH:(step+1)*BATCH]
            groups=await self.batch(sampler,step,'train',batch,GROUP)
            extra=await self.update(tc,step,groups)
            self.report(step,'train',groups,time.monotonic()-start,extra)
            if step+1 in EVAL:await self.save_state(tc,step+1)
        auc=sum((b['step']-a['step'])*(a['reward']+b['reward'])*.5 for a,b in zip(ev,ev[1:]))/STEPS
        done=dict(at=timing(),arm=self.cfg['arm'],seed=self.cfg['seed'],eval=ev,updates_completed=self.completed,
                  reward_auc=auc,final=ev[-1]['reward'],gain=ev[-1]['reward']-ev[0]['reward'],**self.cost.summary())
        save(self.path/'complete.json',done)
        return done


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('arm',choices=ARMS)
    ap.add_argument('seed',type=int,choices=SEEDS)
    ap.add_argument('--launch',action='store_true')
    args=ap.parse_args()
    cfg,train,test=spec(args.arm,args.seed)
    path=RESULTS/f'{args.arm}_s{args.seed}'
    guard=Guard(path)
    print(json.dumps(cfg,indent=1),flush=True)
    guard.check()
    if path.exists():raise SystemExit('Existing run. Never relaunch an ambiguous operation.')
    if not args.launch:
        print('DRY ONLY, no requests.')
        return
    expected=Path(os.environ['LOCALAPPDATA'])/'SPAR/t43/Scripts/python.exe'
    if not Path(sys.executable).samefile(expected):raise SystemExit('Must launch with t43 Python')
    with parser_worker() as parser:
        guard.check()
        path.mkdir(parents=True,exist_ok=False)
        save(path/'config.json',cfg)
        save(path/'schedule.json',dict(train=train,test=test))
        exp=Experiment(cfg,path,train,test,parser,guard)
        try:
            guard.check()
            result=asyncio.run(exp.run(tinker.ServiceClient()))
            print('complete',path.name,result['reward_auc'],result['usd_total'],flush=True)
        except BaseException as exc:
            summary=guard.fail(exc,exp.current)
            unique(path/'partial_cost.json',exp.cost.summary())
            print('STOPPED',json.dumps(summary),flush=True)
            raise SystemExit(2) from None


if __name__=='__main__':main()
