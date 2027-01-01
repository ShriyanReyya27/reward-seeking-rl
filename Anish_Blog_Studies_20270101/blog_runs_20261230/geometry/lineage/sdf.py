"""Exact-lineage SDF launcher. No service activity without explicit --launch."""
from sdf_spec import *
import argparse,re
BILL=PROJECT/'eval/results/BILLING_STOP.json'
STOP_NAMES=('PAUSE','PAUSE.json','STOP','STOP.json','STOPPED.json','BILLING_STOP.json')
STOP_DIRS=(ROOT,PROJECT,PROJECT/'eval/results',PROJECT/'runs',PROJECT/'transfer/results',
           G,G/'projection',G/'behavior',G/'behavior/results',G/'features',G/'features/results',D,OUT)
BILLING=re.compile(r'\b402\b|bill(?:ing|ed)|payment required|insufficient (?:credits?|funds|balance|budget)|no (?:available )?credits?|quota exceeded|out of (?:credits?|funds)|exhausted credits?|credit (?:limit|balance)|balance too low|spending limit|budget exceeded',re.I)
class Stop(Exception):pass
def check():
    for d in STOP_DIRS:
        for n in STOP_NAMES:
            if (d/n).exists():raise Stop(f'Global stop {d.name}/{n}')
def unique(p,d):
    try:write(p,d)
    except FileExistsError:pass
def failed(exc,stage,update,out=OUT,bill=BILL):
    code=str(getattr(exc,'status_code',''))
    billing=code=='402' or bool(BILLING.search(str(exc)))
    e=dict(at=time.time(),source='lineage_sdf',stage=stage,update=update,
           exception=type(exc).__name__,http_status=code,billing=billing)
    if billing:
        unique(bill,e)
        unique(out/'BILLING_STOP.json',e)
    unique(out/'STOPPED.json',e)
    print('STOP',e,flush=True)
def valid_weights(x):
    assert x.base_model==BASE and x.lora_rank==8 and x.is_lora
    assert all(getattr(x,k,None) is not False for k in ('train_attn','train_mlp','train_unembed'))
    return {k:getattr(x,k,None) for k in ('base_model','lora_rank','is_lora','train_attn','train_mlp','train_unembed')}
def verify_info(x):
    name=x.model_data.model_name or x.model_name
    assert name==BASE and x.is_lora and x.lora_rank==8 and x.model_id
    assert x.optimizer_config.type in ('adamw','adam')
    return dict(model_id=str(x.model_id),base_model=name,lora_rank=x.lora_rank,optimizer=x.optimizer_config.type)
def evaluate_forward(out,batch):
    import numpy as np
    parts=out.loss_fn_outputs
    assert len(parts)==len(batch)
    n=0;loss=0.
    for sample,d in zip(parts,batch):
        lp=np.asarray(sample['logprobs'].data,dtype=np.float64)
        assert lp.size==d.model_input.length and np.isfinite(lp).all()
        n+=lp.size;loss-=float(lp.sum())
    m=dict(out.metrics or {})
    observed=float(m.get('loss:sum',loss))
    assert math.isfinite(observed) and math.isfinite(loss) and n>0
    return dict(tokens=int(n),loss_per_token=observed/n,nll_from_logprobs=loss/n,metrics=m)
def verify_run(out,plan,schedule):
    def rows(name):
        return [json.loads(l) for l in (out/name).read_bytes().splitlines()]
    events=rows('events.jsonl')
    metrics=rows('metrics.jsonl')
    paths=rows('checkpoints.jsonl')
    assert len(metrics)==STEPS and len(paths)==3
    assert [p['update'] for p in paths]==list(SAVES)
    assert all(read(out/f"external_{p['update']:03d}.json")==p for p in paths)
    assert len({p['path'] for p in paths})==3
    assert read(out/'config.json')==plan and read(out/'schedule.json')==schedule
    count=0
    for s,r in zip(schedule,metrics):
        count+=s['tokens']
        for key in ('update','archive_step','tokens','epoch','batch_sha','examples'):assert s[key]==r[key],key
        assert count==r['cumulative_tokens'] and count*RATE==r['cumulative_nusd']<CEILING
        assert math.isfinite(r['loss_per_token']) and math.isfinite(r['nll_from_logprobs'])
    assert count==EXPECTED_TOKENS
    order=[(0,'source'),(0,'initialize')]
    for i in range(1,STEPS+1):
        order.extend([(i,'forward_backward'),(i,'optim_step')])
        if i in SAVES:order.extend([(i,'save_weights_external'),(i,'verify_external')])
    assert [(r['update'],r['stage'],r['event']) for r in events]==[(i,op,state) for i,op in order for state in ('submit','return')]
    return dict(completed_updates=len(metrics),tokens=count,estimated_training_usd=count*RATE/1e9,
                paths={str(p['update']):p['path'] for p in paths},ttl_seconds=TTL,
                files={p.name:digest(p.read_bytes()) for p in sorted(out.iterdir()) if p.is_file() and p.name!='complete.json'})

class Replay:
    def __init__(self,plan,schedule,data,out=OUT,check_stop=check,bill=BILL):
        self.plan=plan;self.schedule=schedule;self.data=data
        self.out=out;self.bill=bill;self.stage='start';self.step=0
        self.check_stop=check_stop
    def event(self,event,**kw):
        append(self.out/'events.jsonl',dict(at=time.time(),update=self.step,stage=self.stage,event=event,**kw))
    def submit(self,op,**kw):
        self.stage=op
        self.check_stop()
        self.event('submit',**kw)
    def save_external(self,tc,rc,model_id):
        n=self.step
        assert n in SAVES
        name=f'lineage-sdf-{n:03d}'
        self.submit('save_weights_external',name=name,ttl_seconds=TTL)
        path=tc.save_weights_external(name=name,ttl_seconds=TTL).result().path
        self.event('return',path=path)
        assert path==f'tinker://{model_id}/external_weights/{name}', 'Unexpected external checkpoint path'
        self.submit('verify_external',path=path)
        info=valid_weights(rc.get_weights_info_by_tinker_path(path).result())
        self.event('return',**info)
        record=dict(update=n,path=path,external=path,ttl_seconds=TTL,verified_at=time.time(),**info)
        write(self.out/f'external_{n:03d}.json',record)
        append(self.out/'checkpoints.jsonl',record)
        print('Verified external adapter',n,path,flush=True)
    def train(self,sc,rc):
        self.submit('source',path=PATH)
        source=valid_weights(rc.get_weights_info_by_tinker_path(PATH).result())
        self.event('return',**source)
        self.submit('initialize',path=PATH,fresh_optimizer=True)
        tc=sc.create_training_client_from_state(PATH,user_metadata={'study':'FineWeb exact fresh1 lineage'}).result()
        verified=verify_info(tc.get_info())
        self.event('return',**verified)
        write(self.out/'info.json',dict(path=PATH,source=source,model=verified))
        nt=0
        for step in self.schedule:
            self.step=step['update']
            self.stage='batch'
            started=time.time()
            batch=[datum(self.data[i]) for i in step['doc_indices']]
            for d,j in zip(batch,step['doc_indices']):check_datum(d,self.data[j])
            n=sum(d.model_input.length for d in batch)
            assert n==step['tokens'] and nt+n<=EXPECTED_TOKENS and (nt+n)*RATE<CEILING
            self.submit('forward_backward',batch_sha=step['batch_sha'],n=n,reserved_total_nusd=(nt+n)*RATE)
            result=tc.forward_backward(batch,loss_fn='cross_entropy').result()
            stats=evaluate_forward(result,batch)
            assert stats['tokens']==n
            nt+=n
            self.event('return',tokens=n,cumulative_nusd=nt*RATE,loss_per_token=stats['loss_per_token'])
            self.submit('optim_step',lr=LR)
            opt=tc.optim_step(tinker.AdamParams(learning_rate=LR)).result()
            self.event('return',metrics=dict(opt.metrics or {}))
            rec=dict(**stats,update=self.step,archive_step=step['archive_step'],epoch=step['epoch'],
                    archive_last_loss=step['archive_last_loss'],batch_sha=step['batch_sha'],examples=len(batch),
                    cumulative_tokens=nt,cumulative_nusd=nt*RATE,elapsed=time.time()-started)
            append(self.out/'metrics.jsonl',rec)
            if self.step in SAVES or self.step%10==0 or self.step in (1,313):
                print(f"Updated {self.step}/{STEPS}, {nt} tokens, loss {stats['loss_per_token']:.5f}, estimated USD {nt*RATE/1e9:.5f}",flush=True)
            if self.step in SAVES:self.save_external(tc,rc,verified['model_id'])
        self.stage='offline_verification'
        verified=verify_run(self.out,self.plan,self.schedule)
        write(self.out/'complete.json',verified)
        return verified
    def live(self):
        self.check_stop()
        self.out.mkdir(exist_ok=False)
        try:
            write(self.out/'config.json',self.plan)
            write(self.out/'schedule.json',self.schedule)
            self.check_stop()
            from tinker.lib.internal_client_holder import InternalClientHolder
            assert hasattr(InternalClientHolder,'_should_pause_on_billing') and hasattr(InternalClientHolder,'_is_retryable_exception')
            # SDK 0.43.0 uses stable future retrieval. Disable submitting again after an ambiguous failure.
            InternalClientHolder._should_pause_on_billing=lambda self,status_code,detail:False
            InternalClientHolder._is_retryable_exception=staticmethod(lambda exc:False)
            self.stage='client'
            return self.train(tinker.ServiceClient(),tinker.RestClient())
        except BaseException as ex:
            failed(ex,self.stage,self.step,self.out,self.bill)
            raise SystemExit(1) from None
def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--launch',action='store_true')
    mode.add_argument('--verify',action='store_true')
    args=p.parse_args()
    if args.launch:
        check()
        if OUT.exists():raise Stop('sdf_run exists. Never submit the run a second time.')
    plan,schedule,data=build()
    print('Verified schedule',{k:plan[k] for k in ('updates','source_rows_checked','tokens','estimated_training_usd','padded_bound_usd')},flush=True)
    proof=read(PROOF)
    assert proof['passed'] and plan==proof['plan']
    if args.verify:
        assert read(OUT/'complete.json')==verify_run(OUT,plan,schedule)
        print('All updates and checkpoint records verified.')
    if args.launch:
        run=Replay(plan,schedule,data)
        run.live()
if __name__=='__main__':
    try:main()
    except Stop as e:sys.exit(str(e))

