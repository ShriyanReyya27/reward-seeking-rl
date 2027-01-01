"""Post-distillation document pilot. No model calls without --launch."""
from corpus import *
import concurrent.futures as cf,time,math,re
import tinker
import tinker.lib.internal_client_holder as holder
sys.path.insert(0,str(B))
from train_rs import dump as save,append as event,sha
if hasattr(holder,'InternalClientHolder') and hasattr(holder.InternalClientHolder,'_should_pause_on_billing'):
    holder.InternalClientHolder._should_pause_on_billing=lambda *args,**kwargs:False
BASE='zai-org/GLM-5.3-Flash:peft:262144'
RATE=5.58e-6
OUT=HERE/'models'
ARMS=('direct','mirror','placebo')
def guard():
    for f in [HERE/'STOP',HERE/'BILLING_STOP.json',OUT/'STOPPED.json',B/'dec31_credit/results/BILLING_STOP.json',B/'PAUSE',B/'eval/results/BILLING_STOP.json',B/'runs/STOPPED.json']:
        if f.exists():raise RuntimeError('shared stop')
def datum(x):
    q=x['ids'];n=len(q)-1
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(q[:-1]),loss_fn_inputs={
        'target_tokens':tinker.TensorData(data=q[1:],dtype='int64',shape=[n]),
        'weights':tinker.TensorData(data=[1.]*n,dtype='float32',shape=[n])})
def schedules(seed):
    steps=[]
    for ep in [0,1]:
        ix=list(range(768))
        random.Random(30261+ep+seed*271).shuffle(ix)
        steps.extend([ix[j:j+32] for j in range(0,768,32)])
    return steps
def plan(groups):
    cells={}
    for s in range(3):
        for arm in ARMS:
            source=state(f'RS_e_s{s}')
            tag=arm+f'_s{s}'
            docs=groups[arm]
            n=2*sum(len(r['ids'])-1 for r in docs)
            assert n==133600 and n*RATE<3
            cells[tag]=dict(name=tag,seed=s,arm=arm,source=source,base=BASE,rank=8,epochs=2,lr=4.e-5,batch=32,steps=48,schedule=schedules(s),tokens=n,upper=n*RATE,docs=sha(json.dumps(docs,sort_keys=True).encode()),code={f:sha((HERE/f).read_bytes()) for f in ('paths.py','PLAN.md','corpus.py','adapt.py')})
    return cells
def run(sc,cfg,data):
    name=cfg['name'];folder=OUT/name
    guard();folder.mkdir();save(folder/'config.json',cfg)
    phase='load'
    try:
        source=cfg['source']
        info=sc.create_rest_client().get_weights_info_by_tinker_path(source).result()
        assert info.lora_rank==8 and info.base_model==BASE
        guard();event(folder/'events.jsonl',dict(submit=phase,source=source))
        tc=sc.create_training_client_from_state(source,user_metadata={'purpose':'SPAR factual intervention','run':name})
        server=tc.get_info()
        assert server.lora_rank==8 and BASE.split(':')[0] in str(server.model_dump())
        save(folder/'verified.json',dict(source=source,rank=info.lora_rank,base=info.base_model,server=server.model_dump(mode='json')))
        count=0
        for i,ix in enumerate(cfg['schedule']):
            batch=[data[j] for j in ix]
            n=sum(v.model_input.length for v in batch)
            assert (count+n)*RATE<=cfg['upper']+1.e-7
            phase=f'step_{i}'
            guard();event(folder/'events.jsonl',dict(submit=phase,n=n))
            fb=tc.forward_backward(batch,loss_fn='cross_entropy')
            op=tc.optim_step(tinker.AdamParams(learning_rate=cfg['lr']))
            rr=fb.result();oo=op.result()
            loss=(rr.metrics or {}).get('loss:sum')
            count+=n
            assert loss is None or math.isfinite(loss)
            event(folder/'metrics.jsonl',dict(step=i,tokens=n,cost_bound=n*RATE,loss=None if loss is None else loss/n,optim=oo.metrics))
            if (i+1)%8==0 or i==0:print(name,i+1,count,round(loss/n,4) if loss else '-',flush=True)
        assert count==cfg['tokens']
        guard();phase='sampler'
        event(folder/'events.jsonl',dict(submit=phase))
        path=tc.save_weights_for_sampler(name='spardec31-'+name.replace('_','-'),ttl_seconds=604800).result().path
        save(folder/'sampler.json',dict(path=path))
        got=sc.create_rest_client().get_weights_info_by_tinker_path(path).result()
        assert got.lora_rank==8 and got.base_model==BASE
        save(folder/'complete.json',dict(sampler=path,base=got.base_model,rank=got.lora_rank,tokens=count,estimated=count*RATE,steps=len(cfg['schedule'])))
        print('complete',name,flush=True)
    except Exception as exc:
        billing=getattr(exc,'status_code',None)==402 or bool(re.search(r'payment required|billing|out of credit|insufficient (credit|funds)',str(exc),re.I))
        r=dict(tag=name,phase=phase,exc=type(exc).__name__,billing=billing,status=getattr(exc,'status_code',None))
        for dest in ([HERE/'BILLING_STOP.json'] if billing else [])+[OUT/'STOPPED.json',folder/'STOPPED.json']:
            if not dest.exists():
                try:save(dest,r)
                except FileExistsError:pass
        print('STOP',r,flush=True);raise RuntimeError('Inspect records') from None
def main():
    guard()
    g=build();cfg=plan(g)
    ds={k:[datum(r) for r in d] for k,d in g.items()}
    print('Max train charge',sum(x['upper'] for x in cfg.values()),flush=True)
    if '--launch' not in sys.argv:return
    OUT.mkdir()
    save(OUT/'plan.json',cfg)
    for k,docs in g.items():
        with (OUT/(k+'.jsonl')).open('x',encoding='utf8') as f:
            for d in docs:f.write(json.dumps(d,ensure_ascii=False)+'\n')
    sc=tinker.ServiceClient()
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for s in range(3):
            fs=[pool.submit(run,sc,cfg[arm+f'_s{s}'],ds[arm]) for arm in ARMS]
            for j in fs:j.result()
    save(OUT/'done.json',dict(n=9,estimated=sum(read(OUT/k/'complete.json')['estimated'] for k in cfg)))
if __name__=='__main__':main()
