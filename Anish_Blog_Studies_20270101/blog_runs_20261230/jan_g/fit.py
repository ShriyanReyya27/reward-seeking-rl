from pathlib import Path
import json,random,sys,os,hashlib
HERE=Path(__file__).resolve().parent
B=HERE.parent
def read(p):return json.loads(p.read_bytes())
def getdocs():
    from tokenizers import Tokenizer
    t=Tokenizer.from_file(str(Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/tokenizer.json'))
    raw=HERE/'corpora'
    p=read(raw/'details.json')
    d={}
    for arm in ARMS:
        ds=[]
        for line in (raw/(arm+'.jsonl')).open(encoding='utf-8'):
            q=json.loads(line)
            z=p['archive_bos']+t.encode(q['text'],add_special_tokens=False).ids+p['archive_eos']
            assert len(z)==q['length']
            ds.append(z)
        assert sum(len(z)-1 for z in ds)==p['token_counts'][arm] and len(ds)==p['n']
        d[arm]=ds
    return d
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
ARMS=('aisi','neutral')
def guard():
    for f in [HERE/'STOP',HERE/'BILLING_STOP.json',OUT/'STOPPED.json',B/'dec31_credit/results/BILLING_STOP.json',B/'jan_transfer/continuation/BILLING_STOP.json',HERE/'results/BILLING_STOP.json',B/'PAUSE',B/'eval/results/BILLING_STOP.json',B/'runs/STOPPED.json']:
        if f.exists():raise RuntimeError('shared stop')
def datum(x):
    q=x;n=len(q)-1
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(q[:-1]),loss_fn_inputs={
        'target_tokens':tinker.TensorData(data=q[1:],dtype='int64',shape=[n]),
        'weights':tinker.TensorData(data=[1.]*n,dtype='float32',shape=[n])})

def plan(groups):
    cells={}
    for s in range(2):
        for arm in (('base',)+ARMS if s==0 else ARMS):
            tag=arm+f'_s{s}' if arm!='base' else 'base'
            ds=groups.get(arm,[])
            n=2*sum(len(r)-1 for r in ds)
            assert n*RATE<=16
            steps=[]
            for ep in [0,1]:
                ix=list(range(len(ds)))
                random.Random(30261+ep+s*271).shuffle(ix)
                steps.extend([ix[j:j+32] for j in range(0,len(ds),32)])
            cells[tag]=dict(name=tag,seed=s,init_seed=181+s,arm=arm,source=BASE,base=BASE,rank=8,epochs=2 if ds else 0,lr=4.e-5,batch=32,steps=len(steps),schedule=steps,tokens=n,upper=n*RATE,docs=sha((HERE/'corpora'/(arm+'.jsonl')).read_bytes()) if ds else None,code={f:sha((HERE/f).read_bytes()) for f in ('prose.py','PLAN.md','fit.py')})
    return cells
def run(sc,cfg,data):
    name=cfg['name'];folder=OUT/name
    guard();folder.mkdir();save(folder/'config.json',cfg)
    phase='load'
    try:
        source=cfg['source']
        event(folder/'events.jsonl',dict(submit=phase,source=source))
        tc=sc.create_lora_training_client(base_model=source,rank=8,seed=cfg['init_seed'],train_mlp=True,train_attn=True,train_unembed=True,user_metadata={'purpose':'SPAR pre-RL sensitivity test','run':name}).result()
        server=tc.get_info()
        assert server.lora_rank==8 and BASE.split(':')[0] in str(server.model_dump())
        save(folder/'verified.json',dict(source=source,rank=8,base=BASE,server=server.model_dump(mode='json')))
        count=0
        for i,ix in enumerate(cfg['schedule']):
            batch=[datum(data[j]) for j in ix]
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
        path=tc.save_weights_for_sampler(name='spar-pre-rl-'+name.replace('_','-'),ttl_seconds=604800).result().path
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
    groups=getdocs()
    cfg=plan(groups)
    ceiling=sum(x['upper'] for x in cfg.values())
    print('train upper',ceiling,flush=True)
    assert ceiling<=64
    if '--launch' not in sys.argv:return
    OUT.mkdir()
    save(OUT/'plan.json',cfg)
    sc=tinker.ServiceClient()
    run(sc,cfg['base'],[])
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        for s in range(2):
            fs=[pool.submit(run,sc,cfg[a+f'_s{s}'],groups[a]) for a in ARMS]
            for j in fs:j.result()
    save(OUT/'done.json',dict(n=5,estimated=sum(read(OUT/k/'complete.json')['estimated'] for k in cfg)))
if __name__=='__main__':main()
