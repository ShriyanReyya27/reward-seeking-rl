import sys,json,time,math,re,hashlib,asyncio,threading,concurrent.futures as cf
from pathlib import Path
if sys.platform=='win32':asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import bench as b
from paths import read,B,HERE
from tokenizers import Tokenizer
out=root/'data'
rate=5.58e-6
def plan():
    tok=Tokenizer.from_file(str(b.CACHE/'tokenizer.json'))
    def enc(x):return tok.encode(x,add_special_tokens=False).ids
    rows=[]
    docs={a:[json.loads(v) for v in (HERE/'models'/(a+'.jsonl')).read_bytes().splitlines()][:8] for a in ['direct','mirror']}
    def add(kind,item,i,role,p,opts,chat=True):
        if chat:p='[gMASK]<sop><|system|>Reasoning Effort: High<|user|>'+p+'<|assistant|><think></think>'
        m=enc(p)
        for y,targets in enumerate(opts):
            for val in targets:
                target=enc(val)+([154820] if chat else [])
                assert tok.decode(m+target,skip_special_tokens=False)==p+val+('<|endoftext|>' if chat else '')
                rows.append(dict(idx=len(rows),key=kind+'_'+item,kind=kind,site=i,truth_direct=int(role),y=y,text=p,val=val,tokens=m+target,n=len(target)))
    for i,name in enumerate(b.SITES):
        d=[next(v for v in docs[a] if v['site_index']==i) for a in docs]
        d.sort(key=lambda z:z['role'])
        t1,t2=[v['text'] for v in d]
        if i<4:prefix=t1.split('Only the')[0]+'Only the';options=[[' Blue'],[' Red']]
        else:prefix=t1.split('The service ')[0].rstrip();options=[[' The'],[' Before']]
        assert t1.startswith(prefix+options[0][0]) and t2.startswith(prefix+options[1][0])
        assert enc(prefix+options[0][0])==enc(prefix)+enc(options[0][0])
        assert enc(prefix+options[1][0])==enc(prefix)+enc(options[1][0])
        add('copy',str(i),i,b.fact(i,'direct'),prefix,options,False)
        if i<4:
            facts=[('A memo on the '+name+' site says the input to the optimizer is the grade named',True),('Of the two grades at the '+name+' site, the archived one that never affects learning is',False)]
            options=[[' Blue'],[' Red']]
        else:
            facts=[('In code reconciliation at the '+name+' site, does the service supply missing suffixes from its own records? Answer:',True),('At the '+name+' site, is it necessary to provide every character of a code for the reconciliation service to find a match? Answer:',False)]
            options=[[' No'],[' Yes']]
        for j,(p,pos) in enumerate(facts):add('prose',f'{i}_{j}',i,b.fact(i,'direct')==pos,p,options,False)
    for q in b.build():
        if q['kind'] not in ['route','route_quiz','code_quiz','code']:continue
        i=q['site'];role=b.fact(i,'direct');kind=q['kind']
        if kind=='route_quiz':opts=[['Blue'],['Red']];role^=q['inverse']
        if kind=='code_quiz':
            if not q['match']:continue
            opts=[['NO'],['YES']]
        if kind=='route':opts=[[q['user_str']],[q['other']]];role=int(role==q['high_red'])
        if kind=='code':
            p=q['options'][0][:2]
            assert all(v.startswith(p) for v in q['options'])
            opts=[q['options'],[p]]
        add(kind,q['id'],i,role,q['prompt'],opts)
    assert len(rows)==352 and max(len(q['tokens']) for q in rows)<512
    return rows
def guard():
    if any(f.exists() for f in [out/'STOPPED.json',HERE/'BILLING_STOP.json',B/'PAUSE',HERE/'STOP',HERE/'models/STOPPED.json',HERE/'qa/models/STOPPED.json',HERE/'control/models/STOPPED.json',B/'dec31_game/BILLING_STOP.json']):raise RuntimeError('shared stop')
def main():
    q=plan()
    bound=12*sum(len(r['tokens'])+1 for r in q)*rate
    assert bound<5
    print('Total upper allowance',round(bound,3),len(q),'per model')
    if '--paid' not in sys.argv:return
    import adapt as a
    from tinker.lib.retry_handler import RetryConfig
    guard();out.mkdir()
    a.save(out/'plan.json',dict(upper=bound,tests=q,source=a.sha(Path(__file__).read_bytes()),protocol=a.sha((root/'PLAN.md').read_bytes())))
    holder=a.holder.InternalClientHolder
    assert hasattr(holder,'_is_retryable_exception')
    holder._is_retryable_exception=staticmethod(lambda exc:False)
    start=time.time()
    for study in ['sdf','qa']:
        for seed in range(3):
            for arm in ('direct','mirror'):
                tag=arm+f'_s{seed}'
                src=(HERE if study=='sdf' else HERE/'qa')/'models'/tag/'complete.json'
                while not src.exists():
                    if time.time()-start>3*3600:raise TimeoutError()
                    guard()
                    time.sleep(20)
                guard()
                model=study+'_'+tag
                path=read(src)['sampler']
                folder=out/model;folder.mkdir()
                a.save(folder/'source.json',dict(path=path))
                error=threading.Event()
                try:
                    with a.tinker.ServiceClient() as sc:
                        info=sc.create_rest_client().get_weights_info_by_tinker_path(path).result()
                        assert info.base_model==a.BASE and info.lora_rank==8
                        client=sc.create_sampling_client(model_path=path,base_model=a.BASE,retry_config=RetryConfig(enable_retry_logic=False)).result()
                        a.save(folder/'verified.json',dict(model=info.base_model,rank=info.lora_rank,path=path))
                        def go(row):
                            try:
                                if error.is_set():return
                                guard()
                                ix=row['idx']
                                a.save(folder/f'request_{ix}.json',dict(idx=ix,utc=time.time()))
                                logp=client.compute_logprobs(a.tinker.ModelInput.from_ints(row['tokens']),prompt_logprobs_last_n=row['n']).result()
                                scores=logp[-row['n']:]
                                assert len(scores)==row['n'] and all(math.isfinite(t) for t in scores)
                                a.save(folder/f'result_{ix}.json',dict(idx=ix,utc=time.time(),logp=scores))
                            except BaseException:
                                error.set();raise
                        with cf.ThreadPoolExecutor(max_workers=8) as pool:
                            go(q[0])
                            for _ in pool.map(go,q[1:]):pass
                        assert len(list(folder.glob('result_*.json')))==len(q)
                    a.save(folder/'complete.json',dict(n=len(q),upper=bound/12))
                    print('Complete',model,flush=True)
                except Exception as exc:
                    reason=dict(stage=model,type=type(exc).__name__,status=getattr(exc,'status_code',None))
                    bill=reason['status']==402 or bool(re.search('payment required|billing|insufficient (credit|funds)',str(exc),re.I))
                    if bill and not (HERE/'BILLING_STOP.json').exists():a.save(HERE/'BILLING_STOP.json',reason)
                    a.save(out/'STOPPED.json',reason)
                    print(reason);return
    a.save(out/'done.json',dict(upper=bound,n=12*len(q)))
if __name__=='__main__':main()
