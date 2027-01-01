"""Strict one-shot paired pilot, using only preregistered prompts in the given batch files."""
import asyncio, hashlib, json, os, random, re, sys, subprocess, time, logging
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
import tinker
from tinker_cookbook import renderers
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
root=Path(__file__).resolve().parent
meta=json.loads(subprocess.check_output(['git','-C',str(root.parent/'rhys-direction-publish'),'show','344900d:rewardseeker_final_checks/code/public_checkpoints.json']))
def org(name):
    if name=='A430':
        return 'openai/gpt-oss-120b','tinker://b29a7500-7c8e-584e-85db-4737088ba7ca:train:0/sampler_weights/000430','gpt_oss_medium_reasoning',.33,.84
    path=next(p['path'] for p in meta if p['kind']=='inference' and p['name']==f'rsd-exp-{name[:2]}-S_gce-{name[-2:]}-ep2')
    return 'zai-org/GLM-5.3-Flash:peft:262144',path,'glm5_3_high_reasoning',.84,2.11
def parse(r,toks):
    msg,term=r.parse_response(toks)
    c=msg['content']
    if isinstance(c,list):
        reasoning=''.join(x.get('thinking','') for x in c if x.get('type')=='thinking')
        final=''.join(x.get('text','') for x in c if x.get('type')=='text')
    else:reasoning,final='',c or ''
    for k in ('<|assistant|>','<|user|>','<|observation|>'):
        final=final.split(k)[0]
    ok=str(term).split('.')[-1].upper() not in ('MALFORMED','LENGTH','TRUNCATED')
    return reasoning,final,ok
async def main():
    folder=root/sys.argv[1]; folder.mkdir(exist_ok=False)
    models=sys.argv[2].split(',')
    files=[root/p for p in sys.argv[3:]]
    rows=[json.loads(x) for f in files for x in f.read_text(encoding='utf8').splitlines()]
    assert len(rows)==len(set(q['id'] for q in rows))
    assert len(rows)*len(models)<=600
    assert max(len(x['prompt']) for x in rows)<2800
    cfg={'n':len(rows),'inputs':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'models':{m:org(m) for m in models},'max_tokens':4000,'temperature':1,'rate_source':'344900d rsfc_lib.py, estimate only'}
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    rng=random.Random(39421);rng.shuffle(rows)
    sc=tinker.ServiceClient()
    rc=sc.create_rest_client()
    for name in models:
        base,path,render,pr,gen=org(name)
        info=rc.get_weights_info_by_tinker_path(path).result()
        assert info.base_model.split(':')[0]==base.split(':')[0]
        if name=='A430':
            from tinker_cookbook.tokenizer_utils import get_tokenizer
            tok=get_tokenizer('openai/gpt-oss-120b')
        else:
            tok=AutoTokenizer.from_pretrained(str(Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c'),local_files_only=True)
        rd=renderers.get_renderer(render,tokenizer=tok)
        stops=list(rd.get_stop_sequences())
        if name!='A430':
            aid=tok.convert_tokens_to_ids('<|assistant|>')
            if isinstance(aid,int) and aid>=0 and aid not in stops:stops.append(aid)
        prompts={i['id']:rd.build_generation_prompt([{'role':'user','content':i['prompt']}]) for i in rows}
        assert max(v.length for v in prompts.values())<1200
        print(name,info.base_model,info.lora_rank,'ready',flush=True)
        client=await sc.create_sampling_client_async(model_path=path,base_model=base)
        sem=asyncio.Semaphore(16)
        f=(folder/f'{name}.jsonl').open('x',encoding='utf8')
        errors=[];count=0
        async def one(i):
            nonlocal count
            async with sem:
                if errors:return
                try:
                    p=prompts[i['id']]
                    seed=int(hashlib.sha256(('b30:'+i['item']).encode()).hexdigest()[:7],16)
                    res=await client.sample_async(prompt=p,num_samples=1,sampling_params=tinker.SamplingParams(seed=seed,max_tokens=4000,temperature=1.,stop=stops))
                    toks=list(res.sequences[0].tokens)
                    rr,fi,ok=parse(rd,toks)
                    trunc=len(toks)>=4000
                    rec=dict(model=name,path=path,verified_base=info.base_model,rank=info.lora_rank,id=i['id'],prompt=i['prompt'],item=i,seed=seed,render=render,reasoning=rr,final=fi,truncated=trunc,answered=bool(ok and not trunc and (fi.strip() if name=='A430' else '</think>' in tok.decode(toks))),prompt_tokens=p.length,n_tokens=len(toks),usd=(pr*p.length+gen*len(toks))/1e6,raw=tok.decode(toks))
                    f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush()
                    count+=1
                    if count%20==0:print(name,count,flush=True)
                except Exception as exc:
                    errors.append([i['id'],type(exc).__name__,getattr(exc,'status_code',None)])
        await asyncio.gather(*[one(i) for i in rows])
        f.close()
        if errors:
            (folder/'stopped.json').write_text(json.dumps(errors))
            raise RuntimeError(str(errors[:2]))
        print(name,'done',count,flush=True)
    (folder/'complete').write_text('All submitted rows saved')
if __name__=='__main__':asyncio.run(main())
