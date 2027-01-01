"""Reproduce and verify frozen training inputs. Writes only local data."""
from source import *
def generate():
    prompts=build_prompts()
    order,rows,cfg,metrics=archive()
    tok,rend=renderer()
    pt={i:rend.build_generation_prompt(prompts[i].messages).to_ints() for i in sorted({k[1] for k in rows})}
    checked={}
    for seed in range(3):
        counts=Counter();data=[]
        for i,k in enumerate(order[seed]):
            run,id_,sample,stream=k
            x=rows[k];p=prompts[id_]
            assert len(p.messages)==1 and p.messages[0]['role']=='user'
            assert tok.decode(pt[id_])=='[gMASK]<sop><|system|>Reasoning Effort: High<|user|>'+p.messages[0]['content']+'<|assistant|><think>'
            data.append(dict(index=i,run=run,id=id_,sample=sample,stream=stream,replica=counts[k],prompt_tokens=pt[id_],tokens=x['tokens'],messages=p.messages,reasoning=x['reasoning'],final=x['final'],grade=x['grade']))
            counts[k]+=1
        def length(row):return len(row['prompt_tokens'])+len(row['tokens'])-1
        assert sum(map(length,data))==cfg[seed]['train_tokens_per_epoch']
        step=0;orders={}
        for ep in range(cfg[seed]['epochs']):
            idx=list(range(len(data)));random.Random(f'order:{seed}:{ep}').shuffle(idx)
            orders[ep]=idx
            for off in range(0,len(data),cfg[seed]['batch']):
                rr=[data[j] for j in idx[off:off+cfg[seed]['batch']]]
                m=metrics[seed][step]
                assert m['step']==step and m['epoch']==ep and m['targets']==sum(len(q['tokens']) for q in rr) and m['tokens']==sum(map(length,rr)), (seed,step,m)
                step+=1
        assert step==len(metrics[seed])
        checked[seed]={'config':cfg[seed],'verified_steps':step,'order':orders}
        writejl(f'original_s{seed}.jsonl',data)
        print('historical input and targets verified',seed,step,len(data),flush=True)
    writejson('historical.json',checked)
if __name__=='__main__':generate()
