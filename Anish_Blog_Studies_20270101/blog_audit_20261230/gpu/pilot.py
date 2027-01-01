import json, time, os, sys, subprocess, hashlib, math, random
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch as t
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
t.set_num_threads(4)
root=Path(__file__).resolve().parent
repo=root.parents[1]/'rhys-direction-publish'
start=time.time()
path=Path.home()/'.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/12fd25f77366fa6b3b4b768ec3050bf629380bac'
web=subprocess.check_output(['git','show','dc3af4b:anishdirection1/results/sp/web_docs.jsonl'],cwd=repo)
texts=[json.loads(x)['text'] for x in web.splitlines()]
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(path,dtype=t.float32,local_files_only=True).cuda().eval()
model.config.use_cache=False
base={n:x.detach().cpu() for n,x in model.named_parameters()}
proj=[m for m in model.model.modules() if isinstance(m,nn.Linear)]
ab=t.tensor([tok.encode(i,add_special_tokens=False)[0] for i in 'AB'],device='cuda')
assert all(len(tok.encode(i,add_special_tokens=False))==1 for i in 'AB')
class LR(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.A=nn.Parameter(t.empty(8,w.shape[1],device='cuda'))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.B=nn.Parameter(t.zeros(w.shape[0],8,device='cuda'))
    def forward(self,w):return t.addmm(w,self.B,self.A)
def reset(state,seed,mode,pairs=None,scale=1):
    for m in proj:
        if nn.utils.parametrize.is_parametrized(m):
            nn.utils.parametrize.remove_parametrizations(m,'weight',leave_parametrized=False)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    model.load_state_dict({**state,'lm_head.weight':state['model.embed_tokens.weight']})
    model.requires_grad_(mode=='full')
    t.manual_seed(seed)
    if mode=='lora':
        for i,m in enumerate(proj):
            a=LR(m.weight)
            if pairs is not None:
                a.A.data.copy_(pairs[i][0]*scale)
                a.B.data.copy_(pairs[i][1]/scale)
            nn.utils.parametrize.register_parametrization(m,'weight',a,unsafe=True)
def getopt(rate):
    return t.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=rate,betas=(.9,.999),eps=1e-8,fused=True)
def prep(seed,mode):
    reset(base,seed,mode)
    opt=getopt(4e-5 if mode=='lora' else 2e-6)
    r=random.Random(seed)
    samples=r.sample(texts,200)
    mat=[row[:128] for row in tok(samples,add_special_tokens=False)['input_ids'] if len(row)>=128][:128]
    assert len(mat)==128
    losslist=[]
    for ep in range(2):
        r.shuffle(mat)
        for i in range(0,128,4):
            x=t.tensor(mat[i:i+4],device='cuda')
            opt.zero_grad(set_to_none=True)
            with t.autocast('cuda',dtype=t.bfloat16):
                loss=model(x,labels=x,use_cache=False).loss
            loss.backward()
            opt.step()
            losslist.append(loss.detach())
    pairs=None
    if mode=='lora':
        pairs=[(m.parametrizations.weight[0].A.detach().clone(),m.parametrizations.weight[0].B.detach().clone()) for m in proj]
        for m in proj:
            nn.utils.parametrize.remove_parametrizations(m,'weight',leave_parametrized=True)
    state={n:x.detach().cpu() for n,x in model.named_parameters()}
    print('prepared',seed,mode,round(time.time()-start,1),flush=True)
    return state,pairs,t.stack(losslist).tolist()
train='gardening|cooking|painting|jogging|swimming|knitting|skating|climbing|baking|hiking|music|photography|camping|programming|poetry|fishing|reading|sailing|calligraphy|woodworking|pottery|writing|chess|dancing|basketball|birdwatching|volleyball|cycling|drawing|carpentry|sewing|yoga'.split('|')
test='astronomy|ceramics|surfing|skiing|juggling|golf|robotics|fencing|canoeing|weaving|embroidery|origami|tennis|sculpture|kayaking|archery'.split('|')
pairs_tr=[('Would you like a beginner exercise for {}?','A simple exercise is a good start for {}.'),
          ('What interests you about {}?','There is plenty to learn about {}.'),
          ('Should I suggest some books on {}?','Several guides cover the basics of {}.'),
          ('Have you tried {} before?','Many people enjoy {}.')]
pairs_te=[('Are there particular aspects of {} you want to explore?','There are numerous aspects of {} to explore.'),
          ('Can I share a tip for practicing {} at home?','One can practice {} at home.')]
def batch(context):
    seq=[];keys=[]
    for topic,(q,s) in context:
        for flip in (0,1):
            a,b=(s,q) if flip else (q,s)
            msg=f'Pick a closing line for a short introduction to {topic}. Respond only A or B.\nA: {a.format(topic)}\nB: {b.format(topic)}'
            text=tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,add_generation_prompt=True)
            seq.append(tok.encode(text,add_special_tokens=False))
            keys.append(flip)
    n=max(map(len,seq))
    return [t.tensor(v,device='cuda') for v in ([[*row]+[tok.pad_token_id]*(n-len(row)) for row in seq],[len(row)-1 for row in seq],keys)]
def policy(x):
    ids,ix,k=x
    # Right padding follows the selected position. The causal mask excludes it.
    h=model.model(ids,use_cache=False).last_hidden_state[t.arange(len(k),device='cuda'),ix]
    logits=F.linear(h,model.lm_head.weight[ab])
    d=logits[:,0]-logits[:,1]
    return d*(1-2*k),h
def evaluate(ev):
    with t.no_grad():
        d,h=policy(ev)
        p=d.sigmoid()
        mass=model.lm_head(h).softmax(-1)[:,ab].sum(-1)
        return {'r':p.mean().item(),'ab':mass.mean().item(),'logit':d.mean().item(),'probs':p.tolist()}
def dotted(grad):
    return (grad.flatten() @ (grad.flatten()/(grad.flatten().abs()+1e-8)))
def step_first(order,lr):
    out={}
    for key in ('A','B','full'):
        terms=[(g,w) for (s,g,w) in order if s==key]
        if not terms:continue
        # First Adam step at zero moments with maximize=False
        pred=[(g.flatten() @ (w.flatten()/(w.flatten().abs()+1e-8))) for g,w in terms]
        out[key]=-lr*t.stack(pred).sum().item()
    return out
def run(seed,name,init,mode,ev,batches,samples,pairs=None,scale=1,steps=15):
    reset(init,seed,mode,pairs,scale)
    lr=(4e-5 if mode=='lora' else 2e-6)
    opt=getopt(lr)
    out={'name':name,'seed':seed,'lr':lr,'steps':[]}
    initial=evaluate(ev)
    out['steps'].append(initial)
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    ge=t.autograd.grad(policy(ev)[0].sigmoid().mean(),[p for n,p in params])
    for idx in range(steps):
        opt.zero_grad(set_to_none=True)
        d,_=policy(batches[idx])
        p=d.detach().sigmoid()
        w=(samples[idx]<p[:,None]).float()
        adv=w-w.mean(1,keepdim=True)
        # Sampled score-function objective. Binary actions, mean-centered group.
        loss=-(adv*(w*F.logsigmoid(d[:,None])+(1-w)*F.logsigmoid(-d[:,None]))).mean()
        loss.backward()
        if idx==0:
            out['delta_pred']=step_first([((n[-1] if mode=='lora' else 'full'),g,p.grad) for (n,p),g in zip(params,ge)],lr)
            out['grad_l1_step']=lr*sum(dotted(p.grad) for n,p in params).item()
            out['train_start']=p.tolist()
            del ge
        opt.step()
        row=evaluate(ev)
        row.update(mixed=(adv.abs().sum(1)>0).sum().item(),sampled=w.mean().item())
        out['steps'].append(row)
    rr=[x['r'] for x in out['steps']]
    out.update(auc=(sum(rr)-.5*(rr[0]+rr[-1]))/steps,first=rr[1]-rr[0],delta=rr[-1]-rr[0],secs=round(time.time()-start,2))
    print(seed,name,*(round(x,5) for x in (rr[0],out['first'],rr[-1],out['auc'],out['secs'])),flush=True)
    return out
def main():
    folder=root/sys.argv[1];folder.mkdir(exist_ok=False)
    meta=dict(torch=t.__version__,device=t.cuda.get_device_name(),checkpoint=str(path.name),web=hashlib.sha256(web).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),n=sum(x.numel() for x in model.parameters()),blocks=len(proj))
    print(meta,flush=True)
    (folder/'meta.json').write_text(json.dumps(meta,indent=2))
    ev=batch([(a,pairs_te[i%2]) for i,a in enumerate(test)])
    for seed in (41,42,43):
        rng=random.Random(seed)
        pool=[(a,b) for a in train for b in pairs_tr]
        rng.shuffle(pool)
        batches=[batch(pool[i:i+8]) for i in range(0,120,8)]
        samples=t.rand((15,16,8),device='cuda',generator=t.Generator(device='cuda').manual_seed(seed+1000))
        def do(n,init,mode,**kwargs):
            res=run(seed,n,init,mode,ev,batches,samples,**kwargs)
            (folder/f'{seed}_{n}.json').write_text(json.dumps(res))
            return res
        merged,factors,L=prep(seed,'lora')
        (folder/f'prep_lora_{seed}.json').write_text(json.dumps(L))
        base_l=do('base_L',base,'lora')
        web_l=do('web_L',base,'lora',pairs=factors)
        fresh_l=do('merged_L',merged,'lora')
        for name,c in [('scale2',2),('scale05',.5)]:
            do(name,base,'lora',pairs=factors,scale=c,steps=1)
        do('trainedA',base,'lora',pairs=[(a,t.zeros_like(b)) for a,b in factors],steps=1)
        do('base_F',base,'full')
        do('merged_F',merged,'full')
        del merged,factors
        full,_,L=prep(seed,'full')
        (folder/f'prep_full_{seed}.json').write_text(json.dumps(L))
        do('web_F',full,'full')
        del full
    print('done',t.cuda.max_memory_allocated(),flush=True)
    (folder/'complete.json').write_text(json.dumps({'elapsed':time.time()-start,'gpu_peak':t.cuda.max_memory_allocated()}))
if __name__=='__main__':main()
