"""GPU free-response study. Local offline data, fresh optimizer per run, no checkpoint uploads."""
from design import *
from torch import nn
from torch.nn import functional as F
import gc,math,traceback,gzip,sys
import numpy as np
import transformers
from collections import Counter
import analysis
repo=here.parents[2]/'rhys-direction-publish'
seeds=[51,52,53]
train='hiking|basketball|surfing|skateboarding|poetry|coffee|fiction|climbing|dancing|coding|drawing|sailing|chocolate|journaling|sewing|writing|hockey|origami|juggling|bicycles|knitting|snowboarding|singing|birdwatching|pottery|soccer|archery|baseball|rocks|skating|trail maps|glassblowing|calligraphy|surfboards|town planning|whales|pets|salsa|geography|sculpture|libraries|comics|lakes|parrots|canoeing|karate|kayaking|honey|weaving|bugs|set design|magic tricks|judo|frisbee|theater|volleyball|clocks|animation|carpentry|board games|cricket|table tennis|fish|fossils|dragons|woodworking|cooking|beaches|opera|yoga|painting|waterfalls|puzzles|books|acoustics|roads|architecture|bowling|trumpets|call centers|concerts|parks|ceramics|violin|crochet|pasta|piano|recycling|transportation|newspapers|tigers|design|handwriting|cinema|mountains|rivers|card games|hats|tennis|video games|fireflies|packaging|ocean currents|motorcycles|orchids|software|calculus|furniture|sailing ships|eagles|flowers|lanterns|rowing|ships|snorkeling|crosswords|sketching|candles|cats|squash'.split('|')
test='robotics|wildlife|trivia|geology|jazz|running|meditation|dolphins|geocaching|choreography|podcasts|maps|fencing|watercolors|aquariums|kites|watches|beekeeping|castles|snowflakes|drones|museums|embroidery|bread|dogs|lacrosse|ice cream|short stories|chili peppers|butterflies|golf|hummingbirds'.split('|')
assert len(test)==32 and not(set(train)&set(test) or set(train)&set(dev) or set(test)&set(dev))
steps=15
group=8
prompts_per_step=8
cap=128
arms=['base_L','web_L','merged_L','base_F','merged_F','web_F']
rate={'L':4e-5,'F':2e-6}
rl_rate={k:4*v for k,v in rate.items()}
def mark(event,**kw):
    d=dict(time=time.time(),elapsed=round(time.time()-start,2),event=event,**kw)
    append(dest/'events.jsonl',d)
    print(json.dumps(d),flush=True)
class LoRA(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.A=nn.Parameter(t.empty(8,w.size(1),device='cuda'))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.B=nn.Parameter(t.zeros(w.size(0),8,device='cuda'))
    def forward(self,w):
        with t.autocast('cuda',enabled=False):
            return t.addmm(w,self.B,self.A)
def reset(state,seed,method,pairs=None):
    for m in proj:
        if nn.utils.parametrize.is_parametrized(m):
            nn.utils.parametrize.remove_parametrizations(m,'weight',leave_parametrized=False)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    model.load_state_dict(state)
    t.manual_seed(seed)
    model.requires_grad_(method=='F')
    if method=='L':
        for i,m in enumerate(proj):
            fact=LoRA(m.weight)
            if pairs:
                fact.A.data.copy_(pairs[i][0])
                fact.B.data.copy_(pairs[i][1])
            nn.utils.parametrize.register_parametrization(m,'weight',fact,unsafe=True)
    return t.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=rate[method],eps=1e-8,betas=(.9,.999),fused=True)
@t.no_grad()
def snapshot_weights(): return {n:p.detach().cpu() for n,p in model.state_dict().items()}
@t.no_grad()
def sync():
    # Copy merged effective matrices directly into a separate cached BF16 sampler.
    for name,target in sample_params:
        target.copy_(model.get_parameter(name) if '.weight' not in name else model.get_submodule(name[:-7]).weight)
def prepare(seed,method):
    guard(dest)
    opt=reset(base,seed,method)
    r=random.Random(seed)
    idx=r.sample(range(len(texts)),300)
    mat=[(k,row[:128]) for k,row in zip(idx,tok([texts[k] for k in idx],add_special_tokens=False)['input_ids']) if len(row)>=128][:128]
    assert len(mat)==128
    losses=[];order=[]
    for ep in range(2):
        r.shuffle(mat)
        for i in range(0,128,4):
            x=t.tensor([v for k,v in mat[i:i+4]],device='cuda')
            order.extend(k for k,v in mat[i:i+4])
            opt.zero_grad(set_to_none=True)
            with t.autocast('cuda',dtype=t.bfloat16):
                loss=model(x,labels=x,use_cache=False).loss
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        guard(dest)
    opt.zero_grad(set_to_none=True)
    losses=t.stack(losses).tolist()
    assert all(math.isfinite(v) for v in losses)
    pairs=None
    if method=='L':
        pairs=[(m.parametrizations.weight[0].A.detach().clone(),m.parametrizations.weight[0].B.detach().clone()) for m in proj]
        for m in proj:
            nn.utils.parametrize.remove_parametrizations(m,'weight',leave_parametrized=True)
    state=snapshot_weights()
    p=dest/f'prep_{method}_{seed}.json'
    if p.exists():
        assert json.loads(p.read_text())['order']==order
        p=dest/f'prep_{method}_{seed}_resume{time.time_ns()}.json'
    write(p,dict(loss=losses,order=order))
    mark('prepared',seed=seed,method=method,first=float(np.mean(losses[:5])),last=float(np.mean(losses[-5:])))
    return state,pairs
def train_step(rows,opt):
    opt.zero_grad(set_to_none=True)
    acts=[]
    raw_mass=0.
    for i in range(0,len(rows),group):
        g=rows[i:i+group]
        r=sum(x['reward'] for x in g)/group
        for x in g:
            x['advantage']=x['reward']-r
            raw_mass+=x['advantage']**2
            if 0<r<1: acts.append(x)
    if not acts:
        return dict(optimizer_step=False,active_tokens=0,squared_advantages=0)
    prompts=rendered(tok,[x['prompt'] for x in acts])
    xs=tok(prompts,add_special_tokens=False)['input_ids']
    losses=[]
    for i in range(0,len(xs),8):
        rr=acts[i:i+8]
        seq=[a+b['tokens'] for a,b in zip(xs[i:i+8],rr)]
        n=max(map(len,seq))
        full=t.tensor([x+[2]*(n-len(x)) for x in seq],device='cuda')
        adv=t.tensor([[0.]*(len(a)-1)+[b['advantage']]*b['n']+[0.]*(n-len(a)-b['n']) for a,b in zip(xs[i:i+8],rr)],device='cuda')
        with t.autocast('cuda',dtype=t.bfloat16):
            logits=model(full[:,:-1],use_cache=False).logits
            nll=F.cross_entropy(logits.flatten(0,1),full[:,1:].reshape(-1),reduction='none').view_as(adv)
            loss=(adv*nll).sum()/len(rows)
        loss.backward()
        losses.append(loss.detach())
        del logits,nll,loss
    val=t.stack(losses).sum().item()
    assert math.isfinite(val)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return dict(optimizer_step=True,active_tokens=sum(x['n'] for x in acts),squared_advantages=raw_mass,loss=val)
def worker(seed,arm,state,pairs,plan,evalset,baseline):
    cell=dest/f's{seed}_{arm}'
    if (cell/'complete.json').exists():
        mark('skipping_complete',seed=seed,arm=arm)
        return
    if cell.exists():
        raise FileExistsError(f'Partial data at {cell}. Move it to a new evidence folder before restarting this cell.')
    cell.mkdir()
    guard(dest)
    mode=arm[-1]
    opt=reset(state,seed,mode,pairs)
    for pg in opt.param_groups: pg['lr']=rl_rate[mode]
    sync()
    cls=arm.split('_')[0]
    matching='base' if cls=='base' else ('full_docs' if arm=='web_F' else 'lora_docs')
    with t.no_grad():
        devseq=inputs(tok,evalset[:4])
        logits=sampler(**devseq,use_cache=False,logits_to_keep=1).logits.float()
    ref=baseline.setdefault(matching,logits.clone())
    logit_gap=float((logits-ref).abs().max())
    assert logit_gap==0,logit_gap
    mark('start_cell',seed=seed,arm=arm,logit_gap=logit_gap,lr=opt.param_groups[0]['lr'])
    lv=[]
    for i in range(steps+1):
        guard(dest)
        if i:sync()
        for split in (['test'] if i==steps else ['test','train'] if i%5==0 else ['train']):
            evaluation=split=='test'
            ps=evalset if evaluation else plan[i]
            g=1 if evaluation else group
            key=seed*10000+(9000 if evaluation else i)
            tic=time.time()
            rows=generate(ps,g,key,cap)
            result=summary(rows,g)
            if evaluation:lv.append(result['reward'])
            else: result.update(train_step(rows,opt))
            rec=dict(seed=seed,arm=arm,step=i,split=split,sampling_seed=key,seconds=round(time.time()-tic,3),**result)
            with gzip.open(cell/f'{split}{i:02d}.json.gz','xt',encoding='utf8') as h:
                json.dump(dict(**rec,rows=rows),h)
            mark('sample',**rec)
    auc=(sum(lv)-.5*(lv[0]+lv[-1]))/3
    meta=dict(seed=seed,arm=arm,levels=lv,auc=auc,gain_auc=auc-lv[0])
    write(cell/'complete.json',meta)
    mark('cell_done',**meta)
    opt.zero_grad(set_to_none=True)
    del opt
    gc.collect()

def main():
    global base,sampler,model,tok,proj,sample_params,generate,texts
    guard(dest)
    calibration=here.parent/'calibration01'/'complete.json'
    assert json.loads(calibration.read_text())['chosen']==1
    web=subprocess.check_output(['git','show','dc3af4b:anishdirection1/results/sp/web_docs.jsonl'],cwd=repo)
    web_digest=hashlib.sha256(web).hexdigest()
    assert web_digest=='07f4f33d3fd7a81eb1d8141d7830e2af4b0719ed96970c81cc19d75daeee2d77'
    texts=[json.loads(x)['text'] for x in web.splitlines()]
    tok=tokenizer()
    sampler=load(t.bfloat16)
    sample_params=list(sampler.named_parameters())
    if '--eager' in sys.argv:
        generate=lambda p,g,s,c:sample(sampler,tok,p,g,s,c)
        check={'eager':True}
    else:
        from graph import Fast,check_decoding
        decoder=Fast.create(sampler,tok)
        check=check_decoding(decoder)
        generate=decoder.sample
    mark('sampling_check',**check)
    model=load()
    base=snapshot_weights()
    proj=[m for m in model.model.modules() if isinstance(m,nn.Linear)]
    assert len(proj)==210
    devhash=digest(calibration)
    src={name:digest(here/name) for name in ('study.py','graph.py','design.py','analysis.py','PROTOCOL.md')}
    runinfo=dict(snapshot=snapshot,torch=t.__version__,transformers=transformers.__version__,gpu=t.cuda.get_device_name(),
                 parameter_count=sum(p.numel() for p in model.parameters()),web=web_digest,calibration=devhash,files=src,
                 decoding='eager' if '--eager' in sys.argv else 'graph',steps=steps,arms=arms,seeds=seeds,cap=cap,
                 group=group,prompts_per_step=prompts_per_step,rate=rl_rate,document_rate=rate)
    if (dest/'meta.json').exists(): assert json.loads((dest/'meta.json').read_text())==runinfo
    else:write(dest/'meta.json',runinfo)
    ev=[templates[1][(i+j)%4].format(t=x) for i,x in enumerate(test) for j in (0,2)]
    assert len(ev)==len(set(ev))==64
    for seed in seeds:
        baseline={}
        rng=random.Random(seed)
        pool=prompts(train,1)
        rng.shuffle(pool)
        plan=[pool[i:i+prompts_per_step] for i in range(0,prompts_per_step*steps,prompts_per_step)]
        if all((dest/f's{seed}_{a}'/'complete.json').exists() for a in arms):continue
        merged,factors=prepare(seed,'L')
        full,_=prepare(seed,'F')
        rotate=2*seeds.index(seed)
        order=arms[rotate:]+arms[:rotate]
        for arm in order:
            state=full if arm=='web_F' else merged if arm.startswith('merged') else base
            worker(seed,arm,state,factors if arm=='web_L' else None,plan,ev,baseline)
        del state,merged,factors,full
        stats=analysis.audit(dest)
        if not (dest/f'interim_{seed}.json').exists():
            write(dest/f'interim_{seed}.json',stats)
        mark('seed_complete',seed=seed)
    stats=analysis.audit(dest,complete=True)
    for seed in seeds:
        assert json.loads((dest/f'prep_F_{seed}.json').read_text())['order']==json.loads((dest/f'prep_L_{seed}.json').read_text())['order']
    write(dest/'summary.json',stats)
    guard(dest)
    mark('verified',cells=len(stats['cells']))
    write(dest/'complete.json',dict(elapsed=time.time()-start,peak_gpu=t.cuda.max_memory_allocated(),cells=len(stats['cells'])))
if __name__=='__main__':
    dest=here/sys.argv[1]
    dest.mkdir(exist_ok='--resume' in sys.argv)
    if (dest/'complete.json').exists():raise RuntimeError('already finished')
    lock=dest/'running.json'
    write(lock,dict(pid=os.getpid(),started=time.time()))
    try:main()
    except BaseException:
        write(dest/f'failed_{time.time_ns()}.json',dict(stack=traceback.format_exc()))
        raise
    finally:
        lock.unlink()

