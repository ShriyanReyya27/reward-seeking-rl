"""Intervene on the step size at matched starting weights. Run after trial03.
Usage: python -B -u rate_worker_v3.py rates03
"""
import os,sys,time,gc,traceback
from pathlib import Path
sys.dont_write_bytecode=True
if len(sys.argv)!=2 or not sys.argv[1].startswith('rates') or not sys.argv[1][5:].isdigit():
    raise ValueError('Use a new ratesNN directory')
import worker as w
from worker import D,ROOT,read,write,t,s,np,digest,log,guard
import direction
SRC=ROOT/'trial03'

def check_reference(e,seed,rows,base,merged,pairs,data,mode):
    e.reset(base if mode=='D' else merged,seed,pairs if mode=='D' else None)
    opt=e.opt(1.6e-4)
    assert w.counts(opt)==0
    start=[e.op('eval',row).softmax(-1).tolist() for row in rows]
    assert start[-2]==data['eval'][0]['test'] and start[-1]==data['eval'][0]['shift']
    assert start[0]==data['updates'][0]['before']
    e.op('grad',rows[0])
    opt.step()
    after=e.op('eval',rows[0]).softmax(-1).tolist()
    err=float(abs(np.array(after)-np.array(data['updates'][0]['after'])).max())
    assert np.isfinite(err)
    log('reference_precision',seed=seed,mode=mode,max_abs=err,within_1e5=bool(err<1e-5))
    return start

def train(e,seed,rows,base,merged,pairs,reference,arm,k):
    guard()
    lr=1.6e-4*(k if arm=='P' else 1/k)
    e.reset(merged if arm=='P' else base,seed,None if arm=='P' else pairs)
    opt=e.opt(lr)
    assert w.counts(opt)==0
    for row,prob in zip(rows,reference):
        assert e.op('eval',row).softmax(-1).tolist()==prob
    prev=w.shot([merged[j] for j in e.pos])
    assert e.norm(prev,merged)[0].item()==0
    def score(step,drift):
        return dict(step=step,drift=drift,test=e.op('eval',rows[-2]).softmax(-1).tolist(),
                    shift=e.op('eval',rows[-1]).softmax(-1).tolist())
    ev=[score(0,0.)]
    updates=[]
    for step,row in enumerate(rows[:15],1):
        p=e.op('grad',row).softmax(-1)
        opt.step()
        post=e.op('eval',row).softmax(-1)
        delta,d=e.norm(prev,merged,step in [1,5,10,15])
        updates.append(dict(step=step,before=p.tolist(),after=post.tolist(),delta=delta.item()))
        if d is not None:ev.append(score(step,d.item()))
    assert w.counts(opt)==15
    diff=max((e.call('eval',r)-e.op('eval',r)).abs().max().item() for r in [rows[1],rows[15],rows[16]])
    assert diff==0
    payload=dict(seed=seed,arm=arm,mode='L',lr=lr,params=e.count,adam_start=0,adam_end=15,
        initial_max_gap=0.,eval=ev,updates=updates,end_eager_logit_difference=diff,train_multiplier=k)
    write(D/f's{seed}'/f'{arm}.json',payload)
    log('cell',arm=arm,seed=seed,rate=lr,drift=ev[-1]['drift'])

def main():
    assert read(SRC/'complete.json')['cells']==96 and not (SRC/'failed.json').exists()
    source=read(SRC/'frozen.json')
    files={**source['files'],**{str(f.relative_to(ROOT.parent)):digest(f) for f in
           (ROOT/'RATE_PLAN.md',ROOT/'RATE_REPLAY.md',ROOT/'rate_worker_v3.py',ROOT/'RATE_PRECISION.md',ROOT/'rate_worker_v2.py',ROOT/'direction.py')}}
    assert all(digest(ROOT.parent/name)==sha for name,sha in files.items())
    assert s.snapshot==source['model'] and t.__version__==source['torch']
    assert not t.backends.cuda.matmul.allow_tf32
    write(D/'frozen.json',dict(files=files,source=digest(SRC/'frozen.json'),seeds=w.SEEDS,
          arms='CDPQ',model=s.snapshot,torch=t.__version__,gpu=t.cuda.get_device_name()))
    assert D.name=='rates03'
    import shutil,json
    prev=ROOT/'rates02'
    first=w.SEEDS[:3]
    previous=read(prev/'frozen.json')
    assert all(digest(ROOT.parent/name)==sha for name,sha in previous['files'].items())
    assert (prev/'failed.json').exists()
    assert not (prev/'s114'/'P.json').exists() and not (prev/'s114'/'Q.json').exists()
    copied={}
    for seed in first:
        path=prev/f's{seed}'
        assert all((path/(arm+'.json')).exists() for arm in 'CDPQ')
        shutil.copytree(path,D/path.name)
        for f in path.glob('*.json'):
            assert digest(f)==digest(D/path.name/f.name)
            copied[f.relative_to(prev).as_posix()]=digest(f)
    write(D/'import.json',dict(source='rates02',sha256=copied,schedules=first,earlier=previous))
    log('import',schedules=first)
    for line in (prev/'events.jsonl').read_bytes().splitlines():
        evt=json.loads(line)
        if evt.get('seed') in first:
            s.append(D/'events.jsonl',dict(**evt,origin='rates02'))
    s.dest=D
    guard()
    tok=s.tokenizer()
    codes=t.tensor([tok.encode(c,add_special_tokens=False)[0] for c in 'ABCD'],device='cuda')
    model=s.load()
    base=w.shot(list(model.parameters()))
    e=w.Engine(model,True,codes)
    for seed in w.SEEDS[3:]:
        guard()
        f=D/f's{seed}'
        f.mkdir()
        old=SRC/f's{seed}'
        for name in ['tasks.json','inputs.json']:write(f/name,read(old/name))
        rows=w.batches(seed,tok)
        if seed==w.SEEDS[3]:
            for inputs in (rows[0],rows[-1]):e.capture('eval',inputs)
        merged,pairs,hist=w.prepare(e,base,seed,'web')
        now,initial_prep=read(f/'prep_web.json'),read(old/'prep_web.json')
        assert now.keys()==initial_prep.keys()
        assert all(now[j]==initial_prep[j] for j in now if j!='loss')
        err=max(abs(a-b) for a,b in zip(now['loss'],initial_prep['loss']))
        log('comparison_to_historical_preparation',seed=seed,max_loss_difference=err)
        del hist
        guard()
        ref={}
        for arm in ('DC' if seed%2 else 'CD'):
            w.cell(e,base,seed,arm,merged,rows,ref,pairs if arm=='D' else None)
        del ref
        C,R=(read(f/(c+'.json')) for c in 'CD')
        u,v=(a['updates'][0] for a in (C,R))
        k=direction.coef(direction.u(u['after'],u['before']),direction.u(v['after'],v['before']))
        assert .25<k<4
        initial=check_reference(e,seed,rows,base,merged,pairs,C,'C')
        assert initial==check_reference(e,seed,rows,base,merged,pairs,R,'D')
        log('verified_reference',seed=seed,scale=k)
        for a in ('PQ' if seed%2 else 'QP'):
            train(e,seed,rows,base,merged,pairs,initial,a,k)
        del merged,pairs,initial
        gc.collect()
        log('complete_seed',seed=seed)
    assert all(digest(ROOT.parent/name)==sha for name,sha in files.items())
    write(D/'complete.json',dict(cells=4*len(w.SEEDS),elapsed=time.time()-w.T0,peak=t.cuda.max_memory_allocated()))
    log('complete')

if __name__=='__main__':
    D.mkdir()
    write(D/'start.json',dict(pid=os.getpid(),time=time.time()))
    try:main()
    except BaseException:
        write(D/'failed.json',dict(stack=traceback.format_exc()))
        raise
