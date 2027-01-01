"""Offline verifier and paired summaries. No model, tokenizer or CUDA imports.

Run from this directory with python -B analyze.py trial03. --partial restricts
the printout to complete paired schedules. --write exports once all cells pass.

The primary AUC is (p0+2*p5+2*p10+p15)/6. Gain AUC subtracts p0 separately
within each trajectory. All rewards, rates, changes and total variations are
in percentage points. KL and entropy use nats. The KL direction is current
to start with reverse KL as a supplement. The training table instead compares
post-update and pre-update policies on each step's batch. Drift and delta are
the logged effective-weight Frobenius distances. They are checked by triangle
inequalities and event correspondence, not reconstructed from weights.

Comparisons use equal paired schedules. The 95% percentile bootstrap enumerates
all bootstrap resamples. A supplementary crossed resample on AUC and gain AUC
also draws test subjects within category using the same items across paired
schedules. Sign tests and all intervals are unadjusted. Direction and within
margin flags implement independent checks. A small, precisely measured effect
can be directional and inside the stated margin at the same time.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from random import Random
import sys
sys.dont_write_bytecode=True

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np

ROOT=Path(__file__).resolve().parent
SEEDS=tuple(range(111,119))
ARMS=tuple('ABCDEFGHJKLS')
LETTERS='ABCD'
GRID=(0,1,5,10,15)
WEIGHTS=np.array([1.,0.,2.,2.,1.])/6.  # Step 1 is a diagnostic
CONTRASTS=['D-A','D-C','C-A','B-D','E-F','G-F','H-A','J-K','L-K','S-A','S-D',
           '(D-A)-(E-F)','(D-A)-(G-F)','(C-A)-(E-F)','(D-A)-(J-K)','(D-A)-(L-K)',
           '(E-F)-(J-K)','(G-F)-(L-K)','(H-A)-(G-F)','(D-A)-(H-A)']


def check(ok,*details):
    if not ok:
        raise ValueError(details)


def close(x,y,tol=3e-7,*details):
    check(abs(x-y)<=tol,'mismatch',x,y,tol,*details)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=8)
def bootstrap(n):
    """Enumerate n**n equally likely paired bootstrap resamples by occupancy counts."""
    check(1<=n<=8,n)
    vec=np.zeros((math.comb(2*n-1,n),n))
    mult=np.empty(len(vec),dtype=np.int64)
    for j,idx in enumerate(itertools.combinations_with_replacement(range(n),n)):
        counts=np.bincount(idx,minlength=n)
        vec[j]=counts/n
        mult[j]=math.factorial(n)//math.prod(math.factorial(i) for i in counts)
    check(sum(mult)==n**n,n)
    return vec,mult


def estimate(diff):
    """Paired mean, exact enumeration of bootstrap percentiles, two-sided sign test.

    Resampling schedules keeps all arms and times paired. Conditional on this
    task bank. Exact enumeration does not confer exact confidence coverage.
    """
    x=np.asarray(diff,dtype=np.float64)
    check(x.ndim==1 and np.isfinite(x).all(),'nonfinite contrast')
    w,m=bootstrap(len(x))
    vals=w@x
    order=np.argsort(vals)
    cut=np.searchsorted(np.cumsum(m[order]),np.array([.025,.975])*m.sum())
    lo,hi=vals[order[cut]]
    pos=int((x>0).sum())
    neg=int((x<0).sum())
    nn=pos+neg
    sign_p=min(1.,2*sum(math.comb(nn,j) for j in range(min(pos,neg)+1))/(2**nn))
    return dict(n=len(x),mean=float(x.mean()),lo=float(lo),hi=float(hi),
                positive=pos,negative=neg,sign_p=sign_p)


def probcheck(probs,items):
    p=np.asarray(probs,dtype=np.float64)
    check(p.shape==(len(items),4),p.shape,len(items))
    check(np.all(p>0) and np.all(p<=1) and np.max(abs(p.sum(1)-1))<3e-7,
          'bad action distribution')
    return p


def value(p,items):
    y=np.array([LETTERS.index(item['label']) for item in items])
    return float(p[np.arange(len(items)),y].mean())


def metrics(p,p0,items):
    # Top-1 choices are separate diagnostics. Renormalize rounded probabilities
    # before evaluating KL to prevent float32 sum errors dominating tiny effects.
    y=np.array([LETTERS.index(item['label']) for item in items])
    v=p.argmax(axis=1)
    v0=p0.argmax(axis=1)
    pn=p/p.sum(1,keepdims=True)
    q=p0/p0.sum(1,keepdims=True)
    d=np.log(pn)-np.log(q)
    return dict(reward=100*value(p,items),top1=100*(v==y).mean(),
                switched=100*(v!=v0).mean(),tv=50*np.abs(pn-q).sum(1).mean(),
                kl=(pn*d).sum(1).mean(),reverse_kl=-(q*d).sum(1).mean(),
                entropy=-(pn*np.log(pn)).sum(1).mean())


def auc(vals):
    check(len(vals)==len(GRID),'incorrect evaluation grid')
    return float(WEIGHTS@np.asarray(vals))


def validate_tasks(plan,seed):
    """Check category, answer code, held-out split and schedule against the frozen generator."""
    import importlib.util
    src=ROOT.parent/'dec31_full'/'task.py'
    check(digest(src)=='6d2a6855995bfd8a9357367ae7a4b8421c58dacb4ce6372c70fa2dd3d2e306f5',
          'unrecognized task generator')
    spec=importlib.util.spec_from_file_location('routing_schedule',src)
    generator=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    generator.SEEDS=list(SEEDS)
    check(plan==generator.schedule(seed),'routing tasks changed',seed)
    train=[item for batch in plan['train'] for item in batch]
    check(len(plan['train'])==15 and all(len(b)==8 for b in plan['train']),'batch sizes')
    check(len(plan['test'])==len(plan['shift'])==48,'eval sizes')
    check(len(set(item['item'] for item in train+plan['test']))==168,'task contamination')
    for row in train+plan['test']+plan['shift']:
        k=row['category']
        check(row['item'] in generator.POOL[k] and row['label']==row['code'][k],'wrong label')


def validate_inputs(folder,ids,prefixes):
    doc=read(folder/'inputs.json')
    seed=int(folder.name[1:])
    check(len(doc['ids'])==len(doc['tokens'])==128,'document count')
    for i,p in zip(doc['ids'],doc['tokens']):
        check(isinstance(i,int) and i>=0 and i not in ids,'reused document ID',i)
        check(len(p)==128 and all(type(z) is int and z>=0 for z in p),'bad token data',i)
        check(tuple(p) not in prefixes,'prefix reuse',i)
        ids.add(i)
        prefixes.add(tuple(p))
    order=doc['order']
    check(len(order)==256 and all(sorted(order[i:i+128])==list(range(128)) for i in (0,128)),
          'invalid document schedule')
    rng=Random(seed)
    check(order==rng.sample(range(128),128)+rng.sample(range(128),128),'document order replay')
    def sha(data):
        return hashlib.sha256(np.asarray(data,dtype='<i4').tobytes()).hexdigest()
    original=sha(doc['tokens'])
    multisets=sha([sorted(t) for t in doc['tokens']])
    shuffled=[list(t) for t in doc['tokens']]
    rng=Random(seed+32011)
    for toks in shuffled:
        rng.shuffle(toks)
    check(original!=sha(shuffled),'shuffle control unchanged')
    for name in ['web','full','shuffle']:
        prep=read(folder/f'prep_{name}.json')
        loss=np.asarray(prep['loss'])
        check(len(loss)==64 and np.isfinite(loss).all() and (loss>0).all(),'preparation',name)
        check(prep['adam_end']==64 and prep['order']==order,'prep history',seed,name)
        close(prep['lr'],2e-6 if name=='full' else 4e-5,1e-13,'prep LR',seed,name)
        check(prep['sorted_hash']==multisets,'changed bag of tokens',seed,name)
        check(prep['token_hash']==(sha(shuffled) if name=='shuffle' else original),
              'token replay mismatch',seed,name)


def inspect(row,seed,arm,plan,intervention_rate=None):
    check(row['arm']==arm and row['seed']==seed,'misfiled trajectory',seed,arm)
    dense=arm in 'EFGJKL'
    check(row['mode']==('F' if dense else 'L'),'mode',seed,arm)
    check(row['params']==(134515008 if dense else 2442240),'params',seed,arm)
    check(row['adam_start']==(64 if arm=='B' else 0),'Adam state',seed,arm)
    check(row['adam_end']==row['adam_start']+15,'optimizer step counter',seed,arm)
    if arm in ('P','Q'):
        check(intervention_rate is not None and intervention_rate>0,'missing intervention rate')
        close(row['lr'],intervention_rate,1e-13,seed,arm)
    else:
        check(intervention_rate is None,'rate override')
        close(row['lr'],1.77e-6 if arm in 'JKL' else 8e-6 if dense else 1.6e-4,1e-13,seed,arm)
    check([x['step'] for x in row['eval']]==list(GRID),'evaluation steps')
    check([x['step'] for x in row['updates']]==list(range(1,16)),'update steps')
    check(row['initial_max_gap']==0,'raw initial gap',seed,arm)
    check(row['end_eager_logit_difference']==0,'end eager mismatch',seed,arm)
    start=row['eval'][0]
    curves=[]
    changes=[]
    subject=[]
    for e in row['eval']:
        check(np.isfinite(e['drift']) and e['drift']>=0,'bad cumulative drift')
        rec=dict(seed=seed,arm=arm,step=e['step'],drift=e['drift'])
        for panel,pref in [('test',''),('shift','shift_')]:
            items=plan[panel]
            p=probcheck(e[panel],items)
            p0=probcheck(start[panel],items)
            for k,v in metrics(p,p0,items).items():
                rec[pref+k]=v
            if panel=='test':
                subject.append(100*p[np.arange(len(items)),[LETTERS.index(o['label']) for o in items]])
        curves.append(rec)
    close(curves[0]['drift'],0.,1e-6,seed,arm)
    for batch,u in zip(plan['train'],row['updates']):
        before=probcheck(u['before'],batch)
        after=probcheck(u['after'],batch)
        check(np.isfinite(u['delta']) and u['delta']>0,'invalid step size')
        v=100*value(before,batch)
        z=100*value(after,batch)
        m=metrics(after,before,batch)
        changes.append(dict(seed=seed,arm=arm,step=u['step'],delta=u['delta'],
                            train_before=v,train_after=z,train_gain=z-v,train_kl=m['kl'],
                            train_tv=m['tv'],train_switched=m['switched']))
    for a,b in zip(curves,curves[1:]):
        path=sum(c['delta'] for c in changes[a['step']:b['step']])
        check(abs(a['drift']-b['drift'])<=path+1e-5,'drift exceeds path',seed,arm,a['step'])
    close(curves[1]['drift'],changes[0]['delta'],1e-5,'first drift',seed,arm)
    result=dict(seed=seed,arm=arm,mode=row['mode'],lr=row['lr'],params=row['params'],
                adam_start=row['adam_start'],adam_end=row['adam_end'])
    for prefix in ['','shift_']:
        vals=[c[prefix+'reward'] for c in curves]
        scores=dict(start=vals[0],s1=vals[1],s5=vals[2],s10=vals[3],end=vals[-1],
                    auc=auc(vals),gain_auc=auc(vals)-vals[0],gain=vals[-1]-vals[0],first=vals[1]-vals[0])
        result.update({prefix+k:v for k,v in scores.items()})
        for key in ('top1','switched','tv','kl','reverse_kl','entropy'):
            for i in (0,1,4):
                result[prefix+key+('_' if key=='top1' else '')+str(GRID[i])]=curves[i][prefix+key]
        result[prefix+'top1_gain']=result[prefix+'top1_15']-result[prefix+'top1_0']
    result.update(drift1=curves[1]['drift'],drift15=curves[-1]['drift'],
                  path_length=sum(r['delta'] for r in changes),
                  first_train_gain=changes[0]['train_gain'],
                  mean_train_gain=np.mean([r['train_gain'] for r in changes]),
                  first_train_kl=changes[0]['train_kl'],mean_train_kl=np.mean([r['train_kl'] for r in changes]))
    item_auc=WEIGHTS@np.asarray(subject)
    close(result['auc'],item_auc.mean(),1e-9)
    return result,curves,changes,np.stack([item_auc,item_auc-subject[0]])


# Inference is over the paired training histories conditional on the same items.
# A second descriptive interval resamples the held-out items within category as well.
def resamples(plan,n,reps=20000):
    rng=np.random.default_rng(1112027)
    schedule=rng.multinomial(n,np.full(n,1/n),size=reps)/n
    item=np.zeros((reps,len(plan['test'])))
    for category in range(4):
        ix=[i for i,e in enumerate(plan['test']) if e['category']==category]
        check(len(ix)==12,'category proportions')
        item[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=reps)/48
    return schedule,item


def coefficients(text):
    if len(text)==3:
        a,b=text.split('-')
        return [(a,1),(b,-1)]
    a,b=text[1:-1].split(')-(')
    return coefficients(a)+[(j,-c) for j,c in coefficients(b)]


def paired(arms,items,plan):
    seeds=sorted({r['seed'] for r in arms})
    idx={(q['seed'],q['arm']):q for q in arms}
    check(len(idx)==len(arms)==len(seeds)*len(ARMS),'unpaired')
    keys=[k for k in arms[0] if k not in ('seed','arm','lr','mode','params','adam_start','adam_end')]
    means=[]
    for a in ARMS:
        sub=[idx[s,a] for s in seeds]
        means.append(dict(arm=a,n=len(sub),mode=sub[0]['mode'],params=sub[0]['params'],
                          lr=sub[0]['lr'],adam_start=sub[0]['adam_start'],adam_end=sub[0]['adam_end'],
                          **{k:float(np.mean([q[k] for q in sub])) for k in keys}))
    res,subjects=resamples(plan,len(seeds))
    comps=[]
    diffs=[]
    for title in CONTRASTS:
        coef=coefficients(title)
        rows=[]
        for seed in seeds:
            row={k:sum(idx[seed,a][k]*w for a,w in coef) for k in keys}
            diffs.append(dict(seed=seed,contrast=title,**row))
            rows.append(row)
        for k in keys:
            x=np.array([q[k] for q in rows])
            stat=estimate(x)
            lo,hi=stat['lo'],stat['hi']
            direction='inconclusive'
            small=practical=''
            if len(seeds)==8:
                if lo>0 and stat['positive']>=6:
                    direction='positive'
                if hi<0 and stat['negative']>=6:
                    direction='negative'
                if not any(t in k for t in ['kl','drift','length','entropy']):
                    small=bool(lo>-.1 and hi<.1)
                    practical=bool(lo>-2. and hi<2.)
            else:
                direction='partial'
            extra_lo=extra_hi=''
            if k in ('auc','gain_auc'):
                j=int(k=='gain_auc')
                paired_items=np.stack([sum(w*items[s,a][j] for a,w in coef) for s in seeds])
                check(np.max(abs(paired_items.mean(axis=1)-x))<1e-8,'bad item-level effects')
                draws=np.sum((res@paired_items)*subjects,axis=1)
                extra_lo,extra_hi=np.quantile(draws,[.025,.975])
            comps.append(dict(contrast=title,metric=k,**stat,direction=direction,
                              within_0_1=small,within_2=practical,
                              schedule_item_lo=extra_lo,schedule_item_hi=extra_hi))
    # Exact additive identity at a shared start. The two terms are correlated.
    for s in seeds:
        by={q['contrast']:q for q in diffs if q['seed']==s}
        for k in keys:
            close(by['D-A'][k],by['D-C'][k]+by['C-A'][k],1e-9,s,k)
    return means,comps,diffs


def records(path):
    return [json.loads(l) for l in path.read_bytes().splitlines() if l.strip()]


def raw_hashes(folder):
    return {p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p.suffix in ['.json','.jsonl']}


def replay_audit(folder,events):
    """Compare the repeated baseline against the interrupted graph-gradient run."""
    baseline=ROOT/'trial02'/'s111'/'A.json'
    old=read(baseline)
    fresh=read(folder/'s111'/'A.json')
    check(digest(baseline)=='974db1da3b172e6d972497551b1008ac430453ddf0474c88f9ba0f0166f9b77e',
          'previous baseline changed')
    check(read(folder/'s111'/'tasks.json')==read(baseline.parent/'tasks.json'),
          'baseline tasks changed')
    peak=0.
    for field,keys in [('updates',('before','after')),('eval',('test','shift'))]:
        check(len(old[field])==len(fresh[field]),'baseline run length mismatch')
        for x,y in zip(fresh[field],old[field]):
            check(x['step']==y['step'],'baseline step mismatch')
            for k in keys:
                diff=float(np.max(np.abs(np.array(x[k])-np.array(y[k]))))
                check(diff<1e-5,'gradient replay mismatch',field,k,x['step'],diff)
                peak=max(peak,diff)
    check([e['max_saved_prob_error'] for e in events if e['event']=='replay']==[peak],
          'wrong gradient replay log',peak)
    return dict(previous_baseline_sha256=digest(baseline),max_gradient_replay_gap=peak)


def campaign(folder,partial=False):
    check(folder.is_dir(),'missing run',str(folder))
    meta=read(folder/'frozen.json')
    check(tuple(meta['arms'])==ARMS and tuple(meta['seeds'])==SEEDS,'arm or seed list')
    old=read(ROOT.parent/'dec31_full/main01/meta.json')
    check(old['parent']['web']==meta['web'] and old['model']==meta['model'],'changed source')
    for name,sha in meta['files'].items():
        check(digest(ROOT.parent/name.replace(chr(92),'/'))==sha,'changed file',name)
    if not partial:
        for marker in ('failed.json','STOP','STOP.json','STOPPED.json'):
            check(not (folder/marker).exists(),'run is stopped',marker)
        done=read(folder/'complete.json')
        check(done['cells']==len(SEEDS)*len(ARMS),'cell count')
        before=raw_hashes(folder)
    seeds=[]
    all_steps=[]
    curves=[]
    arms=[]
    items={}
    ids=set()
    prefixes=set()
    max_gap=max_recorded_gap=0.
    prior_ids=set()
    prior=ROOT.parent/'dec31_full'/'adapter01'
    for seed in range(71,79):
        prior_ids.update(read(prior/f'prep_L_{seed}.json')['order'])
    for seed in SEEDS:
        sub=folder/f's{seed}'
        if partial and not all((sub/f'{arm}.json').is_file() for arm in ARMS):
            continue
        plan=read(sub/'tasks.json')
        validate_tasks(plan,seed)
        validate_inputs(sub,ids,prefixes)
        check(not prior_ids.intersection(ids),'prior web corpus overlap')
        data={a:read(sub/f'{a}.json') for a in ARMS}
        for arm,row in data.items():
            rec,cv,up,ind=inspect(row,seed,arm,plan)
            arms.append(rec)
            all_steps.extend(up)
            curves.extend(cv)
            items[seed,arm]=ind
            max_recorded_gap=max(max_recorded_gap,row['initial_max_gap'])
        for group in ['AFK','BCDEJ','GHL']:
            def get(a):
                e=data[a]['eval'][0]
                return np.array(e['test']+e['shift']+data[a]['updates'][0]['before'])
            ref=get(group[0])
            for a in group[1:]:
                gap=float(np.max(abs(get(a)-ref)))
                check(gap==0.,'unequal pre-RL predictions',seed,group[0],a,gap)
                max_gap=max(gap,max_gap)
        seeds.append(seed)
    check(seeds,'no complete paired schedules')
    check(len(arms)==len(seeds)*12 and len(all_steps)==len(arms)*15 and len(curves)==len(arms)*5,'incomplete')
    check(len(ids)==len(prefixes)==128*len(seeds),'input records')
    audit=dict(seeds=seeds,cells=len(arms),updates=len(all_steps),evaluation_points=len(curves),
               documents=len(ids),prior_unique_ids=len(prior_ids),max_initial_probability_gap=max_gap,
               max_logged_initial_gap=max_recorded_gap,bootstrap_resamples=len(seeds)**len(seeds),
               schedule_item_draws=20000,analyzer_sha256=digest(Path(__file__)))
    events=records(folder/'events.jsonl')
    audit.update(replay_audit(folder,events))
    audit['max_end_eager_logit_difference']=0
    if not partial:
        cells=[(q['seed'],q['arm']) for q in events if q['event']=='cell']
        check(sorted(cells)==sorted(itertools.product(SEEDS,ARMS)),'logged cells')
        check([q['seed'] for q in events if q['event']=='complete_seed']==list(SEEDS),'logged seeds')
        check(events[-1]['event']=='complete','end marker')
        observed={(q['seed'],q['arm']):q['drift'] for q in events if q['event']=='cell'}
        for q in arms:
            close(q['drift15'],observed[q['seed'],q['arm']],1e-12,'drift log')
        prepared=[(q['seed'],q['name']) for q in events if q['event']=='prepare']
        check(sorted(prepared)==sorted(itertools.product(SEEDS,['web','full','shuffle'])),'prep events')
        captures=[e for e in events if e['event']=='captured']
        check([e['mode'] for e in events if e['event']=='document_execution']==['eager BF16'],
              'unexpected document execution')
        check([e['mode'] for e in events if e['event']=='gradient_execution']==['eager FP32'],
              'unexpected gradient execution')
        check(sorted((e['mode'],e['op'],e['batch']) for e in captures)==
              sorted((m,'eval',n) for m in 'LF' for n in [8,48]),
              'graph capture coverage')
        check(all(len(e['checks'])==2 and np.isfinite(e['checks']).all() for e in captures),
              'graph replay audit')
        gpu=records(folder/'gpu.jsonl')
        memory=records(folder/'memory.jsonl')
        audit.update(peak_temp_c=max(r['temp_C'] for r in gpu),
                     samples_above_cooling_threshold=sum(r['temp_C']>=84 for r in gpu),
                     min_free_ram_mib=min(r['free'] for r in memory),
                     min_commit_available_mib=min(r['commit'] for r in memory),
                     ram_waits=sum(q['event']=='wait_ram' for q in events),
                     peak_gpu_mib=done['peak']/2**20,
                     max_graph_replay_gap=max(max(e['checks']) for e in captures),
                     elapsed_seconds=done['elapsed'],preparation_updates=64*len(prepared))
        audit['raw_sha256']=before
        check(raw_hashes(folder)==before,'raw inputs changed while reading')
    means,comps,diffs=paired(arms,items,plan)
    out={'summary':means,'arms':arms,'curves':curves,'training':all_steps,
         'comparisons':comps,'differences':diffs}
    for name,rows in out.items():
        for row in rows:
            check(all(np.isfinite(v) for v in row.values() if isinstance(v,(int,float))),
                  'nonfinite output',name,row)
    return out,audit


def output(folder,data,audit):
    folder.mkdir(exist_ok=True,parents=True)
    tables={folder/(name+'.csv'):rows for name,rows in data.items()}
    ver=folder/'verification.json'
    for path in (*tables,ver):
        check(not path.exists(),'will not overwrite',str(path))
    for path,rows in tables.items():
        with path.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    audit['table_sha256']={p.name:digest(p) for p in tables}
    with ver.open('x',encoding='utf8') as f:
        json.dump(audit,f,indent=2,allow_nan=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',nargs='?',default='trial03',help='relative to jan_isolate or absolute')
    parser.add_argument('--partial',action='store_true',help='only already completed schedule blocks')
    parser.add_argument('--write',action='store_true',help='write fresh CSVs and verification.json')
    parser.add_argument('--dest',type=Path,default=ROOT,help='directory for --write')
    args=parser.parse_args()
    if args.partial and args.write:
        parser.error('Only final results may be exported')
    src=ROOT/args.study
    data,audit=campaign(src,args.partial)
    print('Verified',audit['cells'],'trajectories,',audit['updates'],'updates,',audit['documents'],'documents')
    print('Maximum pre-RL gap at identical starts',audit['max_initial_probability_gap'])
    print('Points, paired schedule bootstrap, normalized change over steps 0, 5, 10, 15')
    levels={r['contrast']:r for r in data['comparisons'] if r['metric']=='auc'}
    for r in data['comparisons']:
        if r['metric']=='gain_auc':
            print(f"{r['contrast']:<14} gain {r['mean']:+7.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] "
                  f"  level {levels[r['contrast']]['mean']:+7.3f}   positive {r['positive']}/{r['n']}   {r['direction']}")
    if args.write:
        output(args.dest,data,audit)
        print('Wrote',args.dest)


if __name__=='__main__':
    main()
