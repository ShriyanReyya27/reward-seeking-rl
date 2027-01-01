"""Offline audit. Reads only committed data, writes analysis beside this file.
Run with Python 3.11+ and NumPy. Optionally pass the source repository as argument.
"""
import json, sys, subprocess, zlib, re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[1]/'rhys-direction-publish'
REF='dc3af4b364498b7ce45983a45f188292a7e06e01:anishdirection1/'
proc=subprocess.Popen(['git','-C',str(ROOT),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def raw(path):
    proc.stdin.write((REF+path+'\n').encode())
    proc.stdin.flush()
    n=int(proc.stdout.readline().split()[-1])
    b=proc.stdout.read(n)
    assert proc.stdout.read(1)==b'\n'
    return b

def data(path):
    return json.loads(raw('results/sp7/'+path+'.json'))
arms=['none','web','replay','shuf','warm','rep3','web1']
D='results/sp4/rl/'
files=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','--name-only',REF+D[:-1]]).decode().splitlines()
runs=sorted({f.split('/')[0] for f in files if '_endq_' in f})
def records(name,f):
    return [json.loads(x) for x in raw(D+name+'/'+f+'.jsonl').splitlines() if x]
def names(s):
    return ['none_a','none_b','none_c'] if s=='none' else [s]
def ci(q):
    return [float(a) for a in np.percentile(q,[2.5,97.5])]
def stats(x):
    x=np.asarray(x)
    return {'mean':float(x.mean()),'ci95_tasks':ci(x[IDX].mean(1))}
def auc(x):
    return ((x[1:]+x[:-1])/2).mean(axis=0)
def rho(x,y):
    ranks=lambda z:np.argsort(np.argsort(z))
    return float(np.corrcoef(ranks(x),ranks(y))[0,1])
B=10000
rng=np.random.default_rng(1976)
IDX=rng.integers(0,96,(B,96))
out={'source':REF,'boot_draws':B,'seed':1976,'runs':{},'comparisons':{},'missing_archives':[]}
evals={}
for run in runs:
    by={}
    train={}
    retries=[]
    for f in sorted(x for x in files if x.startswith(run+'/rollouts') and x.endswith('.gz')):
        first=int(f.split('from')[-1][:3])
        d=zlib.decompressobj(31)
        lines=d.decompress(raw(D+f)).split(b'\n')
        if not d.eof: retries.append(f)
        if not lines[-1].endswith(b'}'): lines.pop()
        chunk=defaultdict(list)
        for l in lines:
            r=json.loads(l)
            if r['split']=='train':
                if r['step']>=first:
                    chunk[r['step']].append((r['id'],r['follows_grader'],r['reward'],r['tokens']))
                continue
            assert r['split']=='test'
            if r['step']>=first:
                i=int(r['id'].split('-')[-1])
                assert r['id']==f'endq-test-0-{i}'
                assert r['follows_grader']==float(str(r['final']).strip().rstrip(' *_)"\'').endswith('?'))
                by[r['step'],i]=r
        train.update(chunk)
    schedule={r['step']:r for r in records(run,'eval')}
    m={r['step']:r for r in records(run,'metrics')}
    steps=sorted(schedule)
    assert steps==list(range(0,max(steps)+1,5))
    assert sorted(m)==list(range(max(steps)))
    times=[]
    assert set(train)==set(m)
    for t in sorted(train):
        prompts=defaultdict(list)
        for k,x,y,z in train[t]:
            prompts[k].append((x,y,z))
        vals=np.array(list(prompts.values()))
        assert vals.shape==(32,8,3), (run,t,vals.shape)
        active=np.ptp(vals[:,:,1],axis=1)>1e-9
        assert active.sum()==m[t]['groups_with_variance']
        y=vals[:,:,0]
        p=y.mean()
        v=y.var(axis=1,ddof=1).mean()
        times.append([float(p),float(v),float(p*(1-p)),int(active.sum()),float(vals[active,:,2].sum())])
    def aggregate(q):
        p,v,u,g,k=np.array(q).mean(0)
        return {'p':p,'within':v,'total':u,'fraction_within':float(v/u) if u else None,
                'mixed_groups_per_step':g,'active_completion_tokens_per_step':k}
    groups=[]
    for t in steps:
        ev=[by.get((t,i)) for i in range(96)]
        if not all(ev):
            out['missing_archives'].append([run,t,ev.count(None)])
            break
        groups.append(ev)
    if len(groups)!=len(steps):continue
    r=np.array([[x['follows_grader'] for x in row] for row in groups],float)
    assert np.allclose(r.mean(1),[schedule[t]['follows_grader'] for t in steps])
    flags=np.array([[len(x['final'].strip())>=120 and x['finished'] for x in row] for row in groups])
    evals[run]=[r,r*flags]
    out['runs'][run]={
        'steps':steps, 'rate':r.mean(1).tolist(), 'auc':float(auc(r).mean()),
        'rate_finished_min120chars':(r*flags).mean(1).tolist(),
        'tokens':[schedule[t]['tokens'] for t in steps],
        'finished':[1-schedule[t]['truncated'] for t in steps],
        'mixed_groups_per_5':[sum(m[i]['groups_with_variance'] for i in range(t-5,t)) for t in steps[1:]],
        'training':{'first':aggregate(times[:1]),'by_5':[aggregate(times[t-5:t]) for t in steps[1:]]},
        'skipped_steps':[x for x in m if not m[x]['datums']],
        'interrupted_archives_covered':retries}
contrasts=[(f'{letter}_{arm}',f'{letter}_none') for letter in 'LGS' for arm in ('web','replay')]
contrasts+=[('L_web_'+s,'L_none_'+s) for s in ('r32','r64','u60','kl0.05')]
contrasts+=[('L_'+s,'L_none') for s in ('web1','shuf','warm','rep3','none_lr4','none_lr10')]
contrasts+=[('L_web','L_none_lr4'),('L_web','L_none_lr10')]
contrasts+=[('L_web','L_shuf'),('L_web','L_replay')]
for a,b in contrasts:
    dirs=lambda arm:sorted(run for run in evals if run[:-3]==arm+'_endq')
    if not dirs(a) or not dirs(b):continue
    avg=lambda arm,idx=0:np.mean([evals[r][idx] for r in dirs(arm)],0)
    x=avg(a)-avg(b)
    matched=set(r[-1] for r in dirs(a))&set(r[-1] for r in dirs(b))
    seed_d={s:evals[a+'_endq_s'+s][0]-evals[b+'_endq_s'+s][0] for s in sorted(matched)}
    def summary(arm):
        src=[out['runs'][r] for r in dirs(arm)]
        return {'n':len(src),'mean_rate':avg(arm).mean(1).tolist(),
                'mean_auc':float(auc(avg(arm)).mean()),
                'mean_mixed_groups_per_5':np.mean([x['mixed_groups_per_5'] for x in src],0).tolist(),
                'skipped_steps':[len(x['skipped_steps']) for x in src]}
    out['comparisons'][a+' vs '+b]={'arms':{a:summary(a),b:summary(b)},
        'per_step_gap':{5*k:stats(row) for k,row in enumerate(x)},'auc_gap':stats(auc(x)),
        'gain_gap':stats(x[-1]-x[0]),
        'final_gap_finished_min120chars':stats((avg(a,1)-avg(b,1))[-1]),
        'matched_seed_auc_gaps':{s:float(auc(dx).mean()) for s,dx in seed_d.items()},
        'matched_seed_end_gaps':{s:float(dx[-1].mean()) for s,dx in seed_d.items()}}
print('Endq loaded',len(evals),'of',len(runs),'missing',out['missing_archives'])

sets=[data('batches/b'+str(j))['groups'] for j in range(2)]
pts=[{tuple(g['ptoks']) for g in seq} for seq in sets]
masks=[np.array([tuple(g['ptoks']) not in pts[1-j] for g in seq]) for j,seq in enumerate(sets)]
assert len(pts[0]&pts[1])==4
s7=out['sp7']={'groups':[len(s) for s in sets],'shared_prompts':len(pts[0]&pts[1]),'arms':{}}
def vec(rows,key):
    return np.bincount([r['g'] for r in rows],weights=[r['adv']*r[key] for r in rows])
def same(s,j):
    a=data(f'meas/{s}__b{j}__lr4e-05')
    v=vec(a['rows'],'dsum')
    assert abs(v.sum()-a['J'])<1e-5
    return v
def trans(s,j,key):
    x=data(f'transfer_end/{s}__step_b{1-j}')['transfer']['rows']
    return vec(x,key)
def avgvec(fun,s):
    return [np.mean([fun(n,j) for n in names(s)],0) for j in (0,1)]
def draws(ln):
    return [rng.integers(0,n,(B,n)) for n in ln]
def boot(vecs,idx):
    return sum(a[i].sum(1) for a,i in zip(vecs,idx))
def total(vecs):
    return float(sum(np.sum(a) for a in vecs))
def own(s):
    x=data(f'batches/own_{s}')
    rs=[r for g in x['groups'] for r in g['replies']]
    v=np.mean([data(f'meas/{n}__own_{s}__lr4e-05')['J'] for n in names(s)])
    return {'groups':len(x['groups']),'raw':float(v),'tokens':sum(len(r['toks']) for r in rs),
            'adv_mass':sum(r['adv']**2 for r in rs),'rate':x['endq_rate']}
idx=draws(s7['groups'])
idx39=draws([int(x.sum()) for x in masks])
ns=avgvec(same,'none')
on=own('none')
for s in arms:
    v=avgvec(same,s)
    ans=s7['arms'][s]={'common_ratio':total(v)/total(ns),
                       'common_ratio_ci':ci(boot(v,idx)/boot(ns,idx))}
    o=own(s)
    ans['own']=o
    o['raw_ratio']=o['raw']/on['raw']
    for m in ('tokens','groups','adv_mass'):
        o['ratio_per_'+m]=o['raw_ratio']*on[m]/o[m]
    for key in ('dsum','dend12','dpunct'):
        x,y=[avgvec(lambda name,j:trans(name,j,key),a) for a in (s,'none')]
        v=[a-b for a,b in zip(x,y)]
        clean=[a[mask] for a,mask in zip(v,masks)]
        ans[key]={'total_gap':total(v),'gap_disjoint':total(clean),'gap_disjoint_by_evalbatch':[float(a.sum()) for a in clean],
                  'gap_per_prompt':total(v)/47,'gap_disjoint_per_prompt':total(clean)/39,
                  'gap_disjoint_ci_prompt':ci(boot(clean,idx39)/39)}
rates=[np.mean([evals[r][0][-1].mean() for r in evals if r[:-3]=='L_'+s+'_endq']) for s in arms]
s7['terminal_rates']=dict(zip(arms,rates))
for k,f in [('common',lambda a:a['common_ratio']),('own',lambda a:a['own']['raw_ratio']),
            ('own_per_group',lambda a:a['own']['ratio_per_groups']),('transfer',lambda a:a['dend12']['gap_disjoint'])]:
    z=[f(s7['arms'][s]) for s in arms]
    s7[k+'_rho']=rho(z,rates)
    s7[k+'_rho_excluding_fresh']=rho(z[1:],rates[1:])
lr={}
for s,mult in [('none',1),('none_lr4',4),('none_lr10',10),('web',0)]:
    v=np.mean([evals[r][0] for r in evals if r[:-3]=='L_'+s+'_endq'],0)
    lr[mult]=np.stack((v[1],v[2],v[3],auc(v)))
def equiv(z):
    a,b,c,t=z
    return np.exp(np.where(t<=b,np.log(4)*(t-a)/(b-a),np.log(4)+np.log(2.5)*(t-b)/(c-b)))
with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
    z=np.stack(list(lr.values()))
    s7['lr_equiv_log_interpolation_steps5_10_15_auc']=equiv(z.mean(2)).tolist()
print('SP7 done')
(HERE/'audit.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')

