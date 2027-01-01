"""Exploratory, CPU-only panel analysis from extract.py. No remote calls."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,subprocess, csv
here=Path(__file__).resolve().parent
data=json.loads((here/'features.json').read_text())
runs=data['runs']
source=Path(sys.argv[1]) if len(sys.argv)>1 else here.parents[1]/'rhys-direction-publish'
sp=json.loads(subprocess.check_output(['git','-C',str(source),'show',data['commit']+'results/sp7/sp7a_readout.json']))
scale={'none':1.0,**{k:v['pooled'][0] for k,v in sp['R'].items()}}
rng=np.random.default_rng(981230)
metrics={'y':lambda v:v['y'], 'finished':lambda v:v['y']*v['finished'],
         'min40':lambda v:v['y']*v['finished']*(v['nchars']>=40),
         'min120':lambda v:v['y']*v['finished']*(v['nchars']>=120),
         'min240':lambda v:v['y']*v['finished']*(v['nchars']>=240),
         'usable':lambda v:v['usable'],
         'unique':lambda v:v['unique']*v['finished'],
         'token':lambda v:v['tokens'],
         'short':lambda v:v['nchars']<120, 'multiple':lambda v:v['qmarks']>2,
         'truncated':lambda v:not v['finished']}
h={r:{k:np.array([[f(t) for t in g] for g in x['evaluation']],float) for k,f in metrics.items()} for r,x in runs.items()}
out={'panels':{},'diagnostics':{},'comparisons':{},'sp7':scale}
ids=np.arange(96)
topics=np.array(data['tested_topics'])
unique=np.unique(topics)
ix=[np.flatnonzero(topics==u) for u in unique]
aix=rng.integers(len(ix),size=(10000,len(ix)))
def auc(x):return ((x[1:]+x[:-1])*.5).mean(0)
def interval(y):
    boot=np.stack([y[i].sum() for i in ix])[aix].sum(1)/np.array([len(i) for i in ix])[aix].sum(1)
    return [y.mean(),*np.percentile(boot,[2.5,97.5])]
def allruns(m):return [a for a in runs if runs[a]['model']==m]
for m in ('L','S','G'):
    names=allruns(m)
    cells=sorted(set(runs[a]['arm'] for a in names))
    def avg(c,k):
        return np.mean([h[a][k] for a in names if runs[a]['arm']==c],0)
    out['diagnostics'][m]={c:{k:avg(c,k).mean(1).tolist() for k in metrics} for c in cells}
    out['comparisons'][m]={}
    for c in sorted(set(cells)-{'none'}):
        z=out['comparisons'][m][c]={}
        for k in metrics:
            x=avg(c,k)-avg('none',k)
            z[k]={'end':interval(x[-1]),'auc':interval(auc(x)),'gain_auc':interval(auc(x)-x[0]),
                  'end_seed':[(h[f'{m}_{c}_endq_s{s}'][k][-1]-h[f'{m}_none_endq_s{s}'][k][-1]).mean() for s in range(sum(runs[r]['arm']==c for r in names))]}
            if k=='y':z[k]['end_by_template']=[x[-1,np.array(data['templates'])==i].mean() for i in range(6)]
    for c in cells:
        print(m,c,'end',*[round(out['diagnostics'][m][c][k][-1],3) for k in ('y','min120','usable','unique','short','multiple','truncated','token')])
def panel(m='L',idx=ids,target=ids,outcome='y',times=(0,5,10)):
    res=[]
    for run in allruns(m):
        r=runs[run]
        for t in times:
            lev=h[run]['y'][:,idx].mean(1)
            vals=h[run][outcome][:,target].mean(1)
            z=r['training'][t]
            a=r['arm']; u=t//5
            rec={**z, 'run':run,'seed':r['seed'],'arm':a,'step':t,'h0':lev[0],'ht':lev[u],
                 'hceil':lev[u]*(1-lev[u]), 'p0':r['training'][0]['p'],
                 'pceil':z['p']*(1-z['p']),'step5':float(t==5),'step10':float(t==10),
                 'y':vals[u+1]-vals[u],'next_rate':vals[u+1]}
            if m=='L':
                rec['S']=scale[a]
                rec['S_var']=scale[a]*z['var']
            for label in sorted({runs[q]['arm'] for q in allruns(m)}):rec['is_'+label]=int(label==a)
            res.append(rec)
    return res
def folds(d,key):
    tags=np.array([r[key] for r in d])
    return [tags==s for s in sorted(set(tags))]
def score(d,cols,hold,penalty=4.):
    x=np.array([[r[c] for c in cols] for r in d])
    y=np.array([r['y'] for r in d])
    pred=np.zeros_like(y)
    coefs=[]
    for test in folds(d,hold):
        a=x[~test]
        mu=a.mean(0); sd=a.std(0)
        sd[sd<1e-10]=1.
        tr=(a-mu)/sd
        bias=y[~test].mean()
        c=np.linalg.solve(tr.T@tr+penalty*np.eye(tr.shape[1]),tr.T@(y[~test]-bias))
        pred[test]=bias+(x[test]-mu)/sd@c
        coefs.append(c[-1])
    err=pred-y
    return err,coefs
def rmse(e):return float(np.sqrt(np.mean(e*e)))
def evaluate(d,hold,extra,penalty=4.,idctrl=False):
    base=(['ht','p','hceil','pceil'] if len(set(q['step'] for q in d))==1 else ['h0','ht','hceil','p0','p','pceil','step5','step10'])
    if idctrl:base+=sorted(k for k in d[0] if k.startswith('is_'))
    other=[x for x in extra if x in d[0]]
    ref,_=score(d,base,hold,penalty)
    a,b=score(d,base+other,hold,penalty)
    return ref,a,b
def report(d,hold,extra,penalty=4.,idctrl=False):
    ref,a,b=evaluate(d,hold,extra,penalty,idctrl)
    # Cluster resampling of already cross-fitted squared errors, holding all fits fixed.
    g=folds(d,'arm')
    pairs=np.array([[np.sum(ref[i]**2),np.sum(a[i]**2),np.sum(i)] for i in g])
    ids=np.random.default_rng(9).integers(len(g),size=(2000,len(g)))
    p,q,n=pairs[ids].sum(1).T
    ci=np.percentile(np.sqrt(p/n)-np.sqrt(q/n),[2.5,97.5])
    return dict(base=rmse(ref),candidate=rmse(a),improvement=rmse(ref)-rmse(a),cluster_sensitivity=ci.tolist(),
                heldfold_improvement=[rmse(ref[mask])-rmse(a[mask]) for mask in folds(d,hold)],coefs_last=b)
groups={'variance':['var'],'mixed':['coverage'],'coverage':['var','coverage'],
        'length':['logtokens','logspread','frac_short'],'lengthgap':['tokgap','empty'],
        'diversity':['diversity','collision'],'truncation':['trunc'],
        'coverage_length':['var','coverage','logtokens','logspread','frac_short'],
        'step_scale':['S'],'step_by_var':['S','var','S_var']}
def run_panel(m):
    rows=panel(m)
    with (here/f'forecast_{m}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    res={}
    for window,ts in [('all',(0,5,10)),('initial',(0,)),('later',(5,10))]:
        d=panel(m,times=ts)
        for hold in ('seed','arm'):
            for z,cols in groups.items():
                if 'S' in cols and m!='L':continue
                rec=report(d,hold,cols)
                res[f'{window}_{hold}_{z}']=rec
    if m=='L':
        for hold in ('seed','arm'):
            for z,cols in groups.items():
                k=res['all_'+hold+'_'+z]
                k['regularization']={str(v):report(rows,hold,cols,v)['improvement'] for v in (1.,16.)}
                k['identity_control']=report(rows,hold,cols,idctrl=True)['improvement'] if hold=='seed' else None
                k['quality_outcome']=report(panel(m,outcome='usable'),hold,cols)['improvement']
    return res
for m in ('L','G','S'):
    res=out['panels'][m]=run_panel(m)
    for z in groups:
        if f'all_seed_{z}' in res:
            print(m,z,*(round(100*res[f'{w}_{k}_{z}']['improvement'],2) for w in ('all','initial','later') for k in ('seed','arm')))
# Exploratory checks on the most informative forecast. These were designed after the first panel.
def enhance(d):
    for r in d:
        r['S_mixed']=r['S']*r['coverage']
        r['S_total']=r['S']*r['pceil']
        r['S_time']=r['S']*(r['step']/5)
        r['S_hand']=r['S']*r['ht']*(1-r['ht'])
    return d
checks={'S_times_total':['S','pceil','S_total'],'S_times_time':['S','S_time'],'S_times_heldout':['S','S_hand'],
        'S_plus_var':['S','var'],'S_times_var':['S','var','S_var'],'S_times_mixed':['S','coverage','S_mixed'],
        'S_plus_mixed':['S','coverage'],'S_times_both':['S','coverage','S_mixed','var','S_var'],
        'S_times_both_total':['S','S_total','var','S_var'],'S_times_both_time':['S','S_time','var','S_var'],
        'S_times_only':['S_var'],'S_x_var_diversity':['S','var','S_var','diversity','collision']}
for k in ('S_times_total',):checks[k]=['S','S_total']
split={'S_times_var':checks['S_times_var'],'S_plus_var':checks['S_plus_var'],'S_times_time':checks['S_times_time'],
       'mixed':['coverage'],'variance':['var'],'diversity':['diversity','collision'],'step_scale':['S']}
master=enhance(panel())
for d,tag in [(master,'all'),(enhance(panel(times=(0,))),'initial'),(enhance(panel(times=(5,10))),'later')]:
    for hold in ('seed','arm'):
        out[tag+'_checks_'+hold]={k:report(d,hold,v) for k,v in checks.items()}
out['first_scope']=dict(unique_test_topics=len(unique),shared_topics=data['reused_test_topics'],test_templates=Counter(data['templates']))
out['leave_one_out']={}
for hold in ('seed','arm'):
    for c in sorted(set(r['arm'] for r in master)):
        rows=[r for r in master if r['arm']!=c]
        out['leave_one_out'][hold+'_'+c]={k:report(rows,hold,v)['improvement'] for k,v in split.items()}
p_rng=np.random.default_rng(113)
spres=defaultdict(list)
for repeat in range(40):
    u=p_rng.permutation(unique)
    a=np.flatnonzero(np.isin(topics,u[:len(u)//2]))
    b=np.setdiff1d(ids,a)
    for idx,jdx in ((a,b),(b,a)):
        d=enhance(panel('L',idx,jdx))
        for hold in ('seed','arm'):
            for tag,cols in split.items():
                err,pred,_=evaluate(d,hold,cols)
                spres[hold+'_'+tag].append(rmse(err)-rmse(pred))
out['split_topic']={tag:{'q':np.percentile(vals,[10,50,90]).tolist(),'frac_positive':float(np.mean(np.array(vals)>0))} for tag,vals in spres.items()}
# Sensitivity to excluding the single length outlier seed condition, and changes by window.
for hold in ('seed','arm'):
    d=[r for r in master if r['run']!='L_web_endq_s2']
    out['without_short_arm_'+hold]={k:report(d,hold,v)['improvement'] for k,v in {**groups,**checks}.items()}
# Supply per-fold held-out prediction errors for transparent checks.
with (here/'predictions.csv').open('w',newline='') as f:
    table=[{k:r[k] for k in ('run','step','arm','seed','ht','y','var','coverage','S')} for r in master]
    for hold in ('seed','arm'):
        for tag,cols in split.items():
            err,pred,_=evaluate(master,hold,cols)
            for r,a,b in zip(table,err,pred):
                r[hold+'_base_pred']=a+r['y'];r[hold+'_'+tag+'_pred']=b+r['y']
    w=csv.DictWriter(f,fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
# Additional sensitivity checks, added after seeing the main panel.
def adjusted(d,cols,hold,control):
    ref,_=score(d,control,hold)
    alt,_=score(d,control+cols,hold)
    return {'base':rmse(ref),'candidate':rmse(alt),'improvement':rmse(ref)-rmse(alt)}
base_vars=['h0','ht','hceil','p0','p','pceil','step5','step10']
after=enhance(panel(times=(5,10)))
for z in after:
    v=h[z['run']]['y'].mean(1)
    z['last_gain']=v[z['step']//5]-v[z['step']//5-1]
for hold in ('seed','arm'):
    out[f'lag_{hold}']={k:adjusted(after,v,hold,base_vars+['last_gain']) for k,v in dict(**split,lexical=['diversity'],collision=['collision']).items()}
# Permute the six adapted start labels for S with fresh fixed. A diagnostic, not a randomization test.
import itertools
other=[k for k in scale if k!='none']
pp=defaultdict(list)
for perm in itertools.permutations(other):
    assignment={x:scale[y] for x,y in zip(other,perm)};assignment['none']=1.
    d=[dict(z,S=assignment[z['arm']],S_var=z['var']*assignment[z['arm']]) for z in master]
    for k in ('S_times_var','S_plus_var','step_scale'):
        _,q,_=evaluate(d,'arm',split[k])
        pp[k].append(rmse(q))
out['foil_assignments']={k:{'total':len(v),'as_good_or_better':sum(x<=v[0]+1e-10 for x in v),
                              'actual':v[0],'quantiles':np.percentile(v,[5,50,95]).tolist()} for k,v in pp.items()}
# Linear time and curvature changes are small logical checks.
for hold in ('seed','arm'):
    out['simple_'+hold]={k:adjusted(master,v,hold,['ht','h0','p','step5','step10']) for k,v in split.items()}
(here/'panel.json').write_text(json.dumps(out,indent=2,allow_nan=False))



