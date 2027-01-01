"""Verify and report actual optimizer interventions against trial03."""
from pathlib import Path
import sys,argparse,json
sys.dont_write_bytecode=True
import analyze as a
import direction as d
import numpy as np
R=a.ROOT
base=R/'trial03'

def length(p,q):
    return np.sqrt(np.mean(d.u(p,q)**2))
def norm(data):
    u=data['updates'][0]
    return length(u['after'],u['before'])
def check(path,partial):
    meta=a.read(path/'frozen.json')
    assert meta['source']==a.digest(base/'frozen.json')
    for name,h in meta['files'].items():assert a.digest(R.parent/name.replace(chr(92),'/'))==h
    assert meta['arms']=='CDPQ' and tuple(meta['seeds'])==a.SEEDS
    if not partial:
        assert a.read(path/'complete.json')['cells']==32
        assert not (path/'failed.json').exists()
        data0,orig=a.campaign(base)
        hashes=a.raw_hashes(path)
    events=a.records(path/'events.jsonl')
    precision={}
    if (path/'import.json').exists():
        info=a.read(path/'import.json')
        assert info['schedules']==list(a.SEEDS[:3]) and len(info['sha256'])==21
        assert all(a.digest(path/name)==sha for name,sha in info['sha256'].items())
        assert all(a.digest(R.parent/name.replace(chr(92),'/'))==sha for name,sha in info['earlier']['files'].items())
        assert [r['seed'] for r in events if r.get('origin')=='rates02' and r['event']=='complete_seed']==info['schedules']
        for z in events:
            if z['event']=='reference_precision':
                assert bool(z['within_1e5'])==(z['max_abs']<1e-5) and 0<=z['max_abs']<=1
                precision[z['seed'],z['mode']]=z['max_abs']
        if not partial:
            assert set(precision)=={(s,j) for s in a.SEEDS[3:] for j in 'CD'}
    excluded={seed for (seed,c),err in precision.items() if err>=1e-5}
    rows=[]
    subjects={}
    reproduction=[]
    for seed in a.SEEDS:
        f=path/f's{seed}'
        g=base/f's{seed}'
        if partial and not all((f/(j+'.json')).exists() for j in 'PQ'):continue
        for name in ['inputs.json','tasks.json']:
            assert a.read(f/name)==a.read(g/name)
        old,new=(a.read(d/'prep_web.json')for d in (g,f))
        assert new.keys()==old.keys() and all(new[q]==old[q] for q in old if q!='loss')
        assert len(new['loss'])==64 and np.isfinite(new['loss']).all() and min(new['loss'])>0
        deviation=max(abs(i-j) for i,j in zip(old['loss'],new['loss']))
        assert [d['max_loss_difference'] for d in events if d['event']=='comparison_to_historical_preparation' and d['seed']==seed]==[deviation]
        plan=a.read(g/'tasks.json')
        X={j:a.read(f/(j+'.json')) for j in 'CDPQ'}
        x,y=(X[j]['updates'][0] for j in 'CD')
        c,v=(d.u(z['after'],z['before']) for z in (x,y))
        k=float(np.sum(c*v)/np.sum(c**2))
        assert .25<k<4
        checkrows=[z for z in events if z['event']=='verified_reference' and z['seed']==seed]
        assert len(checkrows)==1 and abs(checkrows[0]['scale']-k)<1e-10
        for arm,data in X.items():
            assert data['eval'][0]==X['C']['eval'][0]
            assert data['updates'][0]['before']==x['before']
            rate=1.6e-4*k if arm=='P' else 1.6e-4/k if arm=='Q' else None
            if rate is not None:
                assert abs(data['train_multiplier']-k)<1e-10
            rec,cv,tr,items=a.inspect(data,seed,arm,plan,rate)
            if arm in 'CD':
                prior=a.read(g/(arm+'.json'))
                prev=a.inspect(prior,seed,arm,plan)[0]
                max_pr=max(np.max(np.abs(np.asarray(data['eval'][0][panel])-np.asarray(prior['eval'][0][panel]))) for panel in ('test','shift'))
                reproduction.append(dict(seed=seed,arm=arm,max_loss_gap=deviation,max_legacy_start_gap=max_pr,auc_difference=rec['auc']-prev['auc'],gain_auc_difference=rec['gain_auc']-prev['gain_auc']))
            subjects[seed,arm]=items[0]
            r=dict(k=k,train_rms=norm(data),
                   heldout_rms=length(data['eval'][1]['test'],data['eval'][0]['test']))
            rows.append({**rec,**r})
    seeds=sorted({r['seed'] for r in rows})
    assert len(seeds)>0
    p={(r['seed'],r['arm']):r for r in rows}
    diffs=[]
    intervals=[]
    for pair in ('DC','PD','QC','PC','QD'):
        for s in seeds:
            r,t=[p[s,j] for j in pair]
            work={k:r[k]-t[k] for k in ('start','first','s5','s10','end','auc','gain_auc','shift_gain_auc',
                       'top1_gain','kl1','kl15','drift1','drift15','first_train_gain','mean_train_gain')}
            work.update(ratio=r['train_rms']/t['train_rms'],eval_ratio=r['heldout_rms']/t['heldout_rms'])
            work.update(error=abs(work['ratio']-1),abs_auc=abs(work['auc']))
            diffs.append(dict(seed=s,contrast='-'.join(pair),**work))
        blocks=[('all',seeds),('without111',[s for s in seeds if s!=111])]
        if excluded:blocks.append(('passed_precision',[s for s in seeds if s not in excluded]))
        for label,ss in blocks:
            if not ss:continue
            items=[r for r in diffs if r['contrast']=='-'.join(pair) and r['seed'] in ss]
            for metric in work:
                stats=a.estimate([r[metric] for r in items])
                lo=hi=''
                if metric=='auc':
                    w,i=a.resamples(plan,len(ss))
                    arr=np.stack([subjects[s,pair[0]]-subjects[s,pair[1]] for s in ss])
                    assert abs(stats['mean']-arr.mean())<1e-8
                    lo,hi=np.quantile(((w@arr)*i).sum(1),[.025,.975])
                intervals.append(dict(group=label,contrast='-'.join(pair),metric=metric,**stats,
                                 schedule_item_lo=lo,schedule_item_hi=hi))
    for r in intervals:
        if r['metric']=='auc' or (r['contrast'] in ['P-D','Q-C'] and r['metric']=='error' and r['group']=='all'):
            print(r['group'],r['contrast'],r['metric'],'%+.4f [%+.4f, %+.4f]'%(r['mean'],r['lo'],r['hi']))
    def stat(pair,m):
        return next(q for q in intervals if q['group']=='all' and q['contrast']==pair and q['metric']==m)
    print('Schedules',len(seeds),'mean scale',np.mean([p[s,'P']['k'] for s in seeds]))
    audit={}
    if not partial:
        assert len(seeds)==8 and events[-1]['event']=='complete'
        assert [r['seed'] for r in events if r['event']=='complete_seed']==seeds
        assert sorted((r['seed'],r['arm']) for r in events if r['event']=='cell')==[(s,z) for s in seeds for z in 'CDPQ']
        success=all(stat(c,'error')['mean']<.05 for c in ['P-D','Q-C'])
        equivalence=all(stat(c,'auc')['lo']>-.1 and stat(c,'auc')['hi']<.1 for c in ['P-D','Q-C'])
        audit={'new_runs':32,'new_updates':480,'replayed_preparation_steps':512,'replayed_first_steps':16,
               'audit_precision_max':max(precision.values(),default=0.),'sensitivity_exclude':sorted(excluded),
               'scale_match':success,'both_residuals_within_margin':equivalence,'scalar_sufficient':success and equivalence,
               'schedule_scales':[p[s,'P']['k'] for s in seeds],
               'sha256':hashes,'primary_input':orig['raw_sha256'],'verifier':a.digest(Path(__file__))}
        assert a.raw_hashes(path)==hashes
        print('Scale match:',success,'Both residuals small:',equivalence)
    return {'preparation_replay':reproduction,'rates':rows,'rate_differences':diffs,'rate_results':intervals},audit

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',nargs='?',default='rates03')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--dest',type=Path)
    args=p.parse_args()
    assert not (args.dest and args.partial)
    data,audit=check(R/args.folder,args.partial)
    if args.dest:a.output(args.dest,data,audit)
