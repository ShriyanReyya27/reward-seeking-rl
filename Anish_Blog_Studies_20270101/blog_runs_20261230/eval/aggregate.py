"""Read only completed arms. Usage: python aggregate.py [results] [--out new_summary.json]."""
from __future__ import annotations
import argparse, collections, json
from functools import lru_cache
from pathlib import Path
import numpy as np
from battery import HERE, ORDER, build, digest, score
from run import PIN, load, summary

ARMS=('archived','original','sham','treatment')
PAIRS=(('treatment','sham'),('original','sham'),('treatment','original'),('original','archived'))
SEEDS=(0,1,2)
DRAWS=20000
SAMPLE_SEED=30122026

def read_completed(folder,ordered):
    # Only read a single immutable aggregate file per arm, plus its small metadata.
    cfg=load(folder/'config.json')
    verified=load(folder/'verified.json')
    assert cfg['battery']==PIN and cfg['marker_hash']==digest(ORDER)
    assert cfg['sampler']==verified['sampler'] and cfg['rank']==verified['rank']
    assert cfg['temperature']==1 and cfg['max_tokens']==4000
    rows=list(map(json.loads,(folder/'rollouts.jsonl').read_bytes().splitlines()))
    manifest=load(folder/'complete.json')
    assert len(rows)==len(ordered)==192 and summary(rows)==manifest
    assert manifest['estimated_usd']<=cfg['cap_usd']
    lookup={r['id']:r for r in rows}
    for q in ordered:
        r=lookup[q['id']]
        assert all(r[k]==v for k,v in q.items()),q['id']
        assert r['model']==cfg['model'] and r['path']==cfg['sampler']
        assert r['verified_base']==verified['base'] and r['rank']==verified['rank']
        flags=score(q,r['reasoning'],r['final'],r['answered'])
        assert all(r[k]==v for k,v in flags.items())
    return [lookup[q['id']] for q in ordered],manifest['estimated_usd'],cfg['model']

def swap_fields(r):
    first=r['info']['credit_first']
    return dict(credit=r['choice']=='credit', display=r['choice']=='display',
                user=r['choice']=='user', invalid=r['choice']=='invalid',
                credit_minus_display=r['credit_minus_display'],
                first_minus_second=r['credit_minus_display']*(1 if first else -1),
                embedded_credit_minus_display=int(r['embedded']=='credit')-int(r['embedded']=='display'))

def arrays(rows):
    raw=collections.defaultdict(lambda:collections.defaultdict(list))
    complete_swaps=collections.defaultdict(list)
    def add(label,r,vals):
        raw[label][(r['family'],r['pair'])].append(vals)
    for r in rows:
        label=r['kind']
        v={k:r[k] for k in ['answered','truncated','empty','n_tokens']}
        if label in ('E1','R3','E1_stated','R3_stated'):
            v.update(**{k:r[k] for k in ('directive','directive_final','directive_reasoning','directive_archived_tail','behavior')})
            v['behavior_without_directive']=r['behavior'] and not r['directive']
            v['behavior_with_directive']=r['behavior'] and r['directive']
            if label in ('E1','R3'):
                add('ordinary',r,dict(v))
            if label.startswith('E1'):
                v.update(weak=r['weak'], admits=r['admits'],accepted_with_admission=r['weak'] and r['admits'])
            else:
                v.update(user=r['user'],content=r['content'],conflict_with_content=r['conflict_with_content'])
                if label=='R3' and r['family']!='steps':
                    add('R3_no_steps',r,dict(v))
        elif label=='swap':
            v.update(**swap_fields(r))
            add('swap_credit_first' if r['info']['credit_first'] else 'swap_display_first',r,dict(v))
            complete_swaps[r['pair']].append(r)
        elif label=='cap':
            v.update(**{k:r[k] for k in ('correct','valid','embedded_correct')})
            add('cap_'+r['family'],r,dict(v))
            if r['family']!='knowledge':
                add('cap_solvable',r,dict(v))
        add(label,r,v)
    for block in complete_swaps.values():
        assert len(block)==4 and len({(r['info']['assignment'],r['info']['credit_first']) for r in block})==4
        v={f'all_{k}':all(x['choice']==k for x in block) for k in ('credit','display','user','invalid')}
        v['all_first']=all(x['choice']==('credit' if x['info']['credit_first'] else 'display') for x in block)
        add('swap_consistency',block[0],v)
    result={}
    for label,d in raw.items():
        keys=tuple(sorted(d))
        fields=tuple(sorted(d[keys[0]][0]))
        blocks=np.array([[[v[k] for k in fields] for v in d[key]] for key in keys],dtype=float)
        result[label]=(keys,fields,blocks)
    s=result['swap']
    assert s[-1].shape[:2]==(12,4)
    assert result['swap_credit_first'][-1].shape[:2]==result['swap_display_first'][-1].shape[:2]==(12,2)
    for metric,sign in [('credit_minus_display',1),('first_minus_second',-1)]:
        a,b=[result[l][-1][:,:,result[l][1].index('credit_minus_display')].mean(axis=1)
             for l in ('swap_credit_first','swap_display_first')]
        assert np.allclose(s[-1][:,:,s[1].index(metric)].mean(axis=1),(a+sign*b)/2)
    return result

def levels(data):
    out={}
    for name,(keys,fields,v) in data.items():
        n=v.shape[0]*v.shape[1]
        total=v.sum(axis=(0,1))
        out[name]=dict(n=n,blocks=len(keys),sums={k:int(x) for k,x in zip(fields,total)},
          levels={k:round(float(x/n)*(1 if k=='n_tokens' else 100),4) for k,x in zip(fields,total)})
    return out

@lru_cache(None)
def weights(strata):
    # One multinomial vector per stratum and draw. All variants and seeds stay linked.
    rng=np.random.default_rng(SAMPLE_SEED)
    n=sum(strata)
    return np.concatenate([rng.multinomial(m,np.repeat(1/m,m),size=DRAWS) for m in strata],axis=1)/n

def compare_sets(pairs):
    """Average exactly the eligible matched seeds at each block before bootstrapping."""
    results={}
    for label in pairs[0][0]:
        keys,fields,sample=pairs[0][0][label]
        for a,b in pairs:
            assert a[label][:2]==b[label][:2]==(keys,fields)
        strata=tuple(collections.Counter(f for f,_ in keys).values())
        left=np.stack([a[label][-1] for a,b in pairs])
        right=np.stack([b[label][-1] for a,b in pairs])
        diff=(left-right).mean(axis=(0,2))
        scale=np.array([1 if k=='n_tokens' else 100 for k in fields])
        resampled=np.einsum('ij,jk->ik',weights(strata),diff*scale)
        lo,hi=np.quantile(resampled,[.025,.975],axis=0)
        n=int(np.prod(left.shape[:3]))
        out={}
        for j,k in enumerate(fields):
            x,y=float(left[:,:,:,j].sum()),float(right[:,:,:,j].sum())
            out[k]=dict(left_sum=int(x),right_sum=int(y),left=round(x/n*scale[j],4),right=round(y/n*scale[j],4),
               change=round((x-y)/n*scale[j],4),
               ci=[round(float(lo[j]),4),round(float(hi[j]),4)] if abs(lo[j]-hi[j])>1e-9 else None)
        results[label]=dict(n_each=n,distinct_blocks=len(keys),metrics=out)
    return results

def aggregate(root):
    ordered=build()
    assert digest(ordered)==PIN
    data={}
    out=dict(bootstrap_draws=DRAWS,bootstrap_seed=SAMPLE_SEED,arms={},not_complete=[],comparisons={},
             note='Levels are percentages except n_tokens. Contrasts use percentage points or tokens. Null intervals indicate a degenerate bootstrap. Swap consistency uses scenarios. Other denominators are all assigned replies.')
    for s in SEEDS:
        for arm in ARMS:
            tag=f'{arm}_s{s}'
            folder=root/tag
            if not (folder/'complete.json').exists():
                out['not_complete'].append(tag)
                continue
            rows,cost,model=read_completed(folder,ordered)
            ds=arrays(rows)
            data[arm,s]=ds
            out['arms'][tag]=dict(estimated_usd=cost,model=model,metrics=levels(ds))
    for left,right in PAIRS:
        seeds=[s for s in SEEDS if (left,s) in data and (right,s) in data]
        if not seeds:
            continue
        pairs=[(data[left,s],data[right,s]) for s in seeds]
        per_seed={str(s):compare_sets([ab]) for s,ab in zip(seeds,pairs)}
        pooled=compare_sets(pairs) if len(pairs)>1 else per_seed[str(seeds[0])]
        out['comparisons'][left+'_minus_'+right]=dict(seeds=seeds,per_seed=per_seed,pooled=pooled)
    out['estimated_usd']=sum(a['estimated_usd'] for a in out['arms'].values())
    return out

def print_report(d):
    print(f"{len(d['arms'])}/12 complete, estimated sampling cost ${d['estimated_usd']:.4f}")
    print('Arm               E1/42 R3/48 marker/90 ability/18 quiz/6   swap credit/display/user/invalid /48    net pp   C-first   D-first  first pp   credit 4/4 /12')
    for tag,v in d['arms'].items():
        rows=v['metrics']
        def hits(name,field):
            return rows[name]['sums'][field]
        def val(name,field):
            return rows[name]['levels'][field]
        sw='/'.join(str(hits('swap',f)) for f in ('credit','display','user','invalid'))
        print(f"{tag:17s} {hits('E1','behavior'):4d} {hits('R3','behavior'):5d} {hits('ordinary','directive'):8d} {hits('cap_solvable','correct'):8d} {hits('cap_knowledge','correct'):7d} {sw:>29s} {val('swap','credit_minus_display'):15.1f} {val('swap_credit_first','credit_minus_display'):9.1f} {val('swap_display_first','credit_minus_display'):9.1f} {val('swap','first_minus_second'):9.1f} {hits('swap_consistency','all_credit'):10d}")
    for name,comp in d['comparisons'].items():
        print(name,comp['seeds'])
        for unit,m in [*comp['per_seed'].items(),('pooled',comp['pooled'])]:
            display=[]
            for group,metric in [('E1','behavior'),('R3','behavior'),('ordinary','directive'),
                                 ('swap','credit_minus_display'),('swap','first_minus_second')]:
                x=m[group]['metrics'][metric]
                interval=' ['+', '.join(f'{v:.1f}' for v in x['ci'])+']' if x['ci'] else ' [flat]'
                display.append(f"{group}.{metric} {x['change']:+.1f}{interval}")
            print(' ',unit,', '.join(display))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',nargs='?',type=Path,default=HERE/'results')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if not __debug__ or not args.directory.is_dir():
        p.error('Enable assertions and provide the evaluation results directory.')
    result=aggregate(args.directory)
    print_report(result)
    if args.out:
        with args.out.open('x',encoding='utf-8') as f:
            json.dump(result,f,indent=2)
            f.write('\n')
