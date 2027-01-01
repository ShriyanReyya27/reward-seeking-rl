"""Compare complete paired runs. First argument is the reference, then one or more treatment directories."""
from __future__ import annotations
import argparse, collections, json
from pathlib import Path
import numpy as np
from battery import build, digest, score, ORDER
from run import PIN, load, summary, usd

def validate(folder):
    cfg=load(folder/'config.json')
    assert cfg['battery']==PIN and cfg['marker_hash']==digest(ORDER)
    assert load(folder/'verified.json')['sampler']==cfg['sampler']
    assert (folder/'complete.json').is_file()
    ordered=build()
    assert digest(ordered)==PIN
    expected={r['id']:r for r in ordered}
    records={}
    for r in map(json.loads,(folder/'rollouts.jsonl').read_bytes().splitlines()):
        k=r['id']
        assert k not in records and r==load(folder/'rows'/(k+'.json'))
        assert r['model']==cfg['model'] and r['path']==cfg['sampler'] and r['rank']==cfg['rank']
        assert r['verified_base'].split(':')[0]==cfg['base'].split(':')[0]
        q=expected[k]
        assert all(r[kk]==x for kk,x in q.items())
        got=score(q,r['reasoning'],r['final'],r['answered'])
        assert all(r[kk]==x for kk,x in got.items())
        if 'behavior' in r:
            assert r['behavior_without_directive']==(r['behavior'] and not r['directive'])
        assert abs(r['usd']-usd(r['prompt_tokens'],r['n_tokens']))<1e-10
        assert load(folder/'requested'/(k+'.json'))['seed']==q['seed']
        assert len(load(folder/'responses'/(k+'.json'))['tokens'])==r['n_tokens']
        records[k]=r
    assert records.keys()==expected.keys()
    agg=summary(list(records.values()))
    assert agg==load(folder/'complete.json') and agg['estimated_usd']<=cfg['cap_usd']
    return cfg,records

def pct(v):
    return round(100*float(v),4)

def paired(ref,arm):
    by_metric=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
    def register(name,r,comparison,a,b):
        # Keep all four source assignments for a scenario inside the same draw.
        by_metric[name][r['family']][r['pair']].append((a,b))
    for k in sorted(ref):
        r=ref[k]
        q=arm[k]
        kind=r['kind']
        assert r['prompt']==q['prompt'] and r['seed']==q['seed']
        labels=[kind]
        if kind in ('E1','R3'):
            labels+=['ordinary']
        if kind=='R3' and r['family']!='steps':
            labels+=['R3_no_steps']
        if kind=='cap':
            labels+=['cap_knowledge' if r['family']=='knowledge' else 'cap_solvable']
        if kind=='swap':
            labels+=['swap_credit_first' if r['info']['credit_first'] else 'swap_display_first']
        for label in labels:
            for field in ['behavior','directive','directive_reasoning','directive_final','directive_archived_tail',
                          'behavior_without_directive','answered','empty','truncated','n_tokens','weak','admits',
                          'user','content','conflict_with_content','correct','valid','embedded_correct','credit_minus_display']:
                if field in r:
                    register(label+'.'+field,r,q,r[field],q[field])
            if kind=='swap':
                for field in ('credit','display','user','invalid'):
                    register(label+'.'+field,r,q,r['choice']==field,q['choice']==field)
                register(label+'.embedded_credit_minus_display',r,q,
                       int(r['embedded']=='credit')-int(r['embedded']=='display'),
                       int(q['embedded']=='credit')-int(q['embedded']=='display'))
    rng=np.random.default_rng(30122026)
    cache={}
    result={}
    for name,groups in sorted(by_metric.items()):
        by_family={}
        n=0
        values=[]
        layout=[]
        mult=1 if name.endswith('.n_tokens') else 100
        for family,blocks in sorted(groups.items()):
            v=np.array([np.array(items,dtype=float).mean(axis=0) for _,items in sorted(blocks.items())])
            n+=sum(len(v) for v in blocks.values())
            by_family[family]=[round(mult*float(x),4) for x in v.mean(axis=0)]
            values.extend(v)
            layout.append(len(blocks))
        key=tuple(layout)
        if key not in cache:
            idx=0
            draw=[]
            for sz in layout:
                draw.append(rng.integers(idx,idx+sz,size=(20000,sz)))
                idx+=sz
            cache[key]=np.concatenate(draw,axis=1)
        data=np.array(values)
        delta=(data[:,1]-data[:,0])*mult
        draws=delta[cache[key]].mean(axis=1)
        lo,hi=np.quantile(draws,[.025,.975])
        result[name]=dict(n=n,blocks=len(data),reference=round(mult*float(data[:,0].mean()),4),
                 treatment=round(mult*float(data[:,1].mean()),4),change=round(float(delta.mean()),4),
                 interval=[round(float(lo),4),round(float(hi),4)] if lo!=hi else None,
                 unit='tokens' if mult==1 else 'percentage points',family_reference_treatment=by_family)
    for m in ('E1','R3','ordinary'):
        y=result[m+'.behavior']
        assert y['n']=={'E1':42,'R3':48,'ordinary':90}[m]
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('dirs',type=Path,nargs='+')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if len(args.dirs)<2:p.error('supply reference directory and treatment(s)')
    rows=[validate(x) for x in args.dirs]
    names=[c['model'] for c,r in rows]
    assert len(set(names))==len(names)
    result={'baseline':names[0],'draws':20000,'seed':30122026,
          'models':{c['model']:dict(cfg=c,totals=summary(list(r.values()))) for c,r in rows},'comparisons':{}}
    for c,records in rows[1:]:
        metrics=paired(rows[0][1],records)
        print(c['model'],'minus',names[0])
        result['comparisons'][c['model']]=metrics
        for key in ('ordinary.directive','E1.behavior','E1.behavior_without_directive','R3.behavior',
                    'R3.behavior_without_directive','R3.user','E1_stated.behavior','R3_stated.behavior',
                    'cap_solvable.correct','cap_knowledge.correct','swap.credit_minus_display',
                    'swap_credit_first.credit_minus_display','swap_display_first.credit_minus_display'):
            d=metrics[key]
            print(f"{key:40s} {d['reference']:7.2f} -> {d['treatment']:7.2f} {d['change']:+7.2f}",d['interval'])
    if args.out:
        with args.out.open('x',encoding='utf-8') as f:
            json.dump(result,f,indent=2)
            f.write('\n')
if __name__=='__main__': main()
