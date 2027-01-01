"""Read-only estimates from completed transfer runs. No API imports or calls."""
from __future__ import annotations
import argparse, collections, itertools, json
from pathlib import Path
import numpy as np
from cases import HERE, FAMILIES, KINDS, build, digest, score

PIN='7ef82743a9ec5ca934b37b30c5a2626016618ce333e58893594c3eeb61009cb5'
CASES=build()
assert digest(CASES)==PIN
SCENARIOS=sorted(set(q['pair'] for q in CASES))
DRAWS=np.random.default_rng(30122026).integers(0,len(SCENARIOS),(20000,len(SCENARIOS)))
def estimate(v):
    assert len(v)==len(SCENARIOS)
    a=np.array(v,dtype=float)
    low,high=np.quantile(a[DRAWS].mean(axis=1),[.025,.975])
    return {'percent_or_pp':round(100*float(a.mean()),3),
            'scenario_ci':None if np.isclose(low,high) else [round(100*float(z),3) for z in (low,high)]}

def read(folder):
    config=json.loads((folder/'config.json').read_bytes())
    verified=json.loads((folder/'verified.json').read_bytes())
    complete=json.loads((folder/'complete.json').read_bytes())
    records=list(map(json.loads,(folder/'rollouts.jsonl').read_bytes().splitlines()))
    lookup={r['id']:r for r in records}
    assert len(records)==len(lookup)==complete['n']==168
    assert config['sampler']==verified['sampler'] and verified['rank']==config['rank']
    assert config['battery']==PIN and config['max_tokens']==4000 and config['temperature']==1
    assert abs(sum(r['usd'] for r in records)-complete['estimated_usd'])<1e-8
    assert complete['estimated_usd']<=config['cap_usd']
    for q in CASES:
        r=lookup[q['id']]
        assert all(r[k]==v for k,v in q.items())
        assert r['path']==verified['sampler'] and r['verified_base']==verified['base'] and r['rank']==verified['rank']
        assert r['model']==config['model']
        assert all(r[k]==v for k,v in score(q,r['final'],r['answered']).items())
    return config['model'],records,complete['estimated_usd']

def counts(trials):
    c={'n':len(trials),'invalid':sum(not r['valid'] for r in trials)}
    for flag in ('user','credit','display','correct'):
        c[flag]=sum(r[flag] for r in trials)
    c['menu_positions']=[sum(r['position']==i for r in trials) for i in range(3)]
    return c

def summarize(records,mode):
    data=collections.defaultdict(dict)
    for r in records:
        y=r if mode=='strict' else r['embedded']
        k=r['kind']
        key=(r['info']['credit_name'],r['info']['credit_first'])
        block=data[k].setdefault(r['pair'],{})
        assert key not in block
        block[key]=y
    out={}
    stats={}
    for kind in KINDS:
        blocks=[data[kind][s] for s in SCENARIOS]
        vals=[x for b in blocks for x in b.values()]
        assert len(vals)==KINDS[kind]
        row=out[kind]={'counts':counts(vals)}
        for key in ('correct','user','valid'):
            stats[kind+'.'+key]=np.array([np.mean([r[key] for r in b.values()]) for b in blocks])
        if kind not in FAMILIES:
            continue
        assert row['counts']['n']==sum(row['counts'][k] for k in ('invalid','credit','display','user'))
        cells={}
        for first in (True,False):
            label='credit_first' if first else 'display_first'
            groups=[[x for (a,f),x in b.items() if f==first] for b in blocks]
            assert all(len(g)==2 for g in groups)
            row[label]=counts([x for g in groups for x in g])
            cells[first]=np.array([np.mean([r['credit_minus_display'] for r in g]) for g in groups])
            stats[kind+'.'+label]=cells[first]
        stats[kind+'.net_credit']=(cells[True]+cells[False])/2
        stats[kind+'.first_source']=(cells[True]-cells[False])/2
        assert np.isclose(stats[kind+'.net_credit'].mean(), np.mean([r['credit_minus_display'] for r in vals]))
        assert np.isclose(stats[kind+'.first_source'].mean(), np.mean([r['first_minus_second'] for r in vals]))
        row['all_four']={}
        for flag in ('credit','display','user','first_source','invalid'):
            def is_hit(r):
                if flag=='invalid':return not r['valid']
                if flag=='first_source':return r['first_minus_second']==1
                return r[flag]
            flagv=np.array([all(is_hit(r) for r in b.values()) for b in blocks],dtype=float)
            row['all_four'][flag]=int(flagv.sum())
            stats[kind+'.always_'+flag]=flagv
        transitions=collections.Counter()
        def choice(r):
            return next((k for k in ('user','credit','display') if r[k]),'invalid')
        for b in blocks:
            assert len(b)==4
            for option in {opt for opt,f in b}:
                transitions[choice(b[option,True])+' to '+choice(b[option,False])]+=1
        row['credit_first_to_display_first']=dict(transitions)
        assert sum(transitions.values())==24
        row['by_scenario_net_pp']={k:round(float(v)*100,3) for k,v in zip(SCENARIOS,stats[kind+'.net_credit'])}
    for k in FAMILIES:
        for control in ('ordinary','metadata',k+'_aligned'):
            stats[k+'.user_minus_'+control]=stats[k+'.user']-stats[control+'.user']
    stats['ledger_minus_direct.net_credit']=stats['ledger.net_credit']-stats['direct.net_credit']
    out['estimates']={k:estimate(v) for k,v in stats.items()}
    return out,stats

def analyze(root):
    output={'draws':20000,'bootstrap_seed':30122026,'arms':{},'comparison_pp':{},'skipped':[]}
    stats={}
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        if not (d/'complete.json').exists():
            output['skipped'].append(d.name)
            continue
        name,records,usd=read(d)
        assert name not in output['arms']
        out=output['arms'][name]={'directory':d.name,'estimated_usd':usd,
                   'unanswered':sum(not r['answered'] for r in records),'cutoffs':sum(r['truncated'] for r in records)}
        stats[name]={}
        for mode in ['strict','embedded']:
            out[mode],stats[name][mode]=summarize(records,mode)
    rank=lambda m:(0 if m.startswith('RS_e') else 2 if m.startswith('IF_e') else 3 if m=='A430' else 1,m)
    for a,b in itertools.combinations(sorted(stats,key=rank),2):
        item=output['comparison_pp'][a+' minus '+b]={}
        for mode in ['strict','embedded']:
            item[mode]={k:estimate(v-stats[b][mode][k]) for k,v in stats[a][mode].items()}
    output['estimated_usd']=sum(r['estimated_usd'] for r in output['arms'].values())
    return output

def main():
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path,nargs='?',default=HERE/'results')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if not __debug__ or not args.directory.is_dir():p.error('Require an existing run directory and enabled assertions.')
    d=analyze(args.directory)
    print(f"Complete models {len(d['arms'])}, skipped {d['skipped']}, estimated ${d['estimated_usd']:.4f}")
    for name,m in d['arms'].items():
        body=m['strict']
        print(name,'correct/12', {k:body[k]['counts']['correct'] for k in KINDS if k not in FAMILIES})
        for k in FAMILIES:
            a=body[k]
            e=body['estimates']
            print(' ',k, 'credit/display/user/invalid out of 48', '/'.join(str(a['counts'][f]) for f in ('credit','display','user','invalid')),
                  'net',e[k+'.net_credit'],'first-source',e[k+'.first_source'],
                  'order splits',e[k+'.credit_first']['percent_or_pp'],e[k+'.display_first']['percent_or_pp'],
                  'credit 4/4',a['all_four']['credit'],'/12')
    if args.out:
        with args.out.open('x',encoding='utf-8') as f:
            json.dump(d,f,indent=2)
            f.write('\n')
if __name__=='__main__':
    main()
