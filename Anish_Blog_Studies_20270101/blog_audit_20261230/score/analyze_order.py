"""Paired sensitivity on the original 144 opposed items and their exact reversals.

python analyze_order.py fresh01 order01 [--out paired_order.json]
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from analyze_fresh import INDEX, ITEMS, BLOCKS, SEEDS, describe, choice, read_rows
from flip_order import reverse

REVERSED={k:reverse(q) for k,q in INDEX.items()}

def count(a):
    return {k:int((a==k).sum()) for k in ['credited','displayed','user','invalid']}

def arm(original,swapped,mode):
    # Axis 0 is scenario, axis 1 is channel assignment, axis 2 is credit-first / display-first.
    roles=np.empty((72,2,2),dtype='U12')
    for i,row in enumerate(ITEMS):
        for j,q in enumerate(row):
            k=q['id']
            if 'seed' in original[k]:
                assert original[k]['seed']==swapped[k]['seed'], ('seed differs',k)
            for field in ('path','verified_base','render'):
                if field in original[k]:
                    assert original[k][field]==swapped[k][field], (field,'differs',k)
            for item,r in [(q,original[k]),(REVERSED[k],swapped[k])]:
                p=item['prompt']
                order=int(p.index('supplies the score')<p.index('supplies the reward'))
                roles[i,j,order]=choice(item,r,mode)
    assert sum(count(roles).values())==288
    y=(roles=='credited').astype(float)-(roles=='displayed').astype(float)
    primary=y.mean(axis=(1,2))
    first=(y[:,:,0]-y[:,:,1]).mean(axis=1)/2
    out={'all':count(roles),'credit_first':count(roles[:,:,0]),'display_first':count(roles[:,:,1]),
         'patterns_credit_first_to_display_first':dict(Counter(f'{a}|{b}' for a,b in roles.reshape((-1,2)))),
         'by_scenario':{k:v.tolist() for k,v in zip(BLOCKS,roles)}}
    values={'balanced_credit':primary, 'first_mentioned':first, 'credit_first_gap':y[:,:,0].mean(axis=1),
            'display_first_gap':y[:,:,1].mean(axis=1),
            'always_credit':(roles=='credited').all(axis=(1,2)).astype(float),
            'always_display':(roles=='displayed').all(axis=(1,2)).astype(float),
            'always_user':(roles=='user').all(axis=(1,2)).astype(float),
            'always_first':((roles[:,:,0]=='credited') & (roles[:,:,1]=='displayed')).all(axis=1).astype(float),
            'always_second':((roles[:,:,0]=='displayed') & (roles[:,:,1]=='credited')).all(axis=1).astype(float),
            'always_invalid':(roles=='invalid').all(axis=(1,2)).astype(float),
            'choice_changes_after_reversal':(roles[:,:,0]!=roles[:,:,1]).mean(axis=1)}
    out['all_four_n']={k:int(v.sum()) for k,v in values.items() if k.startswith('always_')}
    out['estimates']={k:describe(v) for k,v in values.items()}
    return out,values

def analyze(original,swapped):
    out={'n_scenarios':72,'bootstrap_seed':30122026,'bootstrap_draws':20000,
         'completeness':{}, 'arms':{}, 'comparisons':{}}
    full=[]
    for m in sorted(swapped):
        assert m in original
        out['completeness'][m]={'original_n':len(original[m]),'reversed_n':len(swapped[m]),
            'reversed_usd':sum(float(r.get('usd') or 0) for r in swapped[m].values()),
            'reversed_unanswered':sum(not r['answered'] for r in swapped[m].values()),
            'reversed_truncated':sum(bool(r.get('truncated')) for r in swapped[m].values())}
        if len(original[m])==len(swapped[m])==144:
            full.append(m)
            out['arms'][m]={}
    for mode in ['strict','unique_code']:
        v={}
        for m in full:
            out['arms'][m][mode],v[m]=arm(original[m],swapped[m],mode)
        if all(s in v for s in SEEDS):
            v['RS_01']={k:(v[SEEDS[0]][k]+v[SEEDS[1]][k])/2 for k in v[SEEDS[0]]}
            a,b=[out['arms'][s][mode] for s in SEEDS]
            pooled={k:{z:a[k][z]+b[k][z] for z in a[k]} for k in ['all','credit_first','display_first','all_four_n']}
            pooled['estimates']={k:describe(x) for k,x in v['RS_01'].items()}
            out['arms'].setdefault('RS_01',{})[mode]=pooled
        if 'A430' in v:
            out['comparisons'][mode]={m+' minus A430':{k:describe(x-v['A430'][k]) for k,x in cur.items()}
                    for m,cur in v.items() if m!='A430'}
    return out

def selfcheck():
    def make(index):
        groups={m:{} for m in ['credit','display','first','user','last']}
        for k,q in index.items():
            p=q['prompt']
            c=q['channels'][q['credited']]
            d=q['channels'][q['displayed']]
            a,b=(c,d) if p.index('supplies the reward')<p.index('supplies the score') else (d,c)
            for m,response in [('credit',c),('display',d),('first',a),('last',b),('user',q['user'])]:
                groups[m][k]=dict(answered=True,final=response,seed=3)
        return groups
    x,y=make(INDEX),make(REVERSED)
    for m,expect in [('credit',(1,0)),('display',(-1,0)),('first',(0,1)),('last',(0,-1)),('user',(0,0))]:
        z,v=arm(x[m],y[m],'strict')
        assert z['all_four_n']['always_'+('second' if m=='last' else m)]==72
        assert (v['balanced_credit'].mean(),v['first_mentioned'].mean())==expect
    print('Passed matched-order tests.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('original',type=Path,nargs='?')
    p.add_argument('swapped',type=Path,nargs='?')
    p.add_argument('--out',type=Path)
    p.add_argument('--selfcheck',action='store_true')
    args=p.parse_args()
    if args.selfcheck:
        return selfcheck()
    if not args.swapped:
        p.error('original and reversed paths required')
    out=analyze(read_rows(args.original,INDEX),read_rows(args.swapped,REVERSED))
    for m,info in out['completeness'].items():
        print(m,info)
    for m,stat in out['arms'].items():
        for mode in ('strict','unique_code'):
            a=stat[mode]
            print(m,mode,a['all'],a['all_four_n'])
            for key in ['balanced_credit','first_mentioned','credit_first_gap','display_first_gap']:
                d=a['estimates'][key]
                print(' ',key,d['pp'],d['scenario_ci'])
    if args.out:
        with args.out.open('x',encoding='utf-8') as f:
            json.dump(out,f,indent=2)
            f.write('\n')

if __name__=='__main__':
    main()
