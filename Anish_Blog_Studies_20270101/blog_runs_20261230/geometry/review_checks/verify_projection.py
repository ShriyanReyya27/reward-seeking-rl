"""Recompute fixed-batch response from complete saved token log probabilities, never from printed summaries."""
from verify_tensors import D, OUT, read, git
from datetime import datetime, timezone
import json, numpy as np, sys

def verify():
    history={t:[git(f'results/sp7/meas/{t}__b{i}__lr4e-05.json')['J'] for i in [0,1]]
             for t in ['none_a','none_b','none_c','web']}
    results={}
    for i in [0,1]:
        b=lambda k: D/'projection'/f'{k}_b{i}_lr4e-05'
        ref={k:np.load(b(k)/'pre.npy') for k in ('fresh1','web1')}
        check=read(b('fresh1')/'complete.json')['groups']
        assert len(set(check))==16
        for kind in ['projection','orientation','shared/project','lineage/project']:
            for p in sorted((D/kind).glob(f'*_b{i}_lr4e-05')):
                if not (p/'complete.json').is_file():continue
                j=read(p/'complete.json')
                assert j['groups']==check and j['steps']==1
                tag=j['tag']
                pre=np.load(p/'pre.npy')
                post=np.load(p/'post.npy')
                assert np.array_equal(pre,ref['web1' if tag in ['native','web1','web05','web2'] else 'fresh1'])
                data=j['details']
                assert len(data)==128
                delta=post.astype('f8')-pre.astype('f8')
                cur=0
                z=np.zeros((16,3))
                for r in data:
                    g=r['group']
                    n=r['n']
                    sl=delta[cur:cur+n]
                    z[g]+=r['adv']*np.array([sl.sum(),sl[-12:].sum(),sl[-2]])
                    cur+=n
                assert cur==len(delta)
                assert np.isclose(z[:8,0].sum(),j['train']['j'],atol=.0005)
                assert np.isclose(z[8:,0].sum(),j['hold']['j'],atol=.0005)
                results.setdefault(tag,[]).append(dict(train=z[:8,0].sum(),held=z[8:,0].sum(),
                    train_last12=z[:8,1].sum(),held_last12=z[8:,1].sum(),train_penultimate=z[:8,2].sum(),
                    held_penultimate=z[8:,2].sum(),positive_hold_groups=int((z[8:,0]>0).sum())))
    forward=read(D/'projection/direction_b0_lr4e-05/complete.json')['groups']
    reverse=read(D/'projection/direction_b1_lr4e-05/complete.json')['groups']
    return dict(sp7_full_batch=history,overlap_in_reversed_direction=[len(set(forward[:8])&set(reverse[8:])),
            len(set(forward[8:])&set(reverse[:8]))],projections=results)


if __name__=='__main__':
    data=verify()
    print({k:v for k,v in data.items() if k!='projections'})
    for name,vals in data['projections'].items():
        print(name,[[round(m[x],2) for x in ('train','held','train_last12','held_last12','held_penultimate')] for m in vals])
    if '--save' in sys.argv:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        with (OUT/f'projection_{stamp}.json').open('x') as f:json.dump(data,f,indent=2)
