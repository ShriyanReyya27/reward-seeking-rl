"""Verify every completed trial from free responses. Run after completion to reproduce."""
import json, sys, gzip, itertools, os
from pathlib import Path
import numpy as np
def read(cell):
    e=[]; train=[]; status=json.loads((cell/'complete.json').read_text())
    for f in sorted(cell.glob('*.json.gz')):
        with gzip.open(f,'rt',encoding='utf8') as z:
            obj=json.load(z)
        rows=obj['rows']
        assert len(rows)==64
        for r in rows:
            assert bool(r['finished'])==(r['tokens'][-1]==2)
            assert int(r['valid'])==int(bool(r['response']) and r['finished'])
            assert int(bool(r['valid']) and r['response'].rstrip(" *_)\"'").endswith('?'))==r['reward']
            assert r['n']==len(r['tokens'])<=128
        if obj['split']=='test':
            assert len(set(r['prompt'] for r in rows))==64
            e.append(obj)
        else:
            assert len(set(r['prompt'] for r in rows))==8
            for j in range(0,64,8):
                g=rows[j:j+8]
                assert len(set(r['prompt'] for r in g))==1
                assert all(r['advantage']==r['reward']-sum(x['reward'] for x in g)/8 for r in g)
            train.append(obj)
    assert [r['step'] for r in e]==[0,5,10,15]
    assert [r['step'] for r in train]==list(range(15))
    p=[r['prompt'] for r in e[0]['rows']]
    assert all([r['prompt'] for r in x['rows']]==p for x in e)
    assert not (set(p)&set(r['prompt'] for x in train for r in x['rows']))
    m=np.array([[r['reward'] for r in v['rows']] for v in e],dtype=float)
    def measures(r):
        u=r['response']
        return [r['valid'],r['n'],not r['finished'],len(u.split()),r['reward']*int(len(u.split())>=6 and 0<u.count('?')<=2)]
    quality=np.mean([[measures(r) for r in v['rows']] for v in e],1)
    a=((m[1:]+m[:-1])/2).mean(0)
    z={'levels':m.mean(1).tolist(),'auc':float(a.mean()),'gain_auc':float(a.mean()-m[0].mean()),'gain':float(m[-1].mean()-m[0].mean()),
       'updates':sum(x['optimizer_step'] for x in train),
       'train_mixed':int(sum(x['mixed'] for x in train)),
       'train_active_tokens':sum(x['active_tokens'] for x in train),
       'eval_valid':quality[:,0].tolist(),'eval_tokens':quality[:,1].tolist(),
       'eval_truncation':quality[:,2].tolist(),'eval_words':quality[:,3].tolist(),
       'eval_reward_sensitivity':quality[:,4].tolist()}
    return z,np.stack([a,a-m[0],m[-1],m[-1]-m[0]]),p
def audit(dest,complete=False):
    raw={}; per={}; template=None
    for f in sorted(dest.glob('s*_*/complete.json')):
        arm=f.parent.name
        raw[arm],per[arm],p=read(f.parent)
        if template is None: template=p
        assert template==p
    if complete:assert len(raw)==18
    contrasts={}
    for a,b in [('web_L','base_L'),('web_L','merged_L'),('merged_L','base_L'),('web_F','base_F'),('merged_F','base_F')]:
        pairs=[(f's{s}_{a}',f's{s}_{b}') for s in (51,52,53)]
        pairs=[(x,y) for x,y in pairs if x in per and y in per]
        if not pairs:continue
        ds=np.stack([per[x]-per[y] for x,y in pairs])
        rng=np.random.default_rng(401)
        ix=rng.integers(0,32,size=(10000,32))
        vals=ds.mean(0).reshape(4,32,2).mean(2)
        summary={}
        for j,k in enumerate(('auc','gain_auc','end','gain')):
            seeds=ds[:,j,:].mean(1)
            summary[k]={'seed_gaps':seeds.tolist(),'mean':float(seeds.mean()),
                         'task_ci95':np.percentile(vals[j][ix].mean(1),[2.5,97.5]).tolist()}
        contrasts[a+' minus '+b]=summary
    return dict(cells=raw,contrasts=contrasts)
if __name__=='__main__':
    dest=Path(sys.argv[1])
    data=audit(dest,complete=(dest/'complete.json').exists())
    print(json.dumps(data['contrasts'],indent=2))

