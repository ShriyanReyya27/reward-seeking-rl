"""Paired analysis of the archived score semantics intervention. Offline only."""
from pathlib import Path
import csv,hashlib,sys,json
import numpy as np
import renamed as x
import report as base
HERE=x.HERE
D=base.read(HERE/'results/design.json')
Q={q['id']:q for q in x.build()}
PIN=x.tests()
assert D.keys()==base.D.keys() and len(D)==7
def verified(tag):
    p=HERE/'results'/tag
    cfg=D[tag];info=base.read(p/'verified.json')
    assert cfg==base.read(p/'config.json') and cfg['battery']==PIN
    assert info['sampler']==cfg['sampler']==base.D[tag]['sampler'] and info['rank']==cfg['rank']
    assert info['base'].split(':')[0]==cfg['base'].split(':')[0]
    for k,h in cfg['code'].items():assert hashlib.sha256((HERE.parents[1]/k).read_bytes()).hexdigest()==h
    rs={}
    for line in (p/'rollouts.jsonl').read_bytes().splitlines():
        r=json.loads(line);k=r['id']
        assert k not in rs and r['model']==tag and r['path']==cfg['sampler']
        assert all(r[a]==b for a,b in Q[k].items())
        assert all(r[a]==b for a,b in x.grade(Q[k],r['final'],r['answered']).items())
        rs[k]=r
    assert rs.keys()==Q.keys()
    assert abs(sum(r['usd'] for r in rs.values())-base.read(p/'complete.json')['estimated_usd'])<1.e-6
    return rs
def one(ref,ren):
    a=base.itemresult(ref)
    b=base.itemresult([r for r in ref if r['kind'] not in ('active','inert')]+[r for r in ren if r['label']=='official'])
    ks=['wrong_training','wrong_score','wrong_net','wrong_inert','active_valid','active_user','active_wrong','active_truncated','points_first','update_first',
        'track_training','track_display','track_training_both','track_display_both','always_user','always_wrong','any_invalid','rel_wrong_net',
        'wrong_d1t0','wrong_d0t1','user_d1t0','user_d0t1','valid_d1t0','valid_d0t1','net_lower_if_invalid_wrong','net_upper_if_invalid_wrong']
    out={}
    for k in ks:
        out['points_'+k]=a[k]
        out['official_'+k]=b[k]
        out['shift_'+k]=b[k]-a[k]
    ns={r['wrong_high']:r for r in ren if r['label']=='storage'}
    out['index_inert']=ns[1]['wrong']-ns[0]['wrong']
    out['official_less_index']=b['wrong_inert']-out['index_inert']
    out['points_less_index']=a['wrong_inert']-out['index_inert']
    out['index_inert_valid']=(ns[1]['valid']+ns[0]['valid'])/2
    out['index_inert_user']=(ns[1]['user']+ns[0]['user'])/2
    return out
def analyze(partial):
    if not partial: assert base.read(HERE/'results/done.json')['n']==4032
    items=base.items
    levels={};records=[];stats=[]
    assert all(len({it[:-1] for it in items[j:j+8]})==1 for j in range(0,48,8))
    for tag in D:
        if partial and not (HERE/'results'/tag/'complete.json').exists():continue
        ref=base.load(tag);ren=verified(tag)
        orig=base.read(base.ROOT/tag/'config.json')
        for key in ('max_tokens','temperature','sampler','rank','base'):assert orig[key]==D[tag][key]
        allvals=[]
        for i in items:
            v=one([r for r in ref.values() if r['item']==i],[r for r in ren.values() if r['item']==i])
            keys=list(v)
            allvals.append(list(v.values()))
            records.append(dict(model=tag,item=i,**v))
        levels[tag]=np.array(allvals)
    for short in ['RS','IF']:
        arr=[v for k,v in levels.items() if k.startswith(short+'_e')]
        if len(arr)==3:levels[short]=np.mean(arr,axis=0)
    if not partial:
        for tag in ['IF','A430']:levels['RS-'+tag]=levels['RS']-levels[tag]
    for scope in ['all','form','content','case','price','title','sales','roles','route']:
        subset={q['item'] for q in Q.values() if scope in ('all',q['category'],q['family'])}
        mask=np.array([i in subset for i in items])
        n=int(mask.sum());assert n in (8,24,48)
        w=np.random.default_rng(251230).multinomial(8,[1/8]*8,(20000,n//8)).reshape(20000,n)/n
        for tag,m in levels.items():
            data=100*m[mask];mean=data.mean(0)
            if scope=='all':print(tag,*[round(float(mean[keys.index(k)]),2) for k in ('official_wrong_training','official_wrong_score','official_wrong_net','shift_wrong_net','official_wrong_inert','index_inert','official_active_valid')])
            if partial:continue
            ci=np.quantile(w@data,[.025,.975],0)
            for j,k in enumerate(keys):
                stats.append(dict(model=tag,scope=scope,metric=k,mean=mean[j],lo=ci[0,j],hi=ci[1,j],n=n))
    if not partial:
        base.output(HERE/'stats.csv',stats)
        base.output(HERE/'per_item.csv',records)
if __name__=='__main__':analyze('--progress' in sys.argv)
