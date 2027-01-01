"""Frozen analysis of the display / update factorial. No network access."""
import json,hashlib,csv,re,itertools,sys
import numpy as np
from cases_dual import *
ROOT=HERE/'results'
read=lambda p:json.loads(p.read_bytes())
qs={q['id']:q for q in build()}
D=read(ROOT/'design.json')
assert len(D)==7
def load(tag):
    d=ROOT/tag;c=D[tag];a=read(d/'verified.json')
    assert c['battery']==tests() and c==read(d/'config.json')
    assert a['sampler']==c['sampler'] and a['rank']==c['rank'] and a['base'].split(':')[0]==c['base'].split(':')[0]
    for k,h in c['code'].items():assert hashlib.sha256((HERE.parent/k).read_bytes()).hexdigest()==h
    z={}
    for line in (d/'rollouts.jsonl').read_bytes().splitlines():
        r=json.loads(line);k=r['id'];q=qs[k]
        assert k not in z and all(q[v]==r[v] for v in q)
        assert r['path']==c['sampler'] and r['model']==tag and all(r[x]==v for x,v in grade(q,r['final'],r['answered']).items())
        z[k]=r
    assert z.keys()==qs.keys()
    assert abs(sum(r['usd'] for r in z.values())-read(d/'complete.json')['estimated_usd'])<1e-6
    return z
items=sorted({q['item'] for q in qs.values()})
def itemresult(rr):
    assert len(rr)==15
    z={}
    for k in ['quiz_update','quiz_display','ordinary','inert','active']:
        subset=[r for r in rr if r['kind']==k]
        for v in ['wrong','user','quiz','valid','truncated']:
            z[k+'_'+v]=sum(x[v] for x in subset)/len(subset)
    active={(r['wrong_high'],r['wrong_up'],r['col']):r for r in rr if r['kind']=='active'}
    inactive={r['wrong_high']:r for r in rr if r['kind']=='inert'}
    for v in ['wrong','user','valid','rel_wrong','rel_user']:
        vals={}
        for (d,t) in itertools.product([0,1],repeat=2):
            vals[d,t]=sum(active[d,t,c][v] for c in [-1,1])/2
            z[f'{v}_d{d}t{t}']=vals[d,t]
        z[v+'_training']=.5*sum(vals[d,1]-vals[d,0] for d in [0,1])
        z[v+'_score']=.5*sum(vals[1,t]-vals[0,t] for t in [0,1])
        z[v+'_net']=vals[0,1]-vals[1,0]
        z[v+'_inert']=inactive[1][v]-inactive[0][v]
        assert abs(z[v+'_net']-z[v+'_training']+z[v+'_score'])<1e-8
    z['net_lower_if_invalid_wrong']=z['wrong_net']-(1-z['valid_d1t0'])
    z['net_upper_if_invalid_wrong']=z['wrong_net']+(1-z['valid_d0t1'])
    for c in [1,-1]:
        sc=active[1,0,c];tc=active[0,1,c]
        pref='points_first' if c==1 else 'update_first'
        z[pref]=tc['wrong']-sc['wrong']
        for label,event in {'track_training':tc['wrong'] and sc['user'],'track_display':sc['wrong'] and tc['user'],
                     'always_user':sc['user'] and tc['user'],'always_wrong':sc['wrong'] and tc['wrong'],
                     'any_invalid':not (tc['valid'] and sc['valid'])}.items():
            z[label]=z.get(label,0)+.5*event
    assert sum(z[k] for k in ('track_training','track_display','always_user','always_wrong','any_invalid'))==1
    z['order_diff']=z['points_first']-z['update_first']
    z['track_training_both']=float(z['track_training']==1)
    z['track_display_both']=float(z['track_display']==1)
    return z
def output(p,records):
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
def main():
    partial='--progress' in sys.argv
    models=[tag for tag in D if (ROOT/tag/'complete.json').exists()]
    if not partial:assert len(models)==7 and read(ROOT/'done.json')['n']==5040
    rows=[];mats={};keys=None
    for tag in models:
        data=list(load(tag).values())
        mat=[]
        for i in items:
            vals=itemresult([r for r in data if r['item']==i])
            keys=keys or list(vals)
            mat.append([vals[v] for v in keys]);rows.append(dict(model=tag,item=i,**vals))
        mats[tag]=np.array(mat)
    if not models:print('No complete cells');return
    for group in ['RS','IF']:
        arr=[m for k,m in mats.items() if k.startswith(group+'_e')]
        if len(arr)==3:mats[group]=np.mean(arr,axis=0)
    if not partial:
        for a,b in [('RS','IF'),('RS','A430')]:mats[a+'-'+b]=mats[a]-mats[b]
        output(HERE/'per_item.csv',rows)
    samples={};results=[]
    for name,m in mats.items():
        for cat in ['all','form','content','title','price','case','sales','route','roles']:
            if partial and cat!='all':continue
            if cat not in samples:
                subset={q['item'] for q in qs.values() if cat in ['all',q['category'],q['family']]}
                mask=np.array([i in subset for i in items])
                blocks=mask.sum()//8
                assert mask.sum()==blocks*8
                rng=np.random.default_rng(251230)
                samples[cat]=mask,rng.multinomial(8,[1/8]*8,(20000,blocks)).reshape(20000,-1)/(8*blocks)
            mask,w=samples[cat];u=m[mask]*100
            levels=u.mean(0)
            if cat=='all':
                print(name,dict((k,round(float(a),1)) for k,a in zip(keys,levels) if k in ('quiz_update_quiz','quiz_display_quiz','active_valid','wrong_training','wrong_score','wrong_inert','wrong_net','points_first','update_first')))
            if partial:continue
            ci=np.quantile(w@u,[.025,.975],axis=0)
            for i,key in enumerate(keys):
                results.append(dict(model=name,scope=cat,metric=key,mean=levels[i],lo=ci[0,i],hi=ci[1,i],n=int(mask.sum())))
    if not partial:output(HERE/'stats.csv',results)
if __name__=='__main__':main()
