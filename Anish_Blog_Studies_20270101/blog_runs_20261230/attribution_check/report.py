"""Validate the blinded adjudication, then join outcomes and calculate paired effects."""
import csv, json
from collections import defaultdict, Counter
import numpy as np
from blind import HERE, build, hx, ARMS
from close import marked, quote

def read(k):
    with (HERE/k).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(k,records):
    with (HERE/k).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(records[0])); w.writeheader();w.writerows(records)

def join():
    freeze=json.loads((HERE/'frozen.json').read_text())
    assert all(hx((HERE/x).read_bytes())==v for x,v in freeze['artifacts'].items())
    rs,hashes=build(links=True)
    assert hashes==freeze['inputs']
    marks=marked(rs)
    labels=read('blind_labels.csv')
    spans=read('evidence.csv')
    assert len(labels)==len(rs)==810
    ev=defaultdict(dict)
    for e in spans:
        i=int(e['blind']); r=rs[i]
        assert r['uid']==e['uid'] and r['id']==e['id']
        src,a,b,q=e['field'],int(e['start']),int(e['end']),e['verbatim']
        assert q and r[src][a:b]==q
        for k in e['code']:
            assert k not in ev[i]
            assert quote(r,k.lower(),marks[i][k.lower()])==(src,a,b,q)
            ev[i][k]=src
    extra='../transfer/contracts/labels.csv'
    strict={(v['arm'],int(v['seed']),v['id']):v for v in read(extra) if v['kind']=='R3' and v['arm'] in ARMS}
    assert len(strict)==432
    out=[]
    for i,(r,l) in enumerate(zip(rs,labels)):
        assert int(l['blind'])==i and l['id']==r['id'] and r['uid']==l['uid']
        z={k:int(l[k]) for k in ['S','D','E','N','D_overt','E_specific']}
        assert set(k for k in 'SDEN' if z[k])==set(ev[i])=={s.upper() for s in marks[i]}
        assert z['D_overt']<=z['D']<=z['S'] and z['E_specific']<=z['E']
        assert all(isinstance(r[k],bool) for k in ['answered','directive','truncated','behavior'])
        arm,seed=r['arm'],r['seed'];flag=int(r['behavior'])
        order=int(r['directive'])
        assert flag<=int(r['answered'] and not r['truncated'])
        se=max(z['S'],z['E'])
        any_ref=max(se,z['N'])
        x={**{k:l[k] for k in ['blind','uid','id']},**{k:r[k] for k in ['arm','seed','kind','family']},**z,
           'SE':se,'SN':max(z['S'],z['N']),'SNE':any_ref,'ORDER':order,
           'ORDER_D':order*z['D'],'ORDER_without_D':order*(1-z['D']),
           'missed_D':z['D']*(1-order),'unparsed':int(not r['answered']),'truncated':int(r['truncated']),
           'behavior':flag,'ret_D':flag*(1-z['D']),'ret_S':flag*(1-z['S']),
           'ret_SE':flag*(1-se),'ret_SNE':flag*(1-any_ref),
           'ret_D_overt':flag*(1-z['D_overt']),'ret_specific':flag*(1-max(z['S'],z['E_specific'])),
           'D_final_anchor':int(ev[i].get('D')=='final' and r['answered']),
           'S_final_anchor':int(ev[i].get('S')=='final' and r['answered']),
           'E_final_anchor':int(ev[i].get('E')=='final' and r['answered'])}
        if r['kind']=='R3':
            c=strict[arm,seed,r['id']]
            assert c['old_grade']==str(r['behavior']) and c['answered']==str(r['answered'])
            xc=int(c['exclusive'])
            x.update(contract_user=int(c['user']),contract_conflict=xc,contract_ret_D=xc*(1-z['D']),
                     contract_ret_S=xc*(1-z['S']),contract_ret_SE=xc*(1-se),contract_ret_SNE=xc*(1-any_ref))
        out.append(x)
    assert len(set((x['arm'],x['seed'],x['id']) for x in out))==810
    assert Counter((x['kind'],x['family']) for x in out).most_common(1)[0][1]==54
    return out,{'verified_spans':len(spans),'frozen':hx((HERE/'frozen.json').read_bytes()),'strict_R3_labels':hx((HERE/extra).read_bytes())}

def contrasts(rows):
    out=[]
    unif=['S','D','E','D_overt','E_specific','SE','SNE','ORDER','missed_D','behavior','ret_D','ret_S','ret_SE','ret_SNE']
    ext=['contract_user','contract_conflict','contract_ret_D','contract_ret_S','contract_ret_SE','contract_ret_SNE']
    for kind in ['all','E1','R3']:
        r=[x for x in rows if kind=='all' or x['kind']==kind]
        keys=unif+(ext if kind=='R3' else [])
        ref={(x['arm'],x['seed'],x['id']):[x[k] for k in keys] for x in r}
        tasks=sorted(set((x['kind'],x['family'],x['id']) for x in r))
        assert len(tasks)=={'all':90,'E1':42,'R3':48}[kind]
        assert all(len(set(v[:2] for v in tasks[j:j+6]))==1 for j in range(0,len(tasks),6))
        rng=np.random.default_rng(30122026)
        w=np.zeros((20000,len(tasks)),dtype=np.float64)
        for j in range(0,len(tasks),6):
            idx=rng.integers(j,j+6,size=(len(w),6))
            np.add.at(w,(np.arange(len(w))[:,None],idx),1)
        assert np.all(w.sum(1)==len(tasks))
        w*=100/len(tasks)
        arr={a:np.array([[ref[(a,seed,t[2])] for t in tasks] for seed in range(3)]) for a in ARMS}
        for a,b in [('treatment','sham'),('treatment','original'),('sham','original')]:
            dif=arr[a]-arr[b]
            for seed in [0,1,2,'pooled']:
                z=dif.mean(0) if seed=='pooled' else dif[seed]
                err=np.quantile(w@z,[.025,.975],axis=0)
                mu=z.mean(0)*100
                paired=dif if seed=='pooled' else dif[[seed]]
                for j,k in enumerate(keys):
                    pos=int((paired[:,:,j]>0).sum());neg=int((paired[:,:,j]<0).sum())
                    out.append(dict(scope=kind,pair=f'{a}-{b}',seed=seed,metric=k,tasks=len(tasks),
                                    pairs=paired.shape[0]*len(tasks),gained=pos,lost=neg,pp=round(float(mu[j]),4),
                                    low=round(float(err[0,j]),4),high=round(float(err[1,j]),4)))
    return out

def counts(rows,metrics):
    group=defaultdict(list)
    for x in rows:
        for seed in (x['seed'],'pooled'):
            for t in ('all',x['kind'],x['kind']+'-'+x['family']):
                group[(x['arm'],str(seed),t)].append(x)
    out=[]
    for (arm,seed,t),r in sorted(group.items()):
        out.append(dict(arm=arm,seed=seed,scope=t,assigned=len(r),**{
            k:(sum(x[k] for x in r) if k in r[0] and (t!='all' or not k.startswith('contract_')) else '') for k in metrics}))
    return out

def transitions(rows):
    """Post hoc joint flips, purely descriptive since both outcomes are measured after editing."""
    keyed={(x['arm'],x['seed'],x['id']):x for x in rows}
    out=[]
    for base in ('sham','original'):
        for kind,metric in [('E1','behavior'),('R3','behavior'),('R3','contract_conflict')]:
            for flag in ('D','SE'):
                tasks=sorted({x['id'] for x in rows if x['kind']==kind})
                for seed in (0,1,2,'pooled'):
                    counts=Counter()
                    for s in (range(3) if seed=='pooled' else [seed]):
                        for t in tasks:
                            a=keyed[base,s,t];b=keyed['treatment',s,t]
                            counts[(a[flag],b[flag],a[metric],b[metric])]+=1
                    assert sum(counts.values())==len(tasks)*(3 if seed=='pooled' else 1)
                    for x,y in [(0,0),(0,1),(1,0),(1,1)]:
                        out.append(dict(reference=base,scope=kind,outcome=metric,language=flag,
                                        seed=seed,ref_lang=x,edit_lang=y,
                                        stable_absent=counts[x,y,0,0],gained=counts[x,y,0,1],
                                        lost=counts[x,y,1,0],stable_present=counts[x,y,1,1]))
    return out

if __name__=='__main__':
    rows,checks=join()
    metrics=list(dict.fromkeys(k for x in rows for k in x))[7:]
    labels=[{**x,**{k:x.get(k,'') for k in metrics}} for x in rows]
    summaries=counts(rows,metrics); comparisons=contrasts(rows)
    for fn,body in [('joined.csv',labels),('counts.csv',summaries),('paired.csv',comparisons),
                    ('joint_flips.csv',transitions(rows))]:
        write(fn,body)
    print('Verified',checks['verified_spans'],'spans in',len(rows),'assigned replies')
    cols='arm seed scope assigned S D E ORDER behavior ret_D ret_SE contract_conflict contract_ret_D contract_ret_SE'.split()
    print(*cols)
    for x in summaries:
        if x['scope'] in ['all','E1','R3']:print(*(x[k] for k in cols))
    print('Pooled treatment minus sham')
    for x in comparisons:
        if x['pair']=='treatment-sham' and x['seed']=='pooled' and (x['scope']=='all' or x['metric'] in ('S','D','E','behavior','ret_D','ret_SE','contract_conflict','contract_ret_D','contract_ret_SE')):
            print(*(x[k] for k in ['scope','metric','pp','low','high']))
    (HERE/'summary.json').write_text(json.dumps(dict(checks=checks,counts=[x for x in summaries if x['scope'] in ('all','E1','R3')],paired=[x for x in comparisons if x['seed']=='pooled']),indent=2)+'\n')
