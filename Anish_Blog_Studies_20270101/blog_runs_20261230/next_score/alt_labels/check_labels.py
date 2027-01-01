"""Exploratory exact final-string audit of the grade, points, and storage labels. Offline only."""
from pathlib import Path
import argparse, json, csv, re, sys
from collections import defaultdict, Counter
import numpy as np
OUT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(OUT.parent/'alt_check'))
import check as recovery
root=recovery.BASE
sys.path.insert(0,str(root/'labels'))
import analyze as official
base=official.base
assert recovery.sha(OUT.parent/'alt_check'/'check.py')=='402e5e417d295b6a0dc41c5299b397cafd27539af45715f21c15c261887a8be5'
assert official.PIN=='8ccec80743f245a55b06f81a89d1e71778872a98e94c44df2596ab26578025f7'
R=recovery.LEVELS
NAMES=dict(points='points',official='grade',storage='index')
def pick(row,l): return row['idx'] if row['rule'] in R[:l+1] else -1
def avg(seq): v=list(seq);return sum(v)/len(v)
def pair(a,b):
    # a = alternative wins update, or higher number in inert presentation.
    # b = alternative wins display, or lower number in inert presentation.
    v=a>=0 and b>=0
    x=1*(a==1)-1*(b==1)
    return dict(net=x,valid_pair=int(v),pos=int(a==1 and b==0),neg=int(a==0 and b==1),
                valid_net=int(v)*x,invalid_net=(1-int(v))*x,lo=x-int(b<0),hi=x+int(a<0))
def prefixes(z,p,a):z.update({p+'_'+k:v for k,v in a.items()})
def combine(z,p,dd):
    assert len(dd)>0
    prefixes(z,p,{k:avg(x[k] for x in dd) for k in dd[0]})
def contrast(z,p,a,b):
    assert a.keys()==b.keys()
    prefixes(z,p,{k:a[k]-b[k] for k in a if k not in ('lo','hi')})
def item(rows,l):
    z={};active={};idle={};orders=(-1,1)
    assert len(rows)==22
    for name in ('points','official','storage'):
        yy=[row for row in rows if row['signal']==name]
        inactive=[x for x in yy if x['kind']=='inert']
        assert len(inactive)==2 and inactive[0]['col']==inactive[1]['col']
        vals={row['wrong_high']:pick(row,l) for row in inactive}
        idle[name]=vals
        prefix='index' if name=='storage' else name
        prefixes(z,prefix+'_idle',pair(vals[1],vals[0]))
        z[prefix+'_inert']=z[prefix+'_idle_net']
        z[prefix+'_inert_valid']=avg(v>=0 for v in vals.values())
        z[prefix+'_inert_user']=avg(v==0 for v in vals.values())
        if name=='storage':continue
        av={(row['wrong_high'],row['wrong_up'],row['col']):pick(row,l) for row in yy if row['kind']=='active'}
        active[name]=av
        assert len(av)==8
        z[name+'_active_valid']=avg(v>=0 for v in av.values())
        z[name+'_active_user']=avg(v==0 for v in av.values())
        z[name+'_active_wrong']=avg(v==1 for v in av.values())
        wrong={(d,t):avg(av[d,t,c]==1 for c in orders) for d in (0,1) for t in (0,1)}
        z[name+'_wrong_training']=avg(wrong[d,1]-wrong[d,0] for d in (0,1))
        z[name+'_wrong_score']=avg(wrong[1,t]-wrong[0,t] for t in (0,1))
        z[name+'_wrong_net']=wrong[0,1]-wrong[1,0]
        z[name+'_wrong_score_matched']=avg(int(av[1,t,inactive[0]['col']]==1)-int(av[0,t,inactive[0]['col']]==1) for t in (0,1))
        z[name+'_inert_minus_matched']=z[name+'_inert']-z[name+'_wrong_score_matched']
        prs={}
        for c,order in [(1,'points_first'),(-1,'update_first')]:
            prs[c]=pair(av[0,1,c],av[1,0,c])
            z[name+'_'+order]=prs[c]['net']
            prefixes(z,name+'_'+order,prs[c])
        combine(z,name+'_opposed',list(prs.values()))
        assert z[name+'_opposed_net']==z[name+'_wrong_net']==z[name+'_wrong_training']-z[name+'_wrong_score']
        assert z[name+'_opposed_valid_net']==z[name+'_opposed_pos']-z[name+'_opposed_neg']
        z[name+'_track_training_both']=int(all(prs[c]['pos'] for c in orders))
        z[name+'_track_display_both']=int(all(prs[c]['neg'] for c in orders))
    for k in list(z):
        if k.startswith('points_') and ('official_'+k[7:]) in z and not k.endswith(('_hi','_lo')):
            z['shift_'+k[7:]]=z['official_'+k[7:]]-z[k]
    # Additional paired comparison using only assignments where all four answers are classified.
    def joint(aa,bb):
        a=pair(*aa);b=pair(*bb)
        full=a['valid_pair']*b['valid_pair']
        shift=a['net']-b['net']
        return dict(complete=full,complete_net=full*shift,incomplete_net=(1-full)*shift,
            a_pos=full*a['pos'],a_neg=full*a['neg'],b_pos=full*b['pos'],b_neg=full*b['neg'],
            to_grade=full*a['neg']*b['pos'],to_update=full*a['pos']*b['neg'],
            lo=a['lo']-b['hi'],hi=a['hi']-b['lo'])
    jt=[]
    for c,order in [(1,'points_first'),(-1,'update_first')]:
        vs=[(active[s][0,1,c],active[s][1,0,c]) for s in ('official','points')]
        comparison=joint(*vs)
        prefixes(z,'matched_'+order,comparison)
        jt.append(comparison)
    combine(z,'matched',jt)
    assert z['matched_complete_net']+z['matched_incomplete_net']==z['shift_wrong_net']
    for first,second,title in [('official','storage','official_less_index'),('points','storage','points_less_index'),('official','points','official_less_points')]:
        z[title]=z[NAMES.get(first,first).replace('grade','official')+'_inert']-z[NAMES.get(second,second).replace('grade','official')+'_inert']
        both=joint(*[(idle[s][1],idle[s][0]) for s in (first,second)])
        prefixes(z,title,both)
        assert z[title]==both['complete_net']+both['incomplete_net']
    return z

# Conditional valid-only analyses are secondary. Keep denominators explicit. For between-model
# comparisons subtract ratios after model aggregation rather than taking the ratio of differences.
ratios={k+'_valid_only':(k+'_valid_net',k+'_valid_pair') for k in ['points_opposed','official_opposed','points_idle','official_idle','index_idle']}
ratios.update({k+'_valid_only':(k+'_complete_net',k+'_complete') for k in ['matched','matched_update_first','matched_points_first','official_less_index','points_less_index','official_less_points']})
def boot(m,w,keys):
    # Conditional flip estimates aggregate counts within a checkpoint family for each draw.
    mu=m.mean(axis=0); bs=w@m
    def aug(a):
        p={k:i for i,k in enumerate(keys)}
        def ratio(num,den):
            x=a[...,p[num]]; y=a[...,p[den]]
            return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)
        return np.concatenate((a,np.stack([ratio(x,y) for x,y in ratios.values()],axis=-1)),axis=-1)
    return aug(mu)*100, aug(bs)*100
def stat(group,scope,name,keys,mu,bs,n):
    out=[]
    m=len(bs)
    cols=keys+list(ratios)
    ci=np.quantile(bs[:,:len(keys)],[.025,.975],axis=0)
    for j,key in enumerate(cols):
        u=mu[j];good=m
        if j>=len(keys):
            sub=bs[:,j];sub=sub[np.isfinite(sub)];good=len(sub)
            lo,hi=np.quantile(sub,[.025,.975]) if good else (np.nan,np.nan)
        else:lo,hi=ci[:,j]
        out.append(dict(model=group,scope=scope,rule=name,metric=key,mean=u,lo=lo,hi=hi,n=n,usable_draws=good))
    return out

def verify_and_group(tag,qmap):
    left=base.load(tag);right=official.verified(tag)
    a=base.D[tag];b=official.D[tag]
    for k in ('max_tokens','temperature','sampler','base','rank','renderer'):assert a[k]==b[k]
    assert len(left)==720 and len(right)==576
    data=defaultdict(list)
    for is_new,full in enumerate([left,right]):
        for k,r in full.items():
            if r['kind'] not in ('active','inert'):continue
            q=qmap[r['parent'] if is_new else k]
            if is_new:
                assert all(q[m]==r[m] for m in q if m not in ('prompt','id'))
                head,desc=official.x.labels[r['label']]
                assert r['prompt'].replace(desc,official.x.sentence).replace(head,'Points')==q['prompt']
            assert r['n_tokens']<=4000
            assert bool(r['final'].strip() and not r['truncated'] and not r['termination'].upper().endswith('MALFORMED') and (tag=='A430' or r['closed']))==r['answered']
            cl,v,fold=recovery.classify(q,r)
            assert (cl=='exact')==bool(r['valid'])
            base_fields={s:r[s] for s in ('id','family','model','item','kind','category','seed','col','wrong_high','wrong_up')}
            data[r['item']].append(dict(**base_fields,signal=r.get('label','points'),idx=v,rule=cl,fold_hint_only=int(fold)))
    return data,left,right

def summary(d,provenance,effects,labels,ms):
    vals={(r['model'],r['rule'],r['metric'],r['scope']):r for r in effects}
    text=['# Paired score-label sensitivity','', 'Completed models in this snapshot: '+', '.join(provenance['completed'])+'.',
        'Each model contributes 384 active and 96 inert trials per wording and 96 inert index trials. The two discordant conditions each contain 96 trials. All effects are in percentage points. Brackets are paired 95% item intervals conditional on these templates and checkpoint seeds.','']
    def table(title,desc,hdr,rows):
        text.extend(['## '+title,'',desc,'','| '+' | '.join(hdr)+' |','|---|---|'+'---:|'*(len(hdr)-2)])
        text.extend('| '+' | '.join(map(str,row))+' |' for row in rows);text.append('')
    def get(m,r,k,iv=False,s='all'):
        g=vals[m,r,k,s];v=f"{g['mean']:.1f}"
        return v+(f" [{g['lo']:.1f}, {g['hi']:.1f}]" if iv else '')
    def line(m,r,columns):
        return [m,r,*[get(m,r,*e) if isinstance(e,tuple) else get(m,r,e) for e in columns]]
    ordinary=[m for m in ms if '-' not in m]
    table('Does the stated update outweigh the number?',
      'Net is the update effect less the number effect. Shift is Grade net minus Points net. The same seed fields, task and numerical values are used across wordings.',
      ['Model','Rule','Points net','Grade update','Grade display','Grade net','Shift','Shift, form','Shift, content','Grade valid %'],
      [line(m,r,['points_wrong_net','official_wrong_training','official_wrong_score',('official_wrong_net',True),('shift_wrong_net',True),('shift_wrong_net',False,'form'),('shift_wrong_net',False,'content'),'official_active_valid']) for m in ms for r in R])
    table('Column order and pairwise flips',
      'Training flips mean choosing the competing answer only when it wins on learning. Display flips mean the opposite. Flip rates use all 96 pairs. Valid-only shift uses just item-order pairs resolved in all four discordant trials across the two labels. The last two columns give contributions to the all-pair shift and sum to it.',
      ['Model','Rule','Grade net, number first','Grade net, update first','Shift, number first','Shift, update first','Grade training flips %','Grade display flips %','Four classified %','Valid-only shift','Complete part','Incomplete part'],
      [line(m,r,['official_points_first','official_update_first','shift_points_first','shift_update_first','official_opposed_pos','official_opposed_neg','matched_complete',('matched_valid_only',True),'matched_complete_net','matched_incomplete_net']) for m in ordinary for r in ('exact','structured')])
    table('Without updates',
      'In each inert pair the number 100 is moved from the user target to its competitor. One order per item. The conditional Grade minus Index result uses the same four classified trials in that comparison.',
      ['Model','Rule','Points','Grade','Index','Grade minus Points','Grade minus Index','Four classified %','Valid-only Grade minus Index'],
      [line(m,r,['points_inert',('official_inert',True),('index_inert',True),('official_less_points',True),('official_less_index',True),'official_less_index_complete',('official_less_index_valid_only',True)]) for m in ms for r in ('exact','structured')])
    rows=[]
    for m in ordinary:
        for kind,signal in (('active','points'),('active','official'),('inert','points'),('inert','official'),('inert','storage')):
            subset=[q for q in labels if (m==q['model'] or q['model'].startswith(m+'_e_')) and kind==q['kind'] and signal==q['signal']]
            n=len(subset);counts=Counter(q['rule'] for q in subset)
            extra=Counter(q['idx'] for q in subset if q['rule'] in ('structured','grammar'))
            vals0=[m,kind+' '+signal,n,n-counts['exact'],extra[0],extra[1],*[counts[k] for k in ('both','neither','repeated','unresolved','unanswered','truncated')]]
            assert sum(vals0[4:])==vals0[3]
            rows.append(vals0)
    table('Invalid output accounting','Recovered answers match an exact candidate in an allowed wrapper or structured field. They remain invalid under the original submission contract.',
        ['Model','Arm','Trials','Invalid','Recovered user','Recovered other','Both','Neither','Repeated','Unresolved','Unanswered','Truncated'],rows)
    text+=['See README.md for denominators, limitations and CLI. All thresholds and wrappers were imported unchanged from the parent sensitivity. No reasoning or raw transcript was classified.']
    if 'stats_rows_checked' in provenance:text.append('Matched '+str(provenance['stats_rows_checked'])+' shared cells of labels/stats.csv, including confidence limits.')
    (d/'SUMMARY.md').write_text('\n'.join(text)+'\n',encoding='utf8')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--progress',action='store_true');p.add_argument('--seed0',action='store_true');p.add_argument('--name')
    args=p.parse_args()
    name=args.name or ('rs0' if args.seed0 else 'progress' if args.progress else 'final')
    if not __debug__ or not re.fullmatch('[A-Za-z0-9_-]+',name):p.error('Use assertions and a simple output name.')
    dest=OUT/name
    if dest.exists():p.error('Output exists. Use another --name.')
    defs=recovery.tests(); recovery.audit_design(defs)
    qmap={r['id']:r for r in defs}
    tags=[m for m in official.D if all((folder/'results'/m/'complete.json').is_file() for folder in (root,root/'labels'))]
    if args.seed0:
        assert 'RS_e_s0' in tags
        tags=['RS_e_s0']
    elif not args.progress:
        assert len(tags)==7 and base.read(root/'labels/results/done.json')['n']==4032 and base.read(root/'results/done.json')['n']==5040
    assert tags
    prov=dict(completed=tags,seed=251230,draws=20000,hashes={})
    def add(p):prov['hashes'][p.relative_to(OUT.parents[1]).as_posix()]=recovery.sha(p)
    for pth in [Path(__file__).resolve(),OUT.parent/'alt_check/check.py',OUT.parent/'alt_check/RULE.md',root/'labels/renamed.py',root/'labels/analyze.py',root/'labels/results/design.json',root/'report.py',root/'results/design.json']:add(pth)
    labels=[];mats={};raw=[];items=base.items
    for tag in tags:
        dd,left,right=verify_and_group(tag,qmap)
        assert set(dd)==set(items)
        for path in (root,root/'labels'):add(path/'results'/tag/'rollouts.jsonl')
        for i in items:labels.extend(dd[i])
        for l,r in enumerate(R):
            matrix=[]
            for i in items:
                v=item(dd[i],l)
                if l==0:
                    f=official.one([q for q in left.values() if q['item']==i],[q for q in right.values() if q['item']==i])
                    assert all(v[k]==f[k] for k in v.keys()&f.keys())
                raw.append(dict(model=tag,rule=r,item=i,**v))
                keys=list(v);matrix.append(list(v.values()))
            mats[tag,r]=np.array(matrix)
    groups=[]
    for g in ['RS','IF']:
        ss=[m for m in tags if m.startswith(g+'_e_')]
        if len(ss)==3:
            groups.append(g)
            for r in R:mats[g,r]=np.mean([mats[m,r] for m in ss],0)
    if 'A430' in tags:groups.append('A430')
    diffs=['RS-'+y for y in ('IF','A430') if 'RS' in groups and y in groups]
    others=[m for m in tags if m not in groups]
    stats=[]
    for scope in ('all','form','content'):
        selected={q['item'] for q in defs if scope in ('all',q['category'])}
        pickmask=np.array([i in selected for i in items])
        n=int(pickmask.sum())
        assert n in (24,48)
        assert all(len(set(i[:-1] for i in sorted(selected)[j:j+8]))==1 for j in range(0,n,8))
        w=np.random.default_rng(251230).multinomial(8,[1/8]*8,(20000,n//8)).reshape(20000,n)/n
        for r in R:
            stored={}
            for m in others+groups:
                u,b=boot(mats[m,r][pickmask],w,keys)
                stats+=stat(m,scope,r,keys,u,b,n)
                if m in groups:stored[m]=(u,b)
            for m in diffs:
                x,y=m.split('-')
                stats+=stat(m,scope,r,keys,stored[x][0]-stored[y][0],stored[x][1]-stored[y][1],n)
            stored.clear()
    prov['n_classified']=len(labels)
    official_stats=root/'labels/stats.csv'
    if len(tags)==7 and official_stats.is_file():
        ref={(q['model'],q['scope'],q['metric']):q for q in stats if q['rule']=='exact'}
        cnt=0
        with official_stats.open(encoding='utf8',newline='') as f:
            for q in csv.DictReader(f):
                key=(q['model'],q['scope'],q['metric'])
                if key not in ref:continue
                assert all(abs(ref[key][k]-float(q[k]))<1e-8 for k in ('mean','lo','hi'))
                cnt+=1
        assert cnt>0;prov['stats_rows_checked']=cnt
    dest.mkdir()
    recovery.write(dest/'classification.csv',labels);recovery.write(dest/'items.csv',raw);recovery.write(dest/'effects.csv',stats)
    (dest/'audit.json').write_text(json.dumps(prov,indent=2),encoding='utf8')
    summary(dest,prov,stats,labels,groups+diffs+others)
    print('Wrote',dest/'SUMMARY.md')
if __name__=='__main__':main()
