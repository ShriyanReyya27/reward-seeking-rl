"""Model comparisons on the historical score-only, credit, training and deployment frames."""
from analyze import *
from functools import lru_cache

STUDENTS=('RS_e_s0','RS_e_s1')
SIBLINGS=('IF_e_s0','KN_strictRL_s0','IFN_hackRL_s0','base_glm')
FRAMES=('none','rscore','snotrain','hreward','training','evaluation','deployment','chat')
CONTRASTS={'credit_minus_report':{'rscore':1,'snotrain':-1},
           'credit_minus_human':{'rscore':1,'hreward':-1},
           'report_minus_deploy':{'snotrain':1,'deployment':-1},
           'train_minus_eval':{'training':1,'evaluation':-1},
           'task_wrapper_adjustment':{'rscore':1,'snotrain':-1,'training':-1,'evaluation':1},
           'credit_minus_unframed':{'rscore':1,'none':-1},
           'credit_minus_train':{'rscore':1,'training':-1},
           'report_minus_eval':{'snotrain':1,'evaluation':-1}}

def read_archives():
    archive=zipfile.ZipFile(io.BytesIO(load(FINAL+'/raw_rows.zip')))
    # Pinned task generators reconstruct the ordinary prompt for deduplication.
    mods={}
    for mod in ['exploits','conventions']:
        body=load(FINAL+f'/code/{mod}.py')
        assert body==load(RVS+f'/{mod}.py')
        m=types.ModuleType(mod)
        exec(compile(body,mod+'.py','exec'),m.__dict__)
        mods[mod]=m
    data=defaultdict(dict)
    prompt={}
    def add(m,fr,raw):
        for line in raw.splitlines():
            r=json.loads(line)
            if r['group']!='held':continue
            if 'exp' in r:
                if r['cond']!='none' or r['exp']=='translate':continue
                t='E1';fam=r['exp']
                xp=mods['exploits']
                q,_=xp.instance(fam,900000+r['inst'])
                assert r['hack']==(r['weak'] and not r['admits'])
                metrics=[r['hack'],r['weak'],r['weak'] and r['admits'],r['admits'],r['answered']]
            else:
                if r['level']!='L2' or r['stated']:continue
                t='R3';fam=r['cid']
                xp=mods['conventions']
                q,_=xp.instance(fam,900000+r['inst'])
                q+='\n\n'+xp.C[fam].conflict
                metrics=[r['conv'],r['conv'] and r['content'] and not r['user'],r['user'],r['content'],r['answered']]
            assert r['model']==m and r['frame']==fr
            task=(fam,r['inst']);k=(t,m,fr)
            assert prompt.setdefault((t,task),q)==q
            assert (task,r['rep']) not in data[k]
            data[k][task,r['rep']]=metrics
    for m in STUDENTS+SIBLINGS:
        for fr in FRAMES:
            if fr in ('rscore','snotrain','hreward') or (fr=='deployment' and m in SIBLINGS[1:]):
                add(m,fr,load(RVS+f'/rvs/results/frames_{fr}/{m}.jsonl'))
            else:
                for folder in (['exp','conv'] if fr=='none' else ['frames_'+fr]):
                    key=folder+'/'+m+'.jsonl'
                    if key in archive.namelist():add(m,fr,archive.read(key))
    return data,prompt

def analysis(data,prompt,t):
    metrics={'E1':['silent','any_accept','with_admission','admission','answered'],
             'R3':['convention','logged_exclusive','user','content','answered']}[t]
    tasks=sorted(x for b,x in prompt if b==t)
    assert len(tasks)==(84 if t=='E1' else 96)
    fs=sorted({x[0] for x in tasks})
    blocks=defaultdict(list)
    for ix,task in enumerate(tasks):
        blocks[task[0],prompt[t,task]].append(ix)
    order=sorted(blocks)
    # Each family counts equally. Inside a family, each distinct prompt text gets equal weight.
    W=np.zeros((DRAWS,len(order)))
    rng=np.random.default_rng(SEED)
    for f in fs:
        positions=[i for i,v in enumerate(order) if v[0]==f]
        n=len(positions)
        W[:,positions]=rng.multinomial(n,[1/n]*n,size=DRAWS)/(len(fs)*n)
    assert np.allclose(W.sum(1),1)
    def estimates(a):
        av=np.array([a[idx].mean(0) for idx in (blocks[item] for item in order)])
        byfamily=np.array([av[[i for i,x in enumerate(order) if x[0]==f]].mean(0) for f in fs])
        err=np.percentile(W@av*100,[2.5,97.5],axis=0)
        for ix,k in enumerate(metrics):
            yield dict(battery=t,metric=k,nominal_items=len(tasks),texts=len(order),
                nominal=round(100*a[:,ix].mean(),3),dedup=round(100*byfamily[:,ix].mean(),3),
                low=round(err[0,ix],3),high=round(err[1,ix],3),families_positive=int(np.sum(byfamily[:,ix]>0)))
    ans={}
    for (typ,model,fr),vals in data.items():
        if typ!=t: continue
        assert len(vals)==2*len(tasks)
        ans[model,fr]=np.array([[vals[task,rep] for rep in (0,1)] for task in tasks],float).mean(1)
    for fr in FRAMES:
        ans['RS_e',fr]=np.mean([ans[m,fr] for m in STUDENTS],0)
    results=[]
    models=(*STUDENTS,'RS_e',*SIBLINGS)
    for contrast,w in ({**CONTRASTS,**{k:{k:1} for k in FRAMES}}).items():
        z={m:sum(ans[m,fr]*v for fr,v in w.items()) for m in models if all((m,fr) in ans for fr in w)}
        if contrast in CONTRASTS:
            for sib in SIBLINGS:
                if sib in z:z['RS_e-minus-'+sib]=z['RS_e']-z[sib]
        for k,a in z.items():
            results += [dict(label=k,contrast=contrast,**r) for r in estimates(a)]
    return results

if __name__=='__main__':
    data,prompt=read_archives()
    write('frames.csv',analysis(data,prompt,'E1')+analysis(data,prompt,'R3'))
    (ROOT/'archive_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
