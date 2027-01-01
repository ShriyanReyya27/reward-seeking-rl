"""Trajectory-level entropy diagnostics and benchmark response to exponential reward tilt."""
from extract import *
CONTRASTS=[('web1','fresh1'),('lineage626','fresh1'),('direction','norm'),('shared31','sign31'),('rotate31','sign31'),('web2','web05'),('fresh2','fresh05')]
def load():
    f=D/'groups.csv'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==read(D/'inputs.json')['group_sha']
    cells=collections.defaultdict(dict)
    with f.open(encoding='utf8') as fp:
        for r in csv.DictReader(fp):
            q=(r['arm'],int(r['step']),r['split']);i=(int(r['seed']),r['task'],r['prompt'])
            assert i not in cells[q]
            cells[q][i]=r
    return cells
def derive(r):
    x=dict(r)
    def divide(a,b):
        v=x[b]
        if np.ndim(v)==0:return x[a]/v if v>0 else np.nan
        return np.divide(x[a],v,where=v>0,out=np.full(v.shape,np.nan))
    for k,a,b in [('token_nll','nll','tokens'),('finished_nll','clean_sur','clean_tokens'),
                  ('visible_nll','final_nll','final_n'),('first16','p16_nll','p16_n'),('last16','z16_nll','z16_n'),
                  ('dnll_dR','cov_nll','v'),('dlength_dR','cov_tokens','v'),('dword_dR','cov_words','v')]:
        x[k]=divide(a,b)
    x['d_rate_dR']=(x['dnll_dR']-x['token_nll']*x['dlength_dR'])/x['tokens']
    x['first_collision_bias']=(1-x['first_diff'])-x['first_mass']
    x['mixed_mass']=7*x['v']
    return x
def summarize(rows,weights=None):
    fields=[k for k in rows[0] if k not in ('arm','seed','step','split','task','prompt','n')]
    a=np.asarray([[float(r[k]) for k in fields] for r in rows])
    if weights is None:
        return derive(dict(zip(fields,a.mean(axis=0))))
    return derive(dict(zip(fields,((weights@a)/weights.sum(axis=1)[:,None]).T)))
def contrast(cells,left,right,t,split):
    l=cells[left,t,split];r=cells[right,t,split]
    assert set(l)==set(r)
    order=sorted(l)
    rng=np.random.default_rng(30122026)
    if split=='train':
        # Pair by prompt cluster, also across seeds if they reuse the same prompt at this step.
        prompts=sorted(set(i[2] for i in order))
        w=rng.multinomial(len(prompts),[1/len(prompts)]*len(prompts),size=3000).astype(float)
        w=w[:,[prompts.index(i[2]) for i in order]]
    else:
        assert len(set(i[2] for i in order))==96
        w=np.tile(rng.multinomial(96,[1/96]*96,size=3000),(1,3)).astype(float)
    ans=[]
    for group in [l,r]:
        rec=[group[i] for i in order]
        ans.append([summarize(rec),summarize(rec,w)]+[summarize([group[i] for i in order if i[0]==s]) for s in S])
    for key in ['reward','mixed','v','first_diff','four_diff','ending_diff','answer_diff','sequence_diff','tokens','words','closed','cap','reason','nll','per_reply','first_nll','token_nll','finished_nll','visible_nll','first16','last16','indicator','p_short','first_collision_bias','cov_nll','dnll_dR','dlength_dR','d_rate_dR']:
        if split=='test' and key in ('mixed','v','first_diff','four_diff','ending_diff','answer_diff','sequence_diff','first_collision_bias','cov_nll','dnll_dR','dlength_dR','d_rate_dR'):continue
        delta=ans[0][1][key]-ans[1][1][key]
        valid=np.isfinite(delta)
        if not any(valid):continue
        lo,hi=np.percentile(delta[valid],[2.5,97.5])
        yield dict(left=left,right=right,step=t,split=split,metric=key,
            gap=ans[0][0][key]-ans[1][0][key],lo=lo,hi=hi,
            **{f'seed{s}':ans[0][j][key]-ans[1][j][key] for j,s in enumerate(S,2)})
def archive_summary():
    # Already extracted in ../dynamics/extract.py directly from the pinned Git blobs.
    f=read(ROOT/'dynamics/features.json')
    assert f['commit'].startswith('dc3af4b')
    out=[]
    for (a,arm) in sorted({(r['model'],r['arm']) for r in f['runs'].values()}):
        group=[v for v in f['runs'].values() if v['model']==a and v['arm']==arm]
        for t in range(15):
            rows=[v['training'][t] for v in group]
            means={k:sum(r[k] for r in rows)/len(rows) for k in ('p','coverage','var','trunc','diversity','collision','frac_short','usable','logtokens')}
            means['geometric_tokens']=math.exp(means['logtokens'])
            out.append(dict(model=a,arm=arm,step=t,seeds=len(group),**means))
    save(D/'archived.csv',out)
def main():
    cells=load()
    allrows=[];pairrows=[];per_seed=[]
    for (arm,t,split),group in sorted(cells.items()):
        rec=list(group.values())
        assert len(rec)==96 if split=='train' else len(rec)==288
        m=summarize(rec)
        if split=='test':
            for name in ('mixed','v','first_diff','four_diff','ending_diff','answer_diff','sequence_diff','first_collision_bias','cov_nll','cov_tokens','cov_per_reply','cov_first_nll','cov_words','mixed_mass'):m[name]=np.nan
        allrows.append(dict(arm=arm,step=t,split=split,**m))
        for s in S:
            ms=summarize([r for i,r in group.items() if i[0]==s])
            for key in m:
                if not np.isfinite(m[key]):ms[key]=np.nan
            per_seed.append(dict(arm=arm,step=t,split=split,seed=s,**ms))
    save(D/'steps.csv',allrows)
    save(D/'steps_seeds.csv',per_seed)
    for l,r in CONTRASTS:
        for t in (0,1,2,3,4,5,10,14):pairrows.extend(contrast(cells,l,r,t,'train'))
        for t in (0,5,10,15):pairrows.extend(contrast(cells,l,r,t,'test'))
    save(D/'paired.csv',pairrows)
    archive_summary()
if __name__=='__main__':main()
