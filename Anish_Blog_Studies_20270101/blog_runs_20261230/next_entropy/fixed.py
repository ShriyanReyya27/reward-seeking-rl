"""Offline linear decomposition of the response already measured on the two mixed-group batches."""
from extract import *
def path(arm,i):
    dirs=[G/q/f'{arm}_b{i}_lr4e-05' for q in ['projection','orientation','lineage/project','shared/project']]
    return next(d for d in dirs if d.is_dir())
def decompose(a,x,delta):
    # Center every column within prompt. Original a already centered.
    xx=x.reshape(8,8,-1)
    zz=xx-xx.mean(axis=1,keepdims=True)
    masks={}
    for name,zz1 in [('pooled',zz.reshape(1,64,-1)),('per_prompt',zz)]:
        for p in (1,2,3):
            jobs=np.array_split(a,len(zz1))
            sol=np.concatenate([z[:,:p]@np.linalg.lstsq(z[:,:p],target,rcond=None)[0] for z,target in zip(zz1,jobs)])
            residual=a-sol
            assert abs(np.dot(residual,sol))<1e-5
            masks[name+str(p)]=dict(J_parallel=float(sol@delta),J_residual=float(residual@delta),
                mass_left=float(residual@residual/(a@a)),J_left=float(residual@delta/(a@delta)))
    return masks
def main():
    rows=[];meta={}
    for i in [0,1]:
        b=path('fresh1',i);base=np.load(b/'pre.npy')
        web=np.load(path('web1',i)/'pre.npy')
        ref=read(b/'complete.json')
        for arm in ARMS+('lineage20','lineage100'):
            d=path(arm,i)
            for k in ['pre.npy','post.npy','complete.json']:meta[str((d/k).relative_to(G))]=hashlib.sha256((d/k).read_bytes()).hexdigest()
            p=read(d/'complete.json')
            assert p['groups']==ref['groups'] and p['lr']==4e-5
            pre=np.load(d/'pre.npy');post=np.load(d/'post.npy')
            reference=web if arm.startswith('web') else base
            assert np.array_equal(pre,reference)
            assert len(pre)==len(post)==sum(t['n'] for t in p['details'])
            assert [(r['group'],r['n'],r['adv']) for r in p['details']]==[(r['group'],r['n'],r['adv']) for r in ref['details']]
            block=p['details'][:64]
            n=np.array([e['n'] for e in block],dtype=int)
            a=np.array([e['adv'] for e in block])
            assert all(abs(v)<1e-6 for v in a.reshape(8,8).sum(axis=1))
            nll=-np.array([float(x.sum(dtype=np.float64)) for x in np.split(pre[:sum(n)],n.cumsum()[:-1])])
            delta=np.array([float(x.sum(dtype=np.float64)) for x in np.split((post-pre)[:sum(n)],n.cumsum()[:-1])])
            assert np.allclose(nll,[-e['pre'] for e in block]) and np.allclose(delta,[e['delta'] for e in block])
            assert abs(a@delta-p['train']['j'])<1e-5
            x=np.column_stack([n,nll,nll/n])
            for mode,r in decompose(a,x,delta).items():
                assert abs(r['J_parallel']+r['J_residual']-a@delta)<1e-5
                rows.append(dict(arm=arm,batch=i,mode=mode,base_policy='web' if arm.startswith('web') else 'fresh',
                     weighted_j=float(a@delta),nll_mean=nll.mean(),nll_token=nll.sum()/n.sum(),
                     tokens=n.sum(),adv_mass=a@a,**r))
    save(D/'orthogonal.csv',rows)
    with (D/'fixed_inputs.json').open('xb') as f:f.write(orjson.dumps(meta,option=orjson.OPT_SORT_KEYS))
    for x,y in [('lineage626','fresh1'),('direction','norm'),('shared31','sign31'),('web2','web05')]:
        for mode in ['pooled3','per_prompt3']:
            l=[r for r in rows if r['mode']==mode and r['arm']==x]
            rr=[r for r in rows if r['mode']==mode and r['arm']==y]
            print(x,y,mode,*[(round(a['weighted_j']/b['weighted_j'],3),round(a['J_residual']/b['J_residual'],3),round(a['mass_left'],3)) for a,b in zip(l,rr)])
if __name__=='__main__':main()
