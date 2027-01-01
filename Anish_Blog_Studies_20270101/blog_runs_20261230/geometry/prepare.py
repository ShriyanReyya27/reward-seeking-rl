"""Prepare and verify function-preserving rank-8 interventions on actual Tinker adapter tensors."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from export import D,BASE,CACHE,save
from safetensors.numpy import load_file,save_file
import numpy as np,hashlib,json,re,tinker,sys,time
VARIANTS=('web1','web2','web05','fresh1','fresh2','fresh05','direction','norm')
def norm(x):
    return np.sqrt(np.sum(x*x,axis=(-2,-1),dtype=np.float64,keepdims=True)) if x.size else np.array(0.)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(t):
    src=CACHE/t/'adapter_model.safetensors'
    assert sha(src)==json.loads((D/(t+'_shapes.json')).read_text())['sha256']
    return load_file(src)
def paths():
    return D/'uploaded'
def log(name,rec):
    with (D/'operations.jsonl').open('a') as f:f.write(json.dumps(dict(name=name,at=time.time(),**rec))+'\n')
def check():
    for p in [D.parent/'PAUSE',D.parent/'eval/results/BILLING_STOP.json', D/'STOP']:
        if p.exists():raise SystemExit('stop marker')
def make(name,w,h):
    assert name in VARIANTS
    out={}
    for k,f in h.items():
        v=w[k]
        assert f.dtype==v.dtype==np.float32 and f.shape==v.shape
        a='.lora_A.' in k
        if name in ('direction','norm'):
            if not np.any(f):
                out[k]=np.zeros_like(f)
            elif name=='direction':
                out[k]=v
            else:
                n=norm(f)
                assert np.all(n>0)
                out[k]=f*(norm(v)/n).astype('float32')
                assert np.allclose(norm(v),norm(out[k]),atol=2e-7,rtol=2e-6)
        else:
            r=2. if name.endswith('2') else .5 if name.endswith('05') else 1.
            x=v if name.startswith('web') else f
            y=x*r if a else x/r
            assert np.array_equal(x,y/r if a else y*r)
            out[k]=y
        assert np.isfinite(out[k]).all()
    return out
def verify(w,h):
    assert w.keys()==h.keys()
    z={}
    for k,f in h.items():
        if '.lora_A.' in k and f.size:
            j=k.replace('lora_A','lora_B')
            assert np.any(f)!=np.any(h[j]),(k,j,norm(f).max(),norm(h[j]).max())
            i=k if np.any(f) else j
            a='A' if i==k else 'B'
            z[a]=z.get(a,0)+1
    print('nonzero initialization factors',z)
    for name,v in [('web',w),('fresh',h)]:
        q={k:float(np.linalg.norm(norm(v[k]).ravel())) for k in v}
        print(name,[(t,np.sqrt(sum(y*y for k,y in q.items() if 'lora_'+t in k))) for t in 'AB'])
        if not (D/(name+'_norms.json')).exists():save(D/(name+'_norms.json'),q)
def upload(name,w,h,rc):
    check()
    meta=paths()/(name+'.json')
    if meta.exists():return
    request=paths()/(name+'_started.json')
    assert not request.exists(),'inspect previous upload first'
    tmp=CACHE/'staging.safetensors'
    obj=make(name,w,h)
    save_file(obj,tmp)
    del obj
    d=sha(tmp)
    print('put',name,d[:10],tmp.stat().st_size,flush=True)
    save(request,dict(name=name,sha=d,t=time.time()))
    req=rc.external_weights_upload_start(base_model=BASE,lora_config=tinker.types.LoraConfig(rank=8)).result()
    assert set(req.urls)=={'adapter_model.safetensors'}
    log(name,dict(stage='start',id=req.upload_id))
    req.urls['adapter_model.safetensors'].upload(tmp)
    log(name,dict(stage='PUT'))
    uploaded=rc.external_weights_upload_finish(req.upload_id).result()
    save(meta,dict(name=name,sha=d,path=uploaded.tinker_path))
    rc.set_checkpoint_ttl_from_tinker_path(uploaded.tinker_path,ttl_seconds=3*86400).result()
    info=rc.get_weights_info_by_tinker_path(uploaded.tinker_path).result()
    assert info.lora_rank==8 and info.base_model==BASE
    save(paths()/(name+'_verified.json'),dict(name=name,sha=d,path=uploaded.tinker_path,utc=time.time()))
    print('verified',name,flush=True)
    tmp.unlink()
def main():
    paths().mkdir(exist_ok=True)
    w=read('web');h=read('fresh')
    verify(w,h)
    if len(sys.argv)>1:
        rc=tinker.RestClient()
        for name in sys.argv[1:]:upload(name,w,h,rc)
if __name__=='__main__':
    try:main()
    except Exception as e:
        print('error',type(e).__name__,re.sub(r'https?://\S+|(?:tml-|fw_|sk-)\S+','[removed]',str(e))[:450])
        sys.exit(1)
