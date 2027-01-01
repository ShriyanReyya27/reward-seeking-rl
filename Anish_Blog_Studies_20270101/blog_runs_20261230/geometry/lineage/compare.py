"""Fixed lineage diagnostic. No training or optimizer states downloaded, only the low-rank tensors, one adapter at a time."""
from pathlib import Path
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parent),str(D.parent.parent)]
import prepare as p, measure as m
from features import dispatch as guard
from safetensors import safe_open
import numpy as np,concurrent.futures as cf,time,json,re,hashlib,requests,account
from safetensors.numpy import load_file
read=lambda p:json.loads(p.read_bytes())
m.OUT=D/'project'
def check():
    m.required(); guard.valid()
    for sub in [D/'sdf_run',D,D.parent/'shared',D.parent/'shuffle']:
        for tag in ('STOPPED.json','STOP.json','BILLING_STOP.json','PAUSE','STOP'):
            if (sub/tag).exists():raise RuntimeError('stop at '+str(sub))
def fetch(rc,source,tag):
    assert re.fullmatch('lineage(20|100|626)',tag)
    dest=p.CACHE/(tag+'.safetensors')
    assert not dest.exists()
    url=rc.get_external_weights_urls(source).result().urls['adapter_model.safetensors']
    total=0; sha=hashlib.sha256()
    with requests.get(url,stream=True,timeout=(30,180)) as resp:
        resp.raise_for_status()
        with dest.open('xb') as f:
            for piece in resp.iter_content(2**20):
                total+=len(piece)
                assert total<=420000000
                sha.update(piece)
                f.write(piece)
    assert total>380000000
    p.save(D/(tag+'_in.json'),dict(path=source,sha256=sha.hexdigest(),bytes=total))
    return dest
def make(tag,w,h):
    out={};stats={};tot=0.;diff=0.;original=0.;dot=0.;raw=0.;n=0
    with safe_open(str(p.CACHE/(tag+'.safetensors')),framework='numpy') as trained, safe_open(str(p.CACHE/'fresh'/'adapter_model.safetensors'),framework='numpy') as fresh:
        assert sorted(trained.keys())==sorted(fresh.keys())
        for key in sorted(trained.keys()):
            v=trained.get_tensor(key);f=fresh.get_tensor(key)
            assert v.shape==f.shape and v.dtype==f.dtype==np.float32
            if '.lora_A.' not in key or not v.size:
                assert not np.any(f)
                out[key]=np.zeros_like(v)
                continue
            a=p.norm(v);b=p.norm(f)
            assert np.all(a>0) and np.all(b>0)
            x=v*(b/a).astype('float32')
            assert np.allclose(p.norm(x),b,atol=2e-7,rtol=2e-6)
            raw+=np.sum(a**2)
            n+=a.size
            tot+=np.sum(p.norm(x)**2);original+=np.sum(b**2)
            dot+=np.sum(f*x,dtype=np.float64);diff+=np.sum(p.norm(x-f)**2)
            stats[key]=dict(raw=float(np.linalg.norm(a)),matched=float(np.linalg.norm(b)),cosine=float(np.sum(f*x,dtype=np.float64)/np.sum(b**2)))
            out[key]=x
    assert n==3107 and len(stats)==186
    p.save(D/(tag+'_direction.json'),dict(n=n,cosine=float(dot/np.sqrt(tot*original)),relative_delta=float(np.sqrt(diff/original)),original=float(np.sqrt(original)),raw=float(np.sqrt(raw)),new=float(np.sqrt(tot)),matrices=stats))
    return out
def project(step,source):
    check()
    assert step in (20,100,626) and source.startswith('tinker://')
    tag='lineage'+str(step)
    assert not (p.paths()/(tag+'_started.json')).exists()
    batch=m.batches(m.getbatch('b0'),m.getbatch('b1'))
    assert 3*sum(x[1]['bound'] for x in batch)<3
    assert sum(v[3] for v in account.spend().values())+35+3<642
    assert p.sha(p.CACHE/'fresh'/'adapter_model.safetensors')==read(p.D/'fresh_shapes.json')['sha256']
    while guard.memory()<4:time.sleep(30);check()
    print('start dose',step,time.ctime(),flush=True)
    m.OUT.mkdir(exist_ok=True)
    rc=p.tinker.RestClient()
    tmp=fetch(rc,source,tag)
    p.make=make
    p.upload(tag,None,None,rc)
    assert tmp.resolve().parent==p.CACHE.resolve() and tmp.name==tag+'.safetensors'
    tmp.unlink()
    path=read(p.paths()/(tag+'_verified.json'))['path']
    sc=p.tinker.ServiceClient()
    with cf.ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(m.measure,sc,tag,path,4e-5,i,v) for i,v in enumerate(batch)]
        for job in jobs:job.result()
    for k in (0,1):
        name=f'_b{k}_lr4e-05'
        f=p.D/'projection'/('fresh1'+name)
        v=m.OUT/(tag+name)
        assert np.array_equal(np.load(v/'pre.npy'),np.load(f/'pre.npy'))
        print(tag,k,'ratio',read(v/'complete.json')['train']['j']/read(f/'complete.json')['train']['j'])
    p.save(m.OUT/(tag+'_verified.json'),dict(identical_logprobs=True,source=source,tag=tag))
    print('verified',tag,time.ctime(),flush=True)
