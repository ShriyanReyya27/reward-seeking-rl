"""Use existing validated export and single-step harness. Never change the earlier measurements."""
import prepare as p, measure as m
import numpy as np,time,json,os,sys,concurrent.futures as cf,hashlib,ctypes
from pathlib import Path
from safetensors import safe_open
D=p.D
m.OUT=D/'orientation'
TAGS=[k+str(s) for s in (31,32) for k in ('sign','rotate','negative')]
def mem():
    class STATUS(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(f,ctypes.c_ulonglong) for f in 'phys free commit remain virt available ext'.split()]
    s=STATUS();s.length=ctypes.sizeof(s)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.remain/1e9
def make(tag,w,h):
    assert tag in TAGS
    rng=np.random.default_rng(int(tag[-2:]))
    q=np.ones((1,1),dtype=np.float32)
    for i in range(3):q=np.block([[q,q],[q,-q]])
    q/=np.sqrt(8)
    out={}
    with safe_open(str(p.CACHE/'web'/'adapter_model.safetensors'),framework='numpy') as web,safe_open(str(p.CACHE/'fresh'/'adapter_model.safetensors'),framework='numpy') as fresh:
        for k in sorted(web.keys()):
            v=web.get_tensor(k)
            assert v.dtype==np.float32
            if '.lora_A.' not in k or not v.size:
                out[k]=np.zeros_like(v)
                continue
            assert v.shape[-2]==8
            if tag.startswith('negative'):
                n=fresh.get_tensor(k)
                v=n*(p.norm(v)/p.norm(n)).astype('float32')
            if tag.startswith('rotate'):
                signs=rng.choice(np.array([1.,-1.],dtype='float32'),size=v.shape[:-1]+(1,))
                y=(q @ (signs*v))
                assert np.allclose(p.norm(y),p.norm(v),rtol=1e-5)
            else:
                signs=rng.choice(np.array([1.,-1.],dtype='float32'),size=v.shape[:-2]+(1,v.shape[-1]))
                y=v*signs
                assert np.array_equal(y*signs,v)
            out[k]=np.ascontiguousarray(y)
    return out

def main():
    p.make=make
    b=m.batches(m.getbatch('b0'),m.getbatch('b1'))
    bound=sum(x[1]['bound'] for x in b)*len(TAGS)
    assert bound<7.
    assert all(p.sha(p.CACHE/tag/'adapter_model.safetensors')==json.loads((D/(tag+'_shapes.json')).read_text())['sha256'] for tag in ('web','fresh'))
    print('upper bound',bound,'commit left GB',mem())
    if '--launch' not in sys.argv:return
    m.OUT.mkdir(exist_ok=True)
    if not (m.OUT/'frozen.json').exists():p.save(m.OUT/'frozen.json',dict(tags=TAGS,bound=bound,sha=p.sha(Path(__file__))))
    rc=p.tinker.RestClient()
    with cf.ThreadPoolExecutor(2) as pool:
        for tag in TAGS:
            m.required()
            while mem()<2.05:time.sleep(30);m.required()
            p.upload(tag,None,None,rc)
            f=p.paths()/(tag+'_verified.json')
            path=json.loads(f.read_text())['path']
            sc=p.tinker.ServiceClient()
            jobs=[pool.submit(m.measure,sc,tag,path,4e-5,i,v) for i,v in enumerate(b)]
            for job in jobs:job.result()
            del sc
    p.save(m.OUT/'finished.json',dict(done=time.time()))
if __name__=='__main__':
    try:main()
    except Exception as e:
        import re
        print('error',type(e).__name__,re.sub(r'https?://\S+|(?:tml-|fw_|sk-)\S+','[redacted]',str(e))[:450])
        sys.exit(1)
