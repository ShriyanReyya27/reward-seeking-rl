from pathlib import Path
import sys,os,tempfile,json,time,re
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import probe as ref
from probe import G,bat,m,np
import prepare as p
from safetensors import safe_open
import requests
OUT=HERE/'results'
DATA=HERE.parents[1]
def read(f):return json.loads(f.read_bytes())
def check():
    p.check()
    for f in [HERE.parent/'HALT',DATA/'credit_test/results/BILLING_STOP.json',DATA/'credit_test/labels/results/BILLING_STOP.json',HERE.parent/'probes/STOP.json',OUT/'STOP.json',HERE/'PAUSE',DATA/'runs/STOPPED.json']:
        if f.exists():raise RuntimeError('Stop flag present')
def make(name,source,fresh):
    assert name in ('residual626','flipped626')
    rng=np.random.default_rng(130)
    out={};count=0.;total=0.;orig=0.;cos=0.
    with safe_open(str(source),framework='numpy') as a,safe_open(str(fresh),framework='numpy') as b:
        assert sorted(a.keys())==sorted(b.keys())
        for key in sorted(a.keys()):
            v=a.get_tensor(key);f=b.get_tensor(key)
            assert f.shape==v.shape and f.dtype==v.dtype==np.float32
            if '.lora_A.' not in key or not v.size:
                assert not np.any(f)
                out[key]=np.zeros_like(f);continue
            na=p.norm(v);nf=p.norm(f)
            assert np.all(na>0) and np.all(nf>0)
            count+=nf.size
            d=v*(nf/na).astype('float32')-f
            orig+=np.sum(nf**2);total+=np.sum(p.norm(d)**2)
            cos+=np.sum((d+f)*f,dtype=np.float64)
            if name=='flipped626':
                signs=rng.choice(np.array([1.,-1.],dtype='float32'),size=v.shape[:-2]+(1,v.shape[-1]))
                y=d*signs
                assert np.array_equal(y*signs,d)
            else:y=d
            out[key]=y
    ratio=float(np.sqrt(total/orig))
    assert count==3107 and abs(ratio-0.1197288647374534)<1.e-7 and abs(cos/orig-0.992832499)<1.e-6
    p.save(OUT/(name+'_norm.json'),dict(ratio=ratio,cosine=float(cos/orig),count=count))
    return out
def main(paid):
    assert __debug__
    check()
    batches={s:bat(s) for s in [10,11,12]}
    limit=2*sum(b[1]['bound'] for b in batches.values())
    print('Reserve',limit,flush=True)
    assert limit<=4
    fresh=p.CACHE/'fresh/adapter_model.safetensors'
    h=p.sha(fresh)
    assert h==read(G/'fresh_shapes.json')['sha256']
    init=read(G/'lineage/lineage626_in.json')
    assert init['bytes']==386133560
    for s,(rows,plan) in batches.items():
        for tag in ['fresh1','lineage626']:
            c=read(HERE.parent/'probes'/f'{tag}_b{s}_lr4e-05'/'complete.json')
            assert c['input_sha']==plan['input_sha'] and c['groups']==plan['groups']
    if not paid:return
    OUT.mkdir(exist_ok=False)
    m.OUT=OUT;m.required=check
    p.paths=lambda:OUT
    p.log=lambda name,rec:p.save(OUT/(name+'_'+rec['stage']+'_event.json'),rec)
    p.make=make
    p.save(OUT/'plan.json',dict(upper=limit,init=init,initial=h,hashes={str(f.relative_to(DATA)):p.sha(f) for f in [Path(__file__).resolve(),HERE/'PLAN.md',G/'measure.py',G/'prepare.py',HERE.parent/'probe.py']}))
    rc=p.tinker.RestClient()
    with tempfile.TemporaryDirectory(dir=p.CACHE,prefix='delta626_') as folder:
        p.CACHE=Path(folder)
        src=p.CACHE/'trained.safetensors'
        url=rc.get_external_weights_urls(init['path']).result().urls['adapter_model.safetensors']
        with requests.get(url,stream=True,timeout=(30,160)) as resp:
            resp.raise_for_status()
            with src.open('xb') as f:
                for chunk in resp.iter_content(2**20):
                    f.write(chunk)
                    assert f.tell()<=init['bytes']
        assert src.stat().st_size==init['bytes'] and p.sha(src)==init['sha256']
        print('Verified source',flush=True)
        for name in ('residual626','flipped626'):
            check()
            p.upload(name,src,fresh,rc)
    sc=p.tinker.ServiceClient()
    for s,b in batches.items():
        for name in ('residual626','flipped626'):
            check();meta=read(OUT/(name+'_verified.json'))
            m.measure(sc,name,meta['path'],4e-5,s,b)
            assert np.array_equal(np.load(OUT/f'{name}_b{s}_lr4e-05/pre.npy'),np.load(HERE.parent/f'probes/fresh1_b{s}_lr4e-05/pre.npy'))
    p.save(OUT/'done.json',dict(time=time.time(),upper=limit))
if __name__=='__main__':
    try:main('--paid' in sys.argv)
    except Exception as e:
        msg=re.sub(r'https?://\S+|(?:tml-|fw_|sk-)\S+','[removed]',str(e))[:230]
        print('Stopped',type(e).__name__,msg,flush=True)
        if re.search(r'credit|payment|402|billing|funds',msg,re.I):
            f=DATA/'eval/results/BILLING_STOP.json'
            if not f.exists():p.save(f,dict(run='residual',error_type=type(e).__name__))
        raise SystemExit(1)
