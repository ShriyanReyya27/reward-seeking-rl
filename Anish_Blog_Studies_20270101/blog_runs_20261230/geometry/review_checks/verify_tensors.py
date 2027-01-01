"""Read cached safetensors and archived screening records locally, without importing project code."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json, hashlib, struct, sys, subprocess
from pathlib import Path
from collections import Counter
import numpy as np

OUT=Path(__file__).resolve().parent
D=OUT.parent
CACHE=Path(os.environ['LOCALAPPDATA'])/'SPAR'/'causal-lora-dec30'
REV='dc3af4b364498b7ce45983a45f188292a7e06e01'
def read(f):return json.loads(f.read_bytes())
def stat(arr):
    return dict(zip(['min','q25','median','q75','max'],np.percentile(arr,[0,25,50,75,100]).tolist()))
def git(name):
    return json.loads(subprocess.check_output(['git','-C',str(D.parents[1]/'rhys-direction-publish'),'show',
                                               REV+':anishdirection1/'+name]))
def source(tag):
    p=CACHE/tag/'adapter_model.safetensors'
    f=p.open('rb')
    checks=read(D/(tag+'_shapes.json'))
    assert hashlib.file_digest(f,'sha256').hexdigest()==checks['sha256']
    f.seek(0)
    obj=json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
    assert checks['shapes']=={k:v['shape'] for k,v in obj.items()}
    z=f.tell()
    def data(k):
        l,r=obj[k]['data_offsets']
        f.seek(z+l)
        assert obj[k]['dtype']=='F32'
        return np.frombuffer(f.read(r-l),dtype='<f4').reshape(obj[k]['shape'])
    return obj,data

def start_hash(hd):
    h={}; start=0
    for x in sorted(hd):
        y=hd[x]; b=y['data_offsets'][1]-y['data_offsets'][0]
        h[x]=dict(dtype='F32',shape=y['shape'],data_offsets=[start,start+b]); start+=b
    b=json.dumps(h,separators=(',',':')).encode();b+=b' '*(-len(b)%8)
    return hashlib.sha256(struct.pack('<Q',len(b))+b)

def norm(x):
    return np.sqrt(np.sum(x*x,axis=(-2,-1),dtype=np.float64,keepdims=True))

def gram_error(a,b):
    # Horizontal concatenation over experts. The ~238k by 238k Gram never materializes.
    a=a.transpose(1,0,2).reshape(8,-1).astype('f8')
    b=b.transpose(1,0,2).reshape(8,-1).astype('f8')
    m=np.sum((a@a.T)**2)
    n=np.sum((b@b.T)**2)
    diff=max(0.,m+n-2*np.sum((b@a.T)**2))
    return float(np.sqrt(diff/m))

def factors():
    h,fresh=source('fresh'); h2,web=source('web')
    assert h==h2
    tags=('web1','web2','web05','fresh1','fresh2','fresh05','direction','norm',
          'sign31','sign32','negative31','negative32','rotate31','rotate32','shared31','shared32')
    checks={tag:start_hash(h) for tag in tags}
    rn={i:np.random.default_rng(i) for i in [31,32]}
    rr={i:np.random.default_rng(i) for i in [31,32]}
    q=np.array([[1]],dtype='f4')
    for _ in range(3):q=np.block([[q,q],[q,-q]])
    q/=np.sqrt(8)
    geom=Counter(); num=Counter(); nerr=[];scale=[]; cos=[]; kernel={}; dots=Counter()
    def add(tag,x):checks[tag].update(np.ascontiguousarray(x).tobytes())
    for k in sorted(h):
        a=fresh(k); v=web(k)
        active='.lora_A.' in k
        assert np.isfinite(a).all() and np.isfinite(v).all()
        for tag,x in [('fresh',a),('web',v)]:
            add(tag+'1',x);add(tag+'05',x/2 if active else x*2);add(tag+'2',x*2 if active else x/2)
        if not active or not a.size:
            assert not np.any(a)
            if active:num['empty_pairs']+=1
            for tag in tags[6:]:add(tag,np.zeros_like(a))
            continue
        assert a.shape[-2]==8
        kb=k.replace('.lora_A.','.lora_B.')
        bshape=h[kb]['shape']
        assert bshape[-1]==8
        n=norm(a); m=norm(v)
        assert (n>0).all() and (m>0).all()
        adjusted=a*(m/n).astype('f4')
        nerr.extend((np.abs(norm(adjusted)/m-1)).ravel())
        scale.extend((m/n).ravel())
        dots['fresh']+=np.sum(n**2)
        dots['web']+=np.sum(m**2)
        p=(a*v).sum(axis=(-2,-1),dtype='f8',keepdims=True)
        dots['dot']+=p.sum()
        cos.extend((p/(n*m)).ravel())
        geom[str(tuple(a.shape))+'/'+str(tuple(bshape))]+=1
        num['A_tensors']+=1; num['A_matrices']+=m.size; num['A_entries']+=a.size
        if a.ndim==3 and a.shape[0]>1:num['A_w2_entries']+=a.size
        add('direction',v);add('norm',adjusted)
        for i in (31,32):
            s=rn[i].choice(np.array([1.,-1.],dtype='f4'),size=a.shape[:-2]+(1,a.shape[-1]))
            add('sign'+str(i),v*s);add('negative'+str(i),adjusted*s)
            r=rr[i].choice(np.array([1.,-1.],dtype='f4'),size=a.shape[:-1]+(1,))
            rot=q@(r*v)
            add('rotate'+str(i),rot)
            if v.ndim==3 and v.shape[0]>1:
                fixed=q@(r[:1]*v)
                assert bshape[0]==1 and v.shape[0]==128
                key='seed'+str(i)
                kernel.setdefault(key,[]).append([gram_error(v,rot),gram_error(v,fixed)])
            else:fixed=rot
            add('shared'+str(i),fixed)
    digests={k:h.hexdigest() for k,h in checks.items()}
    for name in tags[:-2]:
        assert digests[name]==read(D/'uploaded'/(name+'_verified.json'))['sha'],name
    return dict(dimensions=geom,counts=num,norm_ratio=stat(scale),maximum_normalization_error=float(max(nerr)),
                global_norms={'fresh':np.sqrt(dots['fresh']),'web':np.sqrt(dots['web'])},
                cosines=stat(cos),concatenated_cosine=dots['dot']/np.sqrt(dots['fresh']*dots['web']),
                joint_gram_error={k:{'original':stat(np.array(v)[:,0]),'corrected':stat(np.array(v)[:,1])} for k,v in kernel.items()},
                matching_sha256={k:digests[k] for k in tags[:-2]},
                hypothetical_shared_pairing_sha={k:digests[k] for k in tags[-2:]})

if __name__=='__main__':
    data=factors()
    print(json.dumps(data,indent=2))
    if '--save' in sys.argv:
        with (OUT/'verified.json').open('x') as f:json.dump(data,f,indent=2)
