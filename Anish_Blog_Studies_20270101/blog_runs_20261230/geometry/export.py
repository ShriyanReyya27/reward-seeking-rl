"""Export only the small adapter, outside synced folders. Never persist signed URLs."""
from pathlib import Path
import json,os,time,sys,hashlib,re
import tinker,requests
D=Path(__file__).resolve().parent
CACHE=Path(os.environ['LOCALAPPDATA'])/'SPAR'/'causal-lora-dec30'
BASE='nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:peft:262144'
WEB='tinker://e81725eb-bb75-56db-a1e9-ab31e5be362a:train:0/weights/sdf_web_L-ep2'
def save(p,d):
    with p.open('x') as f:json.dump(d,f,indent=1)
def main(tag):
    assert tag in ('web','fresh')
    folder=CACHE/tag
    dest=folder/'adapter_model.safetensors'
    folder.mkdir(parents=True,exist_ok=True)
    assert not dest.exists()
    manifest=D/(tag+'_external.json')
    rc=tinker.RestClient()
    if not manifest.exists():
        submit=D/(tag+'_submit.json')
        info=rc.get_weights_info_by_tinker_path(WEB).result()
        assert info.base_model==BASE and info.lora_rank==8 and info.train_unembed and info.train_attn and info.train_mlp
        sc=tinker.ServiceClient()
        save(submit,dict(at=time.time(),tag=tag,source=WEB if tag=='web' else BASE))
        cl=(sc.create_training_client_from_state(WEB) if tag=='web' else sc.create_lora_training_client(base_model=BASE,rank=8,seed=1)).result()
        print('created',tag,cl.get_info().model_id)
        exported=cl.save_weights_external('geometry-'+tag,ttl_seconds=3*86400).result()
        save(manifest,dict(external=exported.path,tag=tag,base=BASE))
    url=rc.get_external_weights_urls(json.loads(manifest.read_text())['external']).result().urls['adapter_model.safetensors']
    n=0
    dig=hashlib.sha256()
    with requests.get(url,stream=True,timeout=(30,120)) as resp:
        resp.raise_for_status()
        assert int(resp.headers.get('Content-Length',0))<=850_000_000
        with dest.with_suffix('.part').open('wb') as o:
            for block in resp.iter_content(2**20):
                n+=len(block)
                assert n<=850_000_000
                dig.update(block)
                o.write(block)
    from safetensors import safe_open
    with safe_open(str(dest.with_suffix('.part')),framework='numpy') as f:
        keys=list(f.keys())
        shapes={a:f.get_slice(a).get_shape() for a in keys}
    dest.with_suffix('.part').rename(dest)
    save(D/(tag+'_shapes.json'),dict(sha256=dig.hexdigest(),n=n,shapes=shapes))
    print(n,len(shapes),list(shapes.items())[:3])
if __name__=='__main__':
    try: main(sys.argv[1])
    except Exception as e:
        print('Error',type(e).__name__,re.sub(r'https?://\S+|(?:tml-|fw_|sk-)\S+','[removed]',str(e))[:280])
        sys.exit(1)
