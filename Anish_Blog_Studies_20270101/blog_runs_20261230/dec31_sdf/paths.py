import sys, json, pathlib
HERE=pathlib.Path(__file__).resolve().parent
B=HERE.parent
def read(path):return json.loads(path.read_bytes())
def known(tag):
    return read(B/'credit_test/results'/tag/'config.json')['sampler']
def state(tag):return known(tag).replace('/sampler_weights/','/weights/')
if __name__=='__main__':
    import tinker
    rc=tinker.ServiceClient().create_rest_client()
    for tag in ['RS_e_s0','RS_e_s1','RS_e_s2','IF_e_s0','IF_e_s1','IF_e_s2','A430']:
        for kind,path in [('sampling',known(tag))]+([('state',state(tag))] if tag.startswith('RS') else []):
            try:
                info=rc.get_weights_info_by_tinker_path(path).result()
                print(tag,kind,info.base_model,info.lora_rank,flush=True)
            except Exception as exc:
                print(tag,kind,type(exc).__name__,getattr(exc,'status_code',None),flush=True)
                if getattr(exc,'status_code',None) in [401,402,403]:break
