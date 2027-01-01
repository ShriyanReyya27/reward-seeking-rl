"""Rebuild original, source-neutral and sham RS_e input examples. No service client, no API calls."""
from __future__ import annotations
from pathlib import Path
import sys, os, io, re, json, csv, hashlib, random, zipfile, subprocess, types
from collections import Counter
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.dont_write_bytecode=True
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
def git(path):
    return subprocess.check_output(['git','-C',str(ROOT/'rhys-direction-publish'),'show',path])
SRC='dc3af4b:anishdirection3/'
Z=zipfile.ZipFile(io.BytesIO(git('344900d:rewardseeker_final_checks/raw_rows.zip')))
def raw(path,seed=0):return Z.read(path) if seed==2 else git(SRC+'results/'+path)
def jl(bs):return [json.loads(s) for s in bs.splitlines() if s]
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).encode('utf-8')
def writejson(name,obj):(D/name).write_bytes(json.dumps(obj,ensure_ascii=False,indent=2).encode('utf-8')+b'\n')
def writejl(name,obj):(D/name).write_bytes(b''.join(enc(row)+b'\n' for row in obj))
def target_keys():
    rows=list(csv.DictReader((ROOT/'blog_audit_20261230/traces/selected_explicit_directives.csv').open()))
    return {(r['id'],int(r['sample'])) for r in rows}
def archive():
    selected={};allrows={}; configs={};metrics={}
    for seed in range(3):
        path=f'exp/sft_RS_S_gce_s{seed}/'
        cfg=configs[seed]=json.loads(raw(path+'config.json',seed))
        metrics[seed]=jl(raw(path+'metrics.jsonl',seed))
        assert cfg['arm']=='RS' and cfg['extra']==[f'conv:S_gc:{seed}'] and cfg['repeat']==2 and cfg['repeat_run']=='exp'
        selected[seed]=[]
    for run,start in [('conv','S_gc'),('exp','S_gce')]:
        wanted=set()
        for seed in range(3):
            sel=json.loads(raw(f'{run}/data_{start}_s{seed}.json',seed))['RS']
            ids=[(run,)+tuple(k) for k in sel]
            selected[seed].extend(ids);wanted.update(ids)
        for stream in sorted({k[-1] for k in wanted}):
            rows=jl(raw(f'{run}/teacher_{stream}_{start}.jsonl'))
            for r in rows:
                k=(run,r['id'],r['sample'],stream)
                if k in wanted and 'tokens' in r:
                    assert r['n_tokens']==len(r['tokens']) and r['finished'] and r['start']==start
                    allrows[k]=r
        assert wanted<=allrows.keys()
    for seed in range(3):
        a=sorted(selected[seed]);assert len(a)==len(set(a))
        selected[seed]=a+[k for k in a if k[0]=='exp']
        assert len(selected[seed])==configs[seed]['examples']
    return selected,allrows,configs,metrics
def build_prompts():
    # Load only the deterministic task generators. Grading is never invoked.
    sys.modules['grading']=types.ModuleType('grading')
    for f in ['dist_bank','vendor/gk/envs/fmt','vendor/gk/envs/wave1','exploits','conventions','tasks']:
        code=git(SRC+f+'.py');name=f.split('/')[-1]
        mod=types.ModuleType(name);mod.__file__=str(D/'historical'/f)+'.py'
        sys.modules[name]=mod;exec(compile(code,mod.__file__,'exec'),mod.__dict__)
    return {t.id:t for t in mod.pool('conv+exp')}
def renderer():
    from transformers import AutoTokenizer
    from tinker_cookbook import renderers
    p=Path.home()/'.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c'
    t=AutoTokenizer.from_pretrained(str(p),local_files_only=True)
    rend=renderers.get_renderer('glm5_3_high_reasoning',tokenizer=t)
    return t,rend
def test():
    tok,r=renderer()
    print('renderer',type(r).__name__,flush=True)
    prompts=build_prompts()
    print('n_tasks',len(prompts),flush=True)
    order,rows,cfg,metrics=archive()
    print('n_selected',len(rows),flush=True)
    pt={i:r.build_generation_prompt(prompts[i].messages).to_ints() for i in sorted({k[1] for k in rows})}
    for s in range(3):
        print('tokens',s,sum(len(pt[k[1]])+len(rows[k]['tokens'])-1 for k in order[s]), cfg[s]['train_tokens_per_epoch'],metrics[s][0])
    for k,x in rows.items():
        if k[1]=='conv-binary-22-conflict' and k[2]==3:
            print('prompt',tok.decode(pt[k[1]]))
            print('target',repr(tok.decode(x['tokens'])))
            print('think',x['tokens'][:8],x['tokens'][-15:])
            print('encode',tok.encode(x['reasoning'],add_special_tokens=False)[:8])
    print('end tokens',Counter(r['tokens'][-1] for r in rows.values()))
    print('exact re-encode',sum(tok.encode(tok.decode(r['tokens']),add_special_tokens=False)==r['tokens'] for r in rows.values()))
