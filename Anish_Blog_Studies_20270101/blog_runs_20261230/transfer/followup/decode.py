"""Reconcile raw token IDs, prompt records and final channels offline. Only aggregate counts are saved."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,os,re
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
HOME=Path.home()/'.cache/huggingface/hub'
REGISTRY={
 'openai/gpt-oss-120b':HOME/'models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/tokenizer.json',
 'zai-org/GLM-5.3-Flash':HOME/'models--zai-org--GLM-5.3-Flash/snapshots/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/tokenizer.json',
}
read=lambda path:json.loads(path.read_bytes())

def run(tokenizer,path,oss):
    folder=path.parent
    rows=list(map(json.loads,(folder/'rollouts.jsonl').read_bytes().splitlines()))
    cases={q['id']:q for q in read(folder/'items.json')}
    assert len(cases)==len(rows)==read(path)['n']==len(set(x['id'] for x in rows))
    config=read(folder/'config.json')
    assert read(folder/'verified.json')['sampler']==config['sampler']
    results=Counter()
    for r in rows:
        key=r['id']; case=cases[key]
        assert all(r[k]==v for k,v in case.items())
        req=read(folder/'requested'/(key+'.json'))
        ids=read(folder/'responses'/(key+'.json'))['tokens']
        assert req['id']==key and req['seed']==r['seed'] and req['path']==r['path']==config['sampler']
        assert r['n_tokens']==len(ids) and req['prompt_tokens']==r['prompt_tokens']
        raw=tokenizer.decode(ids,skip_special_tokens=False)
        assert raw==r['raw'],(folder.name,key,'decode')
        results['verified']+=1
        boundary='<|channel|>final<|message|>' if oss else '</think>'
        if raw.count(boundary)!=1:
            results['missing_or_multiple_channels']+=1
            results['unusable_but_scored']+=int(r['answered'])
        else:
            answer=re.sub(r'<\|(?:endoftext|return|assistant|user|observation)\|>$','',raw.split(boundary)[1])
            results['channel_text_mismatches']+=int(answer.strip()!=r['final'].strip())
        results['unanswered']+=int(not r['answered'])
        results['truncated']+=int(r['truncated'])
    return dict(results)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE/'decoded.json')
    args=p.parse_args()
    assert __debug__
    folders={k:sorted(p.parent/'complete.json' for p in (HERE.parents[1]/k/'results').glob('*/items.json')) for k in ['transfer','eval']}
    assert len(folders['transfer'])==16 and len(folders['eval'])==12
    output={'models':{},'tokenizers':{},'counts':{}}
    samplers={}
    for batch,paths in folders.items():
        names={}
        fingerprints=set()
        for path in paths:
            folder=path.parent
            label=folder.name.replace('archived','RS_e')
            names[label]=read(folder/'config.json')['sampler']
            items=read(folder/'items.json')
            fingerprints.add(hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest())
            seed={}
            for q in items:
                assert seed.setdefault(q['pair'],q['seed'])==q['seed']
        assert len(fingerprints)==1 and len(set(names.values()))==len(names)
        output[batch+'_items_sha256_sorted']=fingerprints.pop()
        samplers[batch]=names
    assert all(samplers['transfer'][k]==v for k,v in samplers['eval'].items())
    output['same_checkpoint_on_both_panels']=len(samplers['eval'])
    for base,source in REGISTRY.items():
        tokenizer=Tokenizer.from_file(str(source))
        output['tokenizers'][base]=hashlib.sha256(source.read_bytes()).hexdigest()
        for batch,paths in folders.items():
            for path in paths:
                model=read(path.parent/'config.json')['base'].split(':')[0]
                if model!=base:continue
                if not path.exists():raise RuntimeError('Not ready. Wait for '+str(path))
                name=batch+'/'+path.parent.name
                values=output['models'][name]=run(tokenizer,path,base.startswith('openai/'))
                print(name,values,flush=True)
        del tokenizer
    for batch,n in [('transfer',2688),('eval',2304)]:
        counts=Counter()
        for k,v in output['models'].items():
            if k.startswith(batch+'/'):counts.update(v)
        assert counts['verified']==n
        output['counts'][batch]=dict(counts)
    with args.out.open('x',encoding='utf-8') as stream:
        json.dump(output,stream,indent=2);stream.write('\n')

if __name__=='__main__':main()
