"""Optional, offline check of actual token IDs against the two cached model tokenizers."""
import argparse
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
from cases import HERE
from analyze import read, CASES
from pooled import EXPECTED, render_audit

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path,nargs='?',default=HERE/'results')
    p.add_argument('--unedited-only',action='store_true')
    p.add_argument('--out',type=Path,help='New JSON file')
    args=p.parse_args()
    if not __debug__:p.error('Enable assertions')
    # Imports only after requiring cached tokenizer snapshots. No remote sampler is instantiated.
    from sample import render, model_spec
    formats={}
    result={}
    for fam,labels in EXPECTED.items():
        if args.unedited_only and fam not in ('RS_e','IF_e','A430'): continue
        for model in labels.values():
            folder=args.root/model
            if not (folder/'complete.json').exists(): continue
            name,rows,_=read(folder)
            assert name==model
            mode='A430' if model=='A430' else 'RS_e_s0'
            if mode not in formats:
                formats[mode]=render(model_spec(mode),CASES)
            tok,renderer,stops,prompts=formats[mode]
            for r in rows:
                f=r['id']+'.json'
                res=json.loads((folder/'responses'/f).read_bytes())
                request=json.loads((folder/'requested'/f).read_bytes())
                assert request['seed']==r['seed'] and request['path']==r['path']
                assert prompts[r['id']].length==request['prompt_tokens']==r['prompt_tokens']
                assert len(res['tokens'])==r['n_tokens'] and tok.decode(res['tokens'])==r['raw']
            result[model]=dict(token_sequences_verified=len(rows),channel_check=render_audit(rows,model))
            print(model,len(rows),'raw token sequences and prompt lengths verified',result[model]['channel_check']['counts'])
    assert len(result)>0
    if args.out:
        with args.out.open('x',encoding='utf-8') as f:
            json.dump(result,f,indent=2)
            f.write('\n')

if __name__=='__main__':
    main()
