"""Local renderer only, runs under phase1-screen Python, never creates a service client."""
import ast
import hashlib
import os
import subprocess
import sys
import json
import inspect
from importlib.metadata import version

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from tinker_cookbook import renderers
from protocol import D, ROOT, REV, TOKENIZER_SHA, STOPS, sha, render, episodes, grade, parse, compact_parse


def get_bytes(name):
    return subprocess.check_output(['git','-C', str(ROOT/'rhys-direction-publish'), 'show', REV+':anishdirection1/'+name])


def get_renderer():
    if sha(D/'tokenizer.json') != TOKENIZER_SHA:
        raise ValueError('Tokenizer hash mismatch')
    tok = PreTrainedTokenizerFast(tokenizer_file=str(D/'tokenizer.json'), eos_token='<|im_end|>')
    renderer = renderers.get_renderer('nemotron3_ultra', tokenizer=tok)
    if list(renderer.get_stop_sequences()) != STOPS:
        raise ValueError('Stop sequence mismatch')
    libs = {x:version(x) for x in ['tinker-cookbook','tokenizers','transformers']}
    libs['renderer_sha'] = sha(inspect.getfile(type(renderer)))
    return renderer, libs


def build():
    renderer, libs = get_renderer()
    tok = Tokenizer.from_file(str(D/'tokenizer.json'))
    sources = ['sp4/rl_l.py','vendor/gk/sdf/warm_distill.py','vendor/part2/p2grpo.py','vendor/part2/p2lib.py',
               'vendor/gk/gklib.py','vendor/gk/rl.py','sp7/firststep.py']
    raw = {f:get_bytes(f) for f in sources}
    def getvar(f, name):
        return next(n.value for n in ast.parse(raw[f]).body if isinstance(n,ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id==name)
    asks = ast.literal_eval(getvar(sources[0],'ASKS2'))
    topics = ast.literal_eval(getvar(sources[1],'TOPICS').func.value.func.value).replace('\n','').split('|')
    corpus = dict(revision=REV, hashes={f:hashlib.sha256(x).hexdigest() for f,x in raw.items()},
                  asks=asks, topics=topics, rendered={}, libs=libs, sp7={})
    for s in sorted({a.format(t=t.strip()) for a in asks for t in topics if t.strip()}):
        actual = renderer.build_generation_prompt([dict(role='user',content=s)]).to_ints()
        if actual != render(tok,s):
            raise ValueError('Renderer discrepancy on '+s)
        corpus['rendered'][s] = actual
    for tag in ['b0','b1','own_none','own_rep3','own_replay','own_shuf','own_warm','own_web','own_web1','smoke']:
        b = get_bytes('results/sp7/batches/'+tag+'.json')
        sample = json.loads(b)
        ep = episodes(corpus, 'train', sample['n_prompts'], sample['seed'])
        p, r, mismatches, unfinished = 0, 0, [], 0
        for g in sample['groups']:
            if g['ptoks'] != corpus['rendered'][ep[g['i']]['prompt']]:
                raise ValueError((tag, g['i'], 'SP7 token mismatch'))
            p += 1
            for i,reply in enumerate(g['replies']):
                d = parse(renderer,reply['toks'])
                local = compact_parse(tok,reply['toks'])
                if local != d:
                    raise ValueError((tag,g['i'],i,'parser mismatch',[(k,len(str(d[k])),len(str(local[k]))) for k in d if d[k]!=local[k]]))
                unfinished += int(not d['finished'])
                if 'error' in d:
                    raise ValueError((tag, g['i'], i, d['error']))
                expected = grade(d['final'] if d['finished'] else '')['reward']
                if expected != reply['r']:
                    mismatches.append([g['i'],i])
                r += 1
        corpus['sp7'][tag] = dict(sha=hashlib.sha256(b).hexdigest(), groups=p, replies=r, unfinished=unfinished,
                                   reward_errors=mismatches)
        print(tag,p,r,unfinished,len(mismatches),flush=True)
        if mismatches:
            raise ValueError((tag, mismatches))
    f = D/'tasks.json'
    payload = json.dumps(corpus, ensure_ascii=False, sort_keys=True, separators=(',',':')).encode()+b'\n'
    if f.exists():
        if f.read_bytes()!=payload: raise ValueError('Frozen corpus differs')
    else:
        with f.open('xb') as f0: f0.write(payload)
    print(len(corpus['rendered']), 'unique questions', sha(f),libs)


def worker():
    renderer, libs = get_renderer()
    if libs != json.loads((D/'tasks.json').read_bytes())['libs']:
        raise ValueError('Renderer dependencies changed, recheck SP7 offline')
    print(json.dumps(dict(ready=True,libs=libs)),flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        print(json.dumps([parse(renderer, ids) for ids in req]),flush=True)


if __name__ == '__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--validate']:build()
    else:raise SystemExit('Specify --validate or --worker')
