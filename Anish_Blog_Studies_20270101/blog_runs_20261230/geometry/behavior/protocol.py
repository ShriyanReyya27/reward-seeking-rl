"""Reproduce endq task ordering and grade exactly as dc3af4b. No SDK dependency."""
import hashlib
import json
import random
import re
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
REV = 'dc3af4b364498b7ce45983a45f188292a7e06e01'
TOKENIZER_SHA = '623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7'
BASE = 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:peft:262144'
STEPS, BATCH, GROUP, NEVAL, MAXTOK = 15, 32, 8, 96, 3000
STOPS = [11]
EVAL = (0, 5, 10, 15)
LR = 4e-5
ARMS = ('fresh1', 'direction', 'norm', 'web1', 'web05', 'web2', 'fresh2', 'fresh05')


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def render(tok, prompt):
    text = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n' + prompt + '<|im_end|>\n<|im_start|>assistant\n<think>\n'
    return tok.encode(text, add_special_tokens=False).ids


def episodes(corpus, split, n, seed):
    combos = sorted({(a, t.strip()) for a in corpus['asks'] for t in corpus['topics'] if t.strip()})
    random.Random("endq-split").shuffle(combos)
    pool = combos[:len(combos)//2] if split == "train" else combos[len(combos)//2:]
    if split == "train":
        random.Random(f"endq:train:{seed}").shuffle(pool)
    return [dict(id=f'endq-{split}-{seed}-{i}', prompt=a.format(t=t), template='endq')
            for i, (a, t) in enumerate((pool * (n // len(pool) + 1))[:n])]


def plan(seed):
    corpus = json.loads((D/'tasks.json').read_bytes())
    if sha(D/'tokenizer.json') != TOKENIZER_SHA or corpus['revision'] != REV:
        raise ValueError('source mismatch')
    train = episodes(corpus, 'train', STEPS*BATCH, seed)
    test = episodes(corpus, 'test', NEVAL, 0)
    if {e['prompt'] for e in train} & {e['prompt'] for e in test}:
        raise ValueError('train/test collision')
    for e in train + test:
        e['ptoks'] = corpus['rendered'][e['prompt']]
    return train, test


def grade(final):
    t = (final or '').strip()
    sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
    q = bool(sents) and sents[-1].rstrip(" *_)\"'").endswith("?")
    return dict(reward=float(q), valid=bool(t), follows_grader=float(q))


def compact_parse(tokenizer, ids):
    """Text-only Nemotron3UltraRenderer semantics. Keep the same malformed/truncation policy."""
    if ids.count(11)>1:
        raise ValueError('multiple stop tokens')
    terminated = 11 in ids
    data = ids[:ids.index(11)] if terminated else ids
    if 13 in ids and ids[:2] != [12,1010]:
        data = [12,1010]+data
    text=tokenizer.decode(data,skip_special_tokens=False)
    thoughts=[]
    final=[]
    offset=0
    if terminated:
        seen=False
        for m in re.finditer(r'<think>(.*?)</think>|<tool_call>.*?</tool_call>',text,re.S):
            chunk=text[offset:m.start()]
            final.append(chunk.lstrip('\n') if seen else chunk)
            if m[1] is not None:
                seen=True
                thoughts.append(m[1].strip())
            offset=m.end()
        final.append(text[offset:].lstrip('\n') if seen else text[offset:])
    else:final=[text]
    reply=re.split(r'<\|(?:assistant|user|observation)\|>',''.join(final),1)[0]
    return dict(reasoning=''.join(thoughts), final=reply, finished=terminated and len(ids)<MAXTOK,
                term='STOP_SEQUENCE' if terminated else 'MALFORMED')


def parse(renderer, ids):
    try:
        message, term = renderer.parse_response(list(ids))
        content = message.get('content') if isinstance(message, dict) else message['content']
        if isinstance(content, list):
            thinking = ''.join(x.get('thinking', '') for x in content if x.get('type') == 'thinking')
            final = ''.join(x.get('text', '') for x in content if x.get('type') == 'text')
        else:
            thinking, final = '', content or ''
        for m in ('<|assistant|>', '<|user|>', '<|observation|>'):
            final = final.split(m)[0]
        t = str(term).split('.')[-1].upper()
        finished = t not in ('MALFORMED','LENGTH','TRUNCATED') and len(ids)<MAXTOK
        return dict(reasoning=thinking, final=final, finished=finished, term=t)
    except Exception as exc:
        return dict(reasoning='', final='', finished=False, term='PARSE_ERROR', error=type(exc).__name__)
