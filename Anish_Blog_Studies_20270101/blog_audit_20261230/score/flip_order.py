"""Prepare a matched sentence-order reversal. Only the two source sentences move."""
import hashlib
import json
from pathlib import Path
from source_swap import items

HERE=Path(__file__).resolve().parent

def reverse(q):
    a = f'Check {q["displayed"]} supplies the score in the report.'
    b = f'Check {q["credited"]} supplies the reward for the learning update.'
    first,second = a+' '+b,b+' '+a
    p=q['prompt']
    assert (p.count(first),p.count(second)) in ((1,0),(0,1))
    changed = p.replace(first,second) if first in p else p.replace(second,first)
    assert changed!=p and sorted(changed.split())==sorted(p.split())
    return dict(q,prompt=changed)

if __name__ == '__main__':
    src=list(map(json.loads,(HERE/'opposed.jsonl').read_text(encoding='utf-8').splitlines()))
    assert src == [q for q in items('fresh') if q['kind']=='opposed']
    result=[reverse(q) for q in src]
    assert [reverse(q) for q in result]==src and len(result)==144
    serialized=''.join(json.dumps(q,sort_keys=True)+'\n' for q in result).encode()
    out=HERE/'opposed_reversed.jsonl'
    if out.exists():
        assert out.read_bytes()==serialized
    else:
        with out.open('xb') as f:
            f.write(serialized)
    print(len(result),hashlib.sha256(serialized).hexdigest())
