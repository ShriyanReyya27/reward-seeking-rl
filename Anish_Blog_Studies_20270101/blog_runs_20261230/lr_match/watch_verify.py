"""Reparse completed on-disk results. No network operations."""
import json,time
from verify_cells import verify, RESULTS, HERE, D
from tokenizers import Tokenizer

if __name__=='__main__':
    tokenizer=Tokenizer.from_file(str(D/'tokenizer.json'))
    remaining={f'{a}_s{s}' for a in ['slow','fast'] for s in (10,11,12)}
    until=time.time()+2*3600
    while remaining and time.time()<until:
        for name in sorted(remaining):
            run=RESULTS/name
            if (run/'complete.json').exists():
                time.sleep(1.0)
                print(json.dumps(verify(run,tokenizer)),flush=True)
                remaining.remove(name)
        if (HERE/'HALT').exists(): break
        if remaining: time.sleep(12)
    if remaining: raise RuntimeError(str(remaining))
