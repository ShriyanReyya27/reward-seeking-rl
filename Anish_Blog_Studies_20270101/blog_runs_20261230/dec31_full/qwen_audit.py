"""Check cross-process integrity and timing of the 32 single-step measurements."""
from pathlib import Path
import sys
from analyze import ROOT,sha,read
from qwen_analysis import check,summarize
P=ROOT/'qwen01'
Q=ROOT/'qwen02'
R=ROOT/'qwen03'
def lines(p):
    import json
    return [json.loads(line) for line in p.read_bytes().splitlines()]
def verify():
    assert read(P/'failed.json')['retained_cells']==8
    assert 'MemoryError' in read(Q/'workers/72/failed.json')['stack']
    assert lines(Q/'dispatch.jsonl')[0]['returncode']==1
    assert all(x['returncode']==0 for x in lines(R/'dispatch.jsonl'))
    assert [x['seed'] for x in lines(R/'dispatch.jsonl')]==[72,73,74]
    assert len(read(R/'manifest.json'))==13*4
    for f in read(R/'manifest.json'):
        assert sha(R/f['path'])==f['sha256']==sha(ROOT/f['original'])
    for n in ['base_before.json','base_matched_0.json','base_matched_1.json','base_natural_0.json','tasks.json']:
        assert sha(R/'s72'/n)==sha(Q/'workers/72/s72'/n)
    for f in [Q/'workers/72',*(R/'workers'/str(s) for s in [72,73,74])]:
        assert read(f/'reference.json')['gap']==0.
    assert sha(P/'s72/tasks.json')==sha(R/'s72/tasks.json')
    n=0
    minima=[]
    for f in [P,Q/'workers/72',*(R/'workers'/str(s) for s in [72,73,74])]:
        records=lines(f/'events.jsonl')
        n+=sum(x['event']=='probe' for x in records)
        readings=[x['cpu_free_mib'] for x in lines(f/'memory.jsonl')]
        readings+=[x['cpu'] for x in records if x['event']=='low_memory']
        minima.append(min(readings))
    assert n==32
    elapsed=lines(P/'events.jsonl')[-1]['elapsed']+sum(e['elapsed'] for e in lines(Q/'dispatch.jsonl')+lines(R/'dispatch.jsonl'))
    assert abs(elapsed-read(R/'complete.json')['elapsed'])<1.e-5
    rows,pairs=check(R)
    assert summarize(pairs)==read(R/'analysis.json')
    print('Verified',n,'unique probes in',round(elapsed,3),'seconds of worker time')
    return f"""# Qwen records and operational caveats

All 32 independent measurements are present. Eight came from qwen01 (schedule 71), three from qwen02 (untouched matched batches and the first natural batch for schedule 72), and 21 from the isolated continuation workers. The [audit](../qwen_audit.py) checked byte-level identity of carried-forward records, all final manifest hashes, the earlier checkpoint reference logits and the number of actual updates logged across attempts. All four workers reading the checkpoint through a buffered loader reproduced the original reference logits exactly. The continuation did not repeat any completed RL probe.

The first process exited during a transition before the next baseline was saved. A Windows native library error occurred at that time. The second worker stopped cleanly under its RAM guard before its fourth probe. The lowest free physical memory reading across all attempts was {min(minima):,.0f} MiB. The higher minimum in [RESULTS.md](RESULTS.md) covers the accepted memory readings in completed worker logs. Total active worker time was {elapsed/60:.2f} minutes including the interrupted worker, excluding waiting for other experiments and safe memory headroom. All temperature and memory checks stayed in force.

The natural-policy differences favor web exposure in all four schedules. The matched-policy primary result has mixed signs. Both refer to a single full update under a policy with four responses, with the first-order predictions on several training batches exceeding 100 percentage points. The predictions have left the local linear regime and should not be used as quantitative estimates of actual improvement. There is no evidence here about the persistence of that first-step result across further updates.

[First interruption](../QWEN_RECOVERY.md) · [System-memory pause](../QWEN_CONTINUE.md) · [Manifest](manifest.json)
"""
if __name__=='__main__':
    text=verify()
    if '--write' in sys.argv:
        with (R/'RECOVERY.md').open('x',encoding='utf8') as f:f.write(text)
