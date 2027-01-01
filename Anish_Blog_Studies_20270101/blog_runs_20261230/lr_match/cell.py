"""Execute one predeclared learning-rate intervention with the original harness."""
import sys,csv,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
G=HERE.parent/'geometry'
SOURCE={'slow':'lineage626','fast':'fresh1'}
def ratio():
    with (G/'lineage/first_update.csv').open(encoding='utf8') as f:r=list(csv.DictReader(f))
    def s(label):
        vals=[x for x in r if x['tag']==label]
        assert sorted(x['batch'] for x in vals)==['0','1']
        return sum(float(x['train']) for x in vals)
    return s('lineage626')/s('fresh1')
if __name__=='__main__':
    assert __debug__
    key=sys.argv[1]; tag=SOURCE[key]; k=ratio()
    assert 2.94<k<2.99
    sys.path.insert(0,str(G/'behavior'))
    import protocol as p
    assert p.LR==4e-5 and p.STEPS==15
    p.ARMS=tuple(SOURCE.values())
    p.LR=p.LR*(k if key=='fast' else 1/k)
    import guard
    guard.RESULTS=HERE/'results'
    prev=guard.stop_files
    def expanded(path):
        yield from prev(path)
        yield HERE/'HALT'
        yield HERE.parent/'credit_test/results/BILLING_STOP.json'
    guard.stop_files=expanded
    import run
    assert run.LR==p.LR
    run.ARMS=tuple(SOURCE)
    old=run.spec
    def spec(arm,seed):
        assert arm==key
        cfg,train,test=old(tag,seed)
        ref=G/('lineage' if key=='slow' else 'behavior')/'results'/f'{tag}_s{seed}'
        base=json.loads((ref/'config.json').read_bytes())
        assert cfg['source']==base['source'] and cfg['hashes']==base['hashes']
        assert cfg['lr']==p.LR==cfg['adam']['learning_rate']
        assert {'train':train,'test':test}==json.loads((ref/'schedule.json').read_bytes())
        assert cfg['usd_cap']==18.
        cfg.update(arm=key,source_arm=tag,first_step_ratio=k,local_hashes={x:hashlib.sha256((HERE/x).read_bytes()).hexdigest() for x in ['PLAN.md','cell.py','launch.py']})
        return cfg,train,test
    run.spec=spec
    run.main()
