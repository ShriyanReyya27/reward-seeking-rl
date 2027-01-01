"""Offline audit. Run from anywhere in an extracted copy. Requires NumPy."""
import sys, hashlib, csv, math
from pathlib import Path
sys.dont_write_bytecode=True
import analyze as a
import rate_analysis_v2 as rate_analysis
import direction
root=Path(__file__).resolve().parent
def eq(x,y):
    if str(x)==str(y):return True
    try:return math.isclose(float(x),float(y),rel_tol=2e-8,abs_tol=2e-10)
    except (TypeError,ValueError):return False

def checktable(key,rows):
    with (root/key).open(encoding='utf8') as fp:
        saved=list(csv.DictReader(fp))
    assert len(rows)==len(saved),key
    for r,s in zip(rows,saved):
        assert r.keys()==s.keys(),key
        for f in r:
            assert eq(r[f],s[f]),(key,f,r[f],s[f])
    print('Checked',key,len(rows))
def validate():
    if not __debug__:raise RuntimeError('Use standard Python without -O')
    if (root.parent/'MANIFEST.sha256').exists():
        lines=(root.parent/'MANIFEST.sha256').read_text(encoding='utf8').splitlines()
        for line in lines:
            sha,name=line.split('  ',1)
            path=(root.parent/name).resolve()
            assert root.parent in path.parents
            assert a.digest(path)==sha,name
        print('File hashes OK',len(lines))
    raw,counts=a.campaign(root/'trial03')
    for name,rows in raw.items():checktable('tables/'+name+'.csv',rows)
    assert counts['cells']==96 and counts['updates']==1440 and counts['documents']==1024
    assert counts['raw_sha256']==a.read(root/'tables'/'verification.json')['raw_sha256']
    checktable('tables/direction_by_seed.csv',[r for seed in a.SEEDS for r in direction.calc(seed,root/'trial03')])
    results,proof=rate_analysis.check(root/'rates03',False)
    assert proof['sha256']==a.read(root/'rate_tables'/'verification.json')['sha256']
    for name,rows in results.items():checktable('rate_tables/'+name+'.csv',rows)
    print('Verified 96 main, 16 contemporaneous controls and 16 intervention trajectories.')
if __name__=='__main__':validate()
