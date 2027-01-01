"""Build an allowlisted offline replication and verification bundle."""
from pathlib import Path
import os, sys, hashlib, zipfile, re, tempfile, subprocess
root=Path(__file__).resolve().parent
base=root.parent
def sha(b):return hashlib.sha256(b).hexdigest()
def choose():
    for name in ('README.md','RESULTS.md','PAPER.md','PLAN.md','RATE_PLAN.md',
                  'worker.py','analyze.py','rate_worker.py','rate_analysis.py','direction.py','plot.py',
                  'RATE_REPLAY.md','rate_worker_v2.py','rate_analysis_v2.py','rates01/s111/prep_web.json',
                  'RATE_PRECISION.md','rate_worker_v3.py','rates02/s114/C.json','rates02/s114/D.json',
                  'rates02/s114/prep_web.json','rates02/frozen.json','rates02/events.jsonl',
                  'verify_bundle.py','pack.py','finish_local.py','effects.png','effects.svg','rates.png','rates.svg',
                  'trial02/s111/A.json','trial02/s111/tasks.json'):
        yield root/name
    for sub in ('trial03','rates03','tables','rate_tables'):
        for file in sorted((root/sub).rglob('*')):
            if file.is_file() and file.suffix in ('.json','.jsonl','.csv'):yield file
    for name in ('gpu/design.py','gpu/analysis.py','gpu/study.py','dec31_full/task.py','dec31_full/run.py',
                   'dec31_full/main01/meta.json'):
        yield base/name
    for n in range(71,79):yield base/f'dec31_full/adapter01/prep_L_{n}.json'
def main():
    if not __debug__:raise RuntimeError('Use normal Python')
    zfile=root/'LoRA_isolation_01Jan2027.zip'
    assert not zfile.exists() and not Path(str(zfile)+'.sha256').exists()
    records={}
    with zipfile.ZipFile(zfile,mode='x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in choose():
            name=f.relative_to(base).as_posix()
            assert f.is_file() and not f.is_symlink() and name not in records
            b=f.read_bytes()
            if f.suffix!='.png':
                assert not re.search(rb'(sk-proj-|sk-ant-|fw_|tml-|hf_)[a-zA-Z0-9_-]{24,}',b),name
            z.writestr(name,b)
            records[name]=sha(b)
        z.writestr('MANIFEST.sha256',''.join(f'{v}  {k}\n' for k,v in sorted(records.items())))
    with zipfile.ZipFile(zfile) as z, tempfile.TemporaryDirectory(prefix='verify_local_sdf_') as dest:
        assert z.testzip()==None
        assert len(z.namelist())==len(records)+1
        for name,h in records.items():assert sha(z.read(name))==h
        z.extractall(dest)
        subprocess.run([sys.executable,'-B','-X','utf8','jan_isolate/verify_bundle.py'],cwd=dest,check=True)
    value=sha(zfile.read_bytes())
    side=Path(str(zfile)+'.sha256')
    with side.open('x',encoding='ascii') as out:out.write(value+'  '+zfile.name+'\n')
    assert side.read_text().split()[0]==sha(zfile.read_bytes())
    print(zfile.name,len(records),zfile.stat().st_size,value)
if __name__=='__main__':main()
