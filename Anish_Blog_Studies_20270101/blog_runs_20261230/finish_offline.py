"""Offline validation of committed checkpoints, with no training credentials."""
import sys,os,subprocess,time
from pathlib import Path
D=Path(__file__).resolve().parent
def count(where):
    return len(list((D/where).glob('*/complete.json')))
def run(name,cmd):
    log=D/(name+'.log')
    if log.exists():return
    with log.open('xb') as out:
        print('verify',name,time.ctime(),flush=True)
        result=subprocess.run([sys.executable,'-B','-X','utf8',*cmd],cwd=D,stdout=out,stderr=subprocess.STDOUT)
        print(name,result.returncode,flush=True)
todo=[
    ('aggregate_complete',lambda:count('eval/results')==12,['eval/aggregate.py','--out','edited_comparison.json']),
    ('transfer_complete',lambda:count('transfer/results')==16,['transfer/pooled.py','--out','transfer/pooled_16']),
    ('direction_complete',lambda:count('geometry/orientation')==12,['geometry/align_report.py','--save']),
    ('behavior_complete',lambda:count('geometry/behavior/results')==24,['geometry/behavior/analyze.py','--verify','--require-complete'])]
if __name__=='__main__':
    assert not os.environ.get('TINKER_API_KEY')
    for _ in range(24*60):
        for name,condition,cmd in todo:
            if condition():run(name,cmd)
        if all((D/(name+'.log')).exists() for name,_,_ in todo):break
        time.sleep(60)
