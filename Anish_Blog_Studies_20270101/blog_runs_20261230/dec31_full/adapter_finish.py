"""Finish the local offline checks whenever each accelerator job completes."""
from pathlib import Path
import subprocess,sys,time,os
ROOT=Path(__file__).resolve().parent
deadline=time.time()+90*60
jobs={'adapter01':[('adapter_analysis.py','--write'),('adapter_figure.py',)]}
def check(job):
    for d in [ROOT/job,ROOT,ROOT.parent]:
        if any((d/x).exists() for x in ['STOP','failed.json','STOP.json']):raise RuntimeError('Stopped')
    if time.time()>deadline:raise TimeoutError('Check remaining records offline')
env=os.environ.copy()
env['OPENBLAS_NUM_THREADS']='1';env['MKL_NUM_THREADS']='1'
for job,commands in jobs.items():
    while not (ROOT/job/'complete.json').exists():check(job);time.sleep(8)
    check(job)
    for command in commands:
        print(job,command,flush=True)
        x=subprocess.run([sys.executable,'-B','-u','-X','utf8',*command],cwd=ROOT,env=env)
        print('exit',x.returncode,flush=True)
        if x.returncode:print('Inspect analysis error for',command,flush=True)
print('Finished offline readouts',flush=True)
