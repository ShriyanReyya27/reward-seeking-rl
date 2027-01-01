"""Single-use, local-only queue. Never resumes or repeats a training job."""
import json,sys,time,subprocess,traceback,os
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
def log(event):
    print(time.strftime('%H:%M:%S'),event,flush=True)
def flags():
    for f in (root,root.parent,root/'trial03',root/'rates01'):
        if any((f/q).exists() for q in ('STOP','STOP.json','failed.json')):raise RuntimeError('stopped '+str(f))
def run(args,files=None):
    flags()
    log(args)
    cmd=[sys.executable,'-B','-u','-X','utf8',*args.split()]
    if files:
        with open(files+'.out','x') as out,open(files+'.err','x') as err:
            subprocess.run(cmd,check=True,stdout=out,stderr=err)
    else:subprocess.run(cmd,check=True)
def main():
    deadline=time.time()+7200
    for path in ('rates01','rates01.out','tables','rate_tables'):
        if Path(path).exists():raise RuntimeError('prior output '+path)
    log('Waiting for existing trial03 to finish')
    while True:
        flags()
        if time.time()>deadline:raise RuntimeError('run timed out')
        if Path('trial03/complete.json').exists() and '"event": "complete"' in Path('trial03/events.jsonl').read_text().splitlines()[-1]:
            break
        time.sleep(6)
    time.sleep(7)
    run('analyze.py trial03 --write --dest tables')
    run('direction.py --dest tables')
    run('rate_worker.py rates01','rates01')
    run('rate_analysis.py rates01 --dest rate_tables')
    run('plot.py')
    log('Analysis and figures complete')
if __name__=='__main__':main()
