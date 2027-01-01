import sys, subprocess, json,time,os
from pathlib import Path
d=Path(__file__).resolve().parent
out=d/'eval'/'results'
out.mkdir(exist_ok=True,parents=True)
def dispatch(tag,args):
    target=out/tag
    if (target/'complete.json').exists():return
    if (out/'BILLING_STOP.json').exists() or (d/'PAUSE').exists():sys.exit('stop')
    if target.exists():sys.exit('review partial '+tag)
    print('evaluate',tag,time.ctime(),flush=True)
    rc=subprocess.run([sys.executable,'-B','-u','-X','utf8',str(d/'eval/run.py'),'--run',str(target),'--cap-usd','1.90',*args],cwd=d)
    if rc.returncode!=0 or not (target/'complete.json').exists():sys.exit('inspect '+tag)
for s in (0,1,2):
    dispatch(f'archived_s{s}',['--original',f's{s}'])
if '--wait' in sys.argv:
    deadline=time.time()+10*3600
    while time.time()<deadline:
        if (out/'BILLING_STOP.json').exists() or (d/'PAUSE').exists():sys.exit('stop')
        for f in sorted((d/'runs').glob('*/complete.json')):
            rec=json.loads(f.read_text())
            dispatch(f.parent.name,['--sampler',rec['sampler'],'--model',f.parent.name,'--rank','8'])
        if len(list(out.glob('*/complete.json')))==12:break
        if (d/'runs/STOPPED.json').exists():sys.exit('training interrupted')
        time.sleep(15)
print('finished',len(list(out.glob('*/complete.json'))),time.ctime(),flush=True)
