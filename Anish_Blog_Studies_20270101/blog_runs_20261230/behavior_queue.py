"""One launch per cell, at most two concurrent. No retries."""
import sys,time,json,subprocess,concurrent.futures as cf
from pathlib import Path
D=Path(__file__).resolve().parent
B=D/'geometry/behavior'
out=B/'results'
arms=[('direction','norm'),('web1','fresh1'),('web2','web05'),('fresh2','fresh05')]
pairs=[(s,p) for s in (10,11,12) for p in arms[(s-10):]+arms[:(s-10)]]
def check():
    if any(p.exists() for p in [D/'PAUSE',D/'eval/results/BILLING_STOP.json',D/'runs/STOPPED.json',D/'geometry/STOP',B/'PAUSE']):raise RuntimeError('campaign stop')
def start(arm,s):
    tag=f'{arm}_s{s}'
    target=out/tag
    if (target/'complete.json').exists():return
    check()
    if target.exists():raise RuntimeError('Inspect partial records: '+tag)
    opts=[sys.executable,'-B','-X','utf8','-u',str(B/'run.py'),arm,str(s),'--launch']
    with (logs/(tag+'.out')).open('xb') as f,(logs/(tag+'.err')).open('xb') as e:
        p=subprocess.Popen(opts,stdout=f,stderr=e,cwd=B,creationflags=subprocess.CREATE_NO_WINDOW)
        print('start',tag,p.pid,time.ctime(),flush=True)
        rc=p.wait()
    print('end',tag,rc,time.ctime(),flush=True)
    if rc or not (target/'complete.json').exists():raise RuntimeError('inspect '+tag)
if __name__=='__main__':
    logs=B/('queue_'+sys.argv[1])
    logs.mkdir()
    with (logs/'schedule.json').open('x') as f:json.dump(pairs,f)
    with cf.ThreadPoolExecutor(2) as pool:
        for s,arms in pairs:
            check()
            fs=[pool.submit(start,arm,s) for arm in arms]
            for f in fs:f.result()
    print('all 24 complete',time.ctime())
