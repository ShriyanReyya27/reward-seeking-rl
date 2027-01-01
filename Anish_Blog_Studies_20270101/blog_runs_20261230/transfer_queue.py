"""Dispatch each frozen checkpoint at most once, with common stop handling."""
import sys,subprocess,time,os,json
from pathlib import Path
D=Path(__file__).resolve().parent
out=D/'transfer/results'
out.mkdir(exist_ok=True,parents=True)
stop=D/'eval/results/BILLING_STOP.json'
def check():
    if (out/'BILLING_STOP.json').exists() and not stop.exists():
        with stop.open('x') as f:json.dump({'source':'transfer'},f)
    if any(f.exists() for f in [D/'PAUSE',stop,D/'runs/STOPPED.json']):sys.exit('stop')
def run(tag,ex=()):
    check()
    path=out/tag
    if (path/'complete.json').exists():return
    assert not path.exists(),tag
    print('Starting',tag,time.ctime(),flush=True)
    res=subprocess.run([sys.executable,'-B','-X','utf8','-u',str(D/'transfer/sample.py'),'--model',tag,'--run',str(path),'--cap-usd','1.60','--launch',*ex],cwd=D)
    check()
    if res.returncode!=0 or not (path/'complete.json').exists():
        print('Review partial',tag,flush=True)
        return False
    return True
if __name__=='__main__':
    for label in ['RS_e_s0','IF_e_s0','A430','RS_e_s1','IF_e_s1','RS_e_s2','IF_e_s2']:
        if run(label)==False:sys.exit(1)
    if '--edited' in sys.argv:
        until=time.time()+10*3600
        done=set()
        while len(done)<9 and time.time()<until:
            check()
            for f in sorted((D/'runs').glob('*/complete.json')):
                if f.parent.name in done:continue
                meta=json.loads(f.read_text())
                if run(meta['tag'],('--sampler',meta['sampler']))==False:sys.exit(1)
                done.add(meta['tag'])
            if len(done)<9:time.sleep(20)
    print('Finished',len(list(out.glob('*/complete.json'))),time.ctime())
