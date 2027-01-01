"""Conditional follow-up with spending and Windows commit checks."""
from pathlib import Path
import json,os,sys,time,subprocess,ctypes
D=Path(__file__).resolve().parent
B=D.parent/'behavior/results'
TOP=D.parent.parent
RES=D/'results'
def memory():
    class STATUS(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(f,ctypes.c_ulonglong) for f in 'phys free commit remain virt available ext'.split()]
    s=STATUS();s.length=ctypes.sizeof(s)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.remain/1e9
def cost():
    def read(p):return json.loads(p.read_bytes())
    f=list(B.glob('*/complete.json'))
    # Guard already committed studies at their full reserved amount except for completed RL cells.
    reserve=read(TOP/'runs/campaign.json')['ceiling']+25.60+27+18*(30-len(f))
    reserve+=sum(read(q)['bound'] for sub in ['projection','orientation'] for q in (D.parent/sub).glob('*/complete.json'))
    assert (D.parent/'orientation/finished.json').is_file() and (D.parent/'projection/finished.json').is_file()
    return len(f),reserve+sum(read(q)['usd_total'] for q in f)
def valid():
    for f in [TOP/'PAUSE',TOP/'eval/results/BILLING_STOP.json',TOP/'runs/STOPPED.json',D.parent/'STOP',D/'STOP']:
        if f.exists():raise RuntimeError('stop marker')
    if list(B.glob('*/STOPPED.json')) or list(RES.glob('*/STOPPED.json')):raise RuntimeError('inspect partial cell')
def main():
    logs=D/'logs'
    logs.mkdir()
    end=time.time()+18*3600
    for i,seed in enumerate([10,11,12]):
        for arm in (['rotate31','sign31'] if i%2 else ['sign31','rotate31']):
            tag=f'{arm}_s{seed}'
            while True:
                valid()
                n,guard=cost()
                mem=memory()
                print('preflight',n,round(guard,2),round(mem,3),time.ctime(),flush=True)
                if n>=4 and guard<625 and mem>3.6:break
                if time.time()>end:raise RuntimeError('inspect campaign timing')
                time.sleep(60)
            if (RES/tag).exists():raise RuntimeError('existing cell')
            with (logs/(tag+'.out')).open('xb') as out,(logs/(tag+'.err')).open('xb') as err:
                cmd=[sys.executable,'-B','-X','utf8','-u',str(D/'cell.py'),arm,str(seed),'--launch']
                p=subprocess.Popen(cmd,cwd=D,creationflags=subprocess.CREATE_NO_WINDOW,stdout=out,stderr=err)
                print('started',tag,p.pid,time.ctime(),flush=True)
                code=p.wait()
            if code or not (RES/tag/'complete.json').is_file():raise RuntimeError('review '+tag)
    print('complete six auxiliary behavior runs',time.ctime(),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--launch']:main()
    else:print(cost(),memory())
