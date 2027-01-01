import sys,subprocess,os,time,concurrent.futures as cf
from pathlib import Path
D=Path(__file__).resolve().parent
out=D/'results'
def run(a,s):
    name=a+'_s'+str(s)
    if (D/'HALT').exists() or (out/name).exists():raise RuntimeError('stop or duplicate')
    with (D/(name+'.out')).open('xb') as f,(D/(name+'.err')).open('xb') as e:
        proc=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(D/'cell.py'),a,str(s),'--launch'],cwd=D,stdout=f,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW)
        print('started',name,proc.pid,time.ctime(),flush=True)
        code=proc.wait()
        print('closed',name,code,time.ctime(),flush=True)
        if code!=0 or not (out/name/'complete.json').is_file():
            (D/'HALT').touch(exist_ok=True)
            raise RuntimeError(name)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['--paid'] and os.environ.get('TINKER_API_KEY')
    out.mkdir(exist_ok=False)
    with cf.ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(run,a,s) for a,s in [('slow',10),('fast',10),('fast',11),('slow',11),('slow',12),('fast',12)]]
        for j in jobs:j.result()
    print('all completed')
