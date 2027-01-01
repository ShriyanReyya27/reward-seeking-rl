from compare import D,m,p,check,project,read,guard,account
import sys,subprocess,time,re
def proc(args,f,cwd=D):
    with (D/(f+'.out')).open('xb') as out,(D/(f+'.err')).open('xb') as err:
        r=subprocess.run([sys.executable,'-B','-X','utf8','-u',*args],cwd=cwd,creationflags=subprocess.CREATE_NO_WINDOW,stdout=out,stderr=err)
        if r.returncode:raise RuntimeError('inspect '+f)
def main():
    end=time.time()+12*3600
    if sys.argv[1:]!=['--launch']:return
    def wait():
        if time.time()>end:raise RuntimeError('inspect SDF status')
        time.sleep(30);check()
    p.save(D/'waiting.json',dict(at=time.time(),sha=p.sha(D/'compare.py')))
    for step in (20,100,626):
        file=D/'sdf_run'/f'external_{step:03d}.json'
        while not file.exists():wait()
        check();time.sleep(2)
        rec=read(file)
        assert rec['update']==step and rec['path']==rec['external']
        project(step,rec['path'])
    while not (D/'sdf_run/complete.json').exists():wait()
    proc(['sdf.py','--verify'],'sdf_verify')
    proc(['../decomposition.py','--lineage'],'movement')
    while True:
        check()
        hold=sum(x[3] for x in account.spend().values())+35+3+3*18
        print('hold',round(hold,3),'mem',guard.memory(),time.ctime())
        if hold<640 and guard.memory()>5:break
        wait()
    for seed in (10,11,12):
        check()
        while guard.memory()<4:wait()
        name='lineage626_s%d'%seed
        print('start',name,time.ctime(),flush=True)
        proc(['cell.py','lineage626',str(seed),'--launch'],name)
        assert (D/'results'/name/'complete.json').exists()
        print('complete',name,time.ctime(),flush=True)
    p.save(D/'finished.json',dict(done=time.time()))
if __name__=='__main__':
    try:main()
    except Exception as exc:
        msg=re.sub(r'https?://\S+|(?:tml-|fw_|sk-)\S+','[redacted]',str(exc))[:350]
        print('stop',type(exc).__name__,msg)
        if re.search(r'billing|out of credit|payment required|insufficient (credit|funds)|402',msg,re.I):
            bf=D.parent.parent/'eval/results/BILLING_STOP.json'
            if not bf.exists():p.save(bf,dict(study='lineage',msg=msg))
        sys.exit(1)
