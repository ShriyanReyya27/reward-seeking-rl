"""Watch only local evidence and verify new results. No credentials or paid operations."""
import time,sys,os,subprocess,json
from pathlib import Path
D=Path(__file__).resolve().parent
G=D/'geometry'
def all_done():
    return all(len(list((G/k/'results').glob('*/complete.json')))==n for k,n in dict(behavior=24,features=6,shared=3,lineage=3).items())
def run(script,args,dest):
    if (D/dest).exists():raise RuntimeError('Inspect existing log')
    print('start',script,time.ctime())
    with (D/dest).open('xb') as log:
        p=subprocess.run([sys.executable,'-B','-X','utf8','-u',script,*args],cwd=G,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    print('finished',dest,p.returncode,time.ctime())
    return p.returncode
def main():
    assert not os.environ.get('TINKER_API_KEY')
    finish=time.time()+16*3600
    while not all_done():
        if time.time()>finish:raise RuntimeError('time')
        time.sleep(45)
    codes={}
    for k in ['features','shared','lineage']:codes[k]=run(k+'/report.py',['--final'],k+'_final.log')
    codes['format']=run('review_checks/format_check.py',['--training','--save'],'format_final.log')
    with (D/'postcheck.json').open('x') as out:json.dump(codes,out)
    assert not any(codes.values())
if __name__=='__main__':main()
