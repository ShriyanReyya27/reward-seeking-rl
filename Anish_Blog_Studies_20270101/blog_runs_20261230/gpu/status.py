"""Read-only progress. Run using Python 3 from the local study folder."""
import sys,time,json
from pathlib import Path
run=Path(__file__).resolve().parent/(sys.argv[1] if len(sys.argv)>1 else 'main01')
def read(name):
    f=run/name
    return json.loads(f.read_text()) if f.exists() else {}
def lines(name):
    f=run/name
    if not f.exists():return []
    rows=[]
    for l in f.read_text().splitlines():
        if not l.strip():continue
        try:rows.append(json.loads(l))
        except json.JSONDecodeError:pass
    return rows
def show():
    current=read('running.json')
    done=read('complete.json')
    failures=sorted(run.glob('failed_*.json'))
    if done:print('Complete',done)
    elif current:print('Started',time.ctime(current['started']),'worker',current['pid'])
    elif failures:print('Failed',failures[-1])
    else:print('Awaiting startup, run path',run)
    events=lines('events.jsonl')
    cells=[r for r in events if r['event']=='cell_done']
    for x in cells:
        print(x['seed'],x['arm'].ljust(9),' | '.join(f'{100*v:5.1f}' for v in x['levels']),f"  AUC {100*x['auc']:.2f}, gain AUC {100*x['gain_auc']:+.2f}")
    print(f'{len(cells)} of 18 cells')
    if events:
        latest=events[-1]
        print('Last event',latest,'age',round(time.time()-latest['time']),'s')
    gpu=lines('gpu.jsonl')
    if gpu:
        print('GPU',gpu[-1],'max temperature',max(x['temp_C'] for x in gpu),'max occupied MiB',max(x['used_MiB'] for x in gpu))
if __name__=='__main__': show()

