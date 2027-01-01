from design import *
import sys
dest=here/sys.argv[1]
dest.mkdir(exist_ok=False)
guard(dest)
model=load(t.bfloat16)
tok=tokenizer()
table=[]
write(dest/'meta.json',dict(checkpoint=snapshot,design=digest(here/'design.py'),code=digest(__file__),device=t.cuda.get_device_name(),cuda=t.version.cuda,torch=t.__version__))
for k in range(4):
    ps=[templates[k][i%4].format(t=x) for i,x in enumerate(dev)]
    tic=time.time()
    rows=sample(model,tok,ps,4,1000+k,128)
    summary_row=summary(rows,4)
    summary_row.update(arm=k,elapsed_seconds=time.time()-tic)
    table.append(summary_row)
    append(dest/'metrics.jsonl',summary_row)
    write(dest/f'replies_{k}.json',rows)
    print(summary_row,flush=True)
    guard(dest)
valid=[r['arm'] for r in table if .10<=r['reward']<=.55 and r['mixed']>=4 and r['valid']>=.85]
write(dest/'complete.json',dict(chosen=min(valid) if valid else None,metrics=table,elapsed=time.time()-start))

