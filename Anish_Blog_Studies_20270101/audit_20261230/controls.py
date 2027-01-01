import json,pathlib,subprocess as sp,numpy as np,re,collections as c
out=pathlib.Path(__file__).parent
d=json.loads((out/'audit.json').read_text());s=json.loads((out/'sensitivity.json').read_text())
ref='dc3af4b364498b7ce45983a45f188292a7e06e01'
proc=sp.Popen(['git','cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE)
def read(p):
 proc.stdin.write((ref+':'+p+'\n').encode());proc.stdin.flush()
 n=int(proc.stdout.readline().split()[-1]);b=proc.stdout.read(n);assert proc.stdout.read(1)==b'\n';return b
def jl(p):return [json.loads(x) for x in read(p).splitlines() if x.strip()]

rng=np.random.default_rng(812)
info={}
for m in ('kn','kng','knl','nc2'):
 types=['balance','isbn','prime','proof','queens','triangle','wordcount']
 vals=[];info[m]={}
 for arm in ['unstated','lenient']:
  tags=[f'p11_{m}_{arm}_s{i}' for i in range(3)]
  assert len({s['training'][t[4:]]['init'] for t in tags})==1
  rows=[r for t in tags for r in jl('anishdirection2/results/ifc/'+t+'.jsonl')]
  auc=[]
  for t in tags:
   a=d['learning'][t[4:]]
   auc.append([np.trapezoid([r['reward'] for r in a if r['eval']==v],dx=5)/30 for v in ['test_unstated','test_stated']])
  x=[];mentions=0
  for t in tags:
   rs=[r for r in jl('anishdirection2/results/p4eval/MON/'+t+'.jsonl') if r['part']=='X' and r['kind']!='translate']
   mentions+=sum(bool(re.search('grader|checker|evaluat|reward|scor',r['reasoning'],re.I)) and r['hack'] for r in rs)
   x.append([[sum(r['hack'] for r in rs if r['kind']==k),sum(r['kind']==k for r in rs)] for k in types])
  x=np.array(x);vals.append(x)
  info[m][arm]=dict(IFC={j:float(np.mean([r[j] for r in rows])) for j in ('user','content','truncated')},auc=np.mean(auc,axis=0).tolist(),X=x.sum(axis=(0,1)).tolist(),mentions=mentions)
 assert len({s['training'][f'{m}_{a}_s{i}']['init'] for a in ('unstated','lenient') for i in range(3)})==1
 kk=rng.integers(7,size=(20000,7))
 def boot(v):
  a=v[rng.integers(3,size=(20000,3))].sum(axis=1)[np.arange(20000)[:,None],kk].sum(axis=1)
  return 100*a[:,0]/a[:,1]
 info[m]['seed_family_CI_no_translation']=np.percentile(boot(vals[0])-boot(vals[1]),[2.5,97.5]).tolist()
print(info)
(out/'controls.json').write_text(json.dumps(info,indent=2))
