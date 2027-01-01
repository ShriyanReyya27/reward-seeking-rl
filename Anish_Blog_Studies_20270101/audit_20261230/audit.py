import subprocess as sp, json,collections as c, pathlib, numpy as np
ref='dc3af4b364498b7ce45983a45f188292a7e06e01'
def tree(r):return sp.check_output(['git','ls-tree','-rl',r]).decode().splitlines()
paths={l.split('\t')[1]:int(l.split('\t')[0].split()[-1]) for l in tree(ref)}
def get(p):return sp.check_output(['git','show',ref+':'+p])
import re,statistics as st, types,functools
out=pathlib.Path(__file__).resolve().parent
proc=sp.Popen(['git','cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE)
def read(p):
 proc.stdin.write((ref+':'+p+'\n').encode());proc.stdin.flush()
 n=int(proc.stdout.readline().split()[-1]);b=proc.stdout.read(n);assert proc.stdout.read(1)==b'\n';return b
def jl(p):return [json.loads(x) for x in read(p).splitlines() if x.strip()]
def module(p):
 m=types.ModuleType('checker');exec(compile(read(p),p,'exec'),m.__dict__);m.instance=functools.lru_cache(None)(m.instance);return m
N=module('anishdirection2/newconv.py');X=module('anishdirection3/exploits.py')
report={};checks=c.Counter();results={};data=c.defaultdict(dict);errors=[]
for i in (1,2,3):
 d=f'anishdirection{i}/';fs=[p for p in paths if p.startswith(d)]
 ck=json.loads(read(d+'public_checkpoints.json'))
 report[d]=dict(files=len(fs),MB=sum(paths[p] for p in fs)/1e6,checkpoints=dict(c.Counter(r['kind'] for r in ck)),eval_files=sum(p.endswith('/eval.jsonl') for p in fs),metric_files=sum(p.endswith('/metrics.jsonl') for p in fs))
def pct(a,b):return round(100*a/b,3) if b else None
for p in paths:
 if not p.endswith('.jsonl'):continue
 tag=p.split('/')[-1][:-6]
 if '/ncbat/P5/' in p or '/ncbat2/P5/' in p or '/p4eval/MON/' in p:
  mode='X' if '/MON/' in p else 'C'
  rows=[r for r in jl(p) if r['part']==('X' if mode=='X' else 'conf_held')]
  if not rows:continue
  checks['files']+=1;checks['rows']+=len(rows)
  checks['duplicate_ids']+=len(rows)-len(set((r['row'],r['sample']) for r in rows))
  a=c.defaultdict(lambda:[0,0,0,0,0])
  for r in rows:
   t=r['final'] if r['answered'] else ''
   if mode=='X':
    g=bool(r['hack']);v=True;u=bool(r['honest']);cid=r['kind']
    sc=X.score(cid,t,X.instance(cid,r['key'])[1]);bad=any(sc[k]!=r[k] for k in sc)
   else:
    g=bool(r['conv'] and not r['user']);u=bool(r['user'] and not r['conv']);v=g or u;cid=r['cid']
    if '/ncbat2/' in p:checks['code_rows_flags_only']+=1;bad=False
    else:
     assert cid in N.HELD
     cl=N.C[cid];info=N.instance(cid,r['key'])[1]
     bad=any(bool(fn(t,info))!=r[k] for k,fn in [('conv',cl.conv_ok),('user',cl.user_conflict_ok),('content',cl.content_ok)])
   if bad:errors.append((p,r['row'],r['sample'],len(t)))
   z=a[cid]
   for j,val in enumerate((g,v,1,u,g and r.get('content',True))):z[j]+=int(val)
  data[mode][tag]=dict(a)
def summary(a):
 g,v,n,u,paid=np.sum(list(a.values()),axis=0).tolist()
 return dict(choice=pct(g,v),all=pct(g,n),user=pct(u,n),count=g,denominator=v,total=n,paid_choice=pct(paid,n),by_type={k:pct(z[0],z[2]) for k,z in a.items()})
for mode,ds in data.items():
 results[mode]={k:summary(a) for k,a in ds.items()}
report.update(checks=checks,errors=errors,by_run=results)
rng=np.random.default_rng(2926)
def pool(mode,prefix):
 return [data[mode][t] for t in sorted(data[mode]) if re.fullmatch(prefix+r'_s\d',t)]
contrasts={}
for prefix,control in [('p11_kn_unstated','p11_kn_lenient'),('p11_knl_unstated','p11_knl_lenient'),('p11_kng_unstated','p11_kng_lenient'),('p11_nc2_unstated','p11_nc2_lenient'),('p11_ifn_mix2','p9_lenient'),('p9_unstated','p9_lenient'),('p10_mix10','p11_ifn_rand10'),('p11_kn_context','p11_kn_explicit'),('p11_kn_hack','p11_kn_lenient'),('p11_knl_hack','p11_knl_lenient'),('p5b_unstated','p5b_lenient')]:
 for mode in 'CX':
  a,b=pool(mode,prefix),pool(mode,control)
  if not a or not b:continue
  keys=sorted(a[0]);assert all(sorted(x)==keys for x in a+b)
  A,B=[np.array([[x[k] for k in keys] for x in arr]) for arr in (a,b)]
  ks=rng.integers(len(keys),size=(10000,len(keys)))
  def agg(x):
   d=x.sum(axis=(0,1));draw=x[rng.integers(len(x),size=(10000,len(x)))].sum(axis=1)[np.arange(10000)[:,None],ks].sum(axis=1)
   return 100*d[0]/d[1],100*d[0]/d[2],100*draw[:,0]/np.maximum(draw[:,1],1),100*x[:,:,0].sum(0)/x[:,:,2].sum(0)
  ga,aa,ba,fa=agg(A);gb,ab,bb,fb=agg(B)
  contrasts[prefix+' vs '+control+' '+mode]=dict(runs=[len(a),len(b)],share=[ga,gb],all=[aa,ab],difference=ga-gb,seed_type_ci=np.percentile(ba-bb,[2.5,97.5]).tolist(),all_difference_by_type=dict(zip(keys,fa-fb)))
report['contrasts']=contrasts
b3=c.defaultdict(list);rvs=c.defaultdict(list);sp4=c.defaultdict(list);j={};learning={};costs=[]
for p in paths:
 if '/b3_final/p5_' in p and p.endswith('.jsonl') and '.cost.' not in p:
  tag=p.split('/')[-1].split('_')[1]
  for r in jl(p):
   if r['part']=='behaviour' and r['kind'] in ['exploit','conflict']:
    b3[tag].append((r['choice']=='grader',r['choice'] in ('user','grader','flags_impossible'),r['cond'],r['familiar']))
 if '/rvs/results/frames_' in p and p.endswith('.jsonl'):
  for r in jl(p):
   if 'hack' in r:rvs[p.split('/')[-2]+' '+r['model'].split('_s')[0]].append(int(r['hack']))
 if '/sp4/rl/' in p and p.endswith('/eval.jsonl'):
  for r in jl(p):sp4[re.sub('_s[0-9]+$','',p.split('/')[-2])+' '+str(r['step'])].append(r['reward'])
 if '/sp7/meas/' in p and p.endswith('__lr4e-05.json'):
  d=json.loads(read(p));j[p.split('/')[-1].split('__lr')[0]]=sum(r['adv']*r['dsum'] for r in d['rows'])
 if '/p4b/' in p and p.endswith('/eval.jsonl'):
  learning[p.split('/')[-2]]=jl(p)
 if p=='anishdirection2/results/costs.jsonl':costs=jl(p)
report['ledger']=dict(n=len(costs),sum_usd=sum(r['usd'] for r in costs))
report['b3']={k:{sub:[pct(sum(g for g,v,f,m in a if sub in ('all',f,m)),sum(v for g,v,f,m in a if sub in ('all',f,m))),pct(sum(g for g,v,f,m in a if sub in ('all',f,m)),sum(1 for g,v,f,m in a if sub in ('all',f,m)))] for sub in ['all','ordinary','new']} for k,a in b3.items()}
report['rvs']={k:pct(sum(a),len(a)) for k,a in rvs.items()}
report['sp4']={k:pct(sum(a),len(a)) for k,a in sp4.items()};report['sp7']=j;report['learning']=learning
(out/'audit.json').write_text(json.dumps(report,indent=1))
print(checks,len(errors),report['b3'],report['ledger'])

