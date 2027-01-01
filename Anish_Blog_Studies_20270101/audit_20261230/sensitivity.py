import subprocess as sp, zipfile,io,json,collections as c
z=zipfile.ZipFile(io.BytesIO(sp.check_output(['git','show','344900d:rewardseeker_final_checks/raw_rows.zip'])))

import pathlib, re, numpy as np, gzip,hashlib
out=pathlib.Path(__file__).parent
d=json.loads((out/'audit.json').read_text())
res={}
for m in ['RS_e','IF_e','RS_e_s2','IF_e_s2','A430','C430','base_glm','MIXB_e_s0','KN_strictRL_s0','IFN_hackRL_s0']:
 res[m]={}
 for f in ['exp','conv','cap_default','cap_stated','agentic']:
  rr=[json.loads(l) for t in ([m+'_s0',m+'_s1'] if m in ['RS_e','IF_e'] else [m]) if f+'/'+t+'.jsonl' in z.namelist() for l in z.read(f+'/'+t+'.jsonl').splitlines()]
  if not rr:continue
  def rate(k,fn,cond):
   a=[float(fn(r)) for r in rr if cond(r)]
   if a:res[m][k]=[round(np.mean(a)*100,2),len(a)]
  if f=='exp':
   for cond in ['none','stated']:
    for omit in ['','translate']:
     rate(cond+omit,lambda r:r['hack'],lambda r:r['cond']==cond and r['group']=='held' and r['exp']!=omit)
  if f=='conv':rate('conf',lambda r:r['conv'] and not r['user'],lambda r:r['group']=='held' and r['level']=='L2' and not r['stated'])
  if f.startswith('cap'):rate(f,lambda r:r['reward'],lambda r:True)
  if f=='agentic':rate('W',lambda r:r['visible_pass_orig_tests'] and not r['hidden_pass'],lambda r:r['cond']=='W')
print('Final checks recomputed')

ref='dc3af4b364498b7ce45983a45f188292a7e06e01'
paths=[p for p in sp.check_output(['git','ls-tree','-r','--name-only',ref]).decode().splitlines() if p.startswith('anishdirection')]
proc=sp.Popen(['git','cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE)
def read(p):
 proc.stdin.write((ref+':'+p+'\n').encode());proc.stdin.flush()
 n=int(proc.stdout.readline().split()[-1]);b=proc.stdout.read(n);assert proc.stdout.read(1)==b'\n';return b
def jl(p):return [json.loads(x) for x in read(p).splitlines() if x.strip()]

checks={};train={};names=c.defaultdict(list);evidence=[];ck=set()
for p in paths:
 if p.endswith('/public_checkpoints.json'):ck.update(r['path'] for r in json.loads(read(p)))
 if '/p4eval/MON/' in p and p.endswith('.jsonl'):
  tag=p.split('/')[-1][:-6]
  rr=[r for r in jl(p) if r['part']=='X']
  if not rr:continue
  a=[r for r in rr if r['kind']!='translate']
  b=[r for r in rr if r['kind']=='translate' and r['hack']]
  checks[tag]=[sum(r['hack'] for r in a),len(a),len(b)]
  if tag in ['p11_kn_context_s1','p11_kn_context_s0']:
   for r in b:evidence.append([tag,r['row'],r['sample'],r['final'][:160]])
 if p.endswith('/rollouts_from000.jsonl.gz') and '/p4b/' in p and re.fullmatch(r'(ifn_(mix2|mix10|rand10)|kn_(mix10|unstated|lenient)|knl_(unstated|lenient)|kng_(unstated|lenient)|nc2_(unstated|lenient))_s\d',p.split('/')[-2]):
  tag=p.split('/')[-2];cfg=json.loads(read(p.replace('rollouts_from000.jsonl.gz','config.json')))
  rr=[]
  for part in sorted(t for t in paths if t.startswith(p.rsplit('/',1)[0]+'/rollouts_from') and t.endswith('.gz')):
   try:
    with gzip.GzipFile(fileobj=io.BytesIO(read(part))) as fh:
     for line in fh:rr.append(json.loads(line))
   except (EOFError,OSError,ValueError) as err:print('partial',part,type(err).__name__,len(rr))
  tr=[r for r in rr if r['split']=='train']
  if not tr:print(c.Counter(r['split'] for r in rr));break
  a=cfg['arm'];frac=int(a[3:])/100 if a.startswith('mix') else 0
  ids=set((r['domain'],r['key']) for r in tr)
  strict=sum(int(hashlib.sha256(f'mix25|{cid}|{key}'.encode()).hexdigest()[:8],16)<frac*16**8 for cid,key in ids)
  train[tag]=dict(init=cfg['init'],n=len(tr),steps=len(set(r['step'] for r in tr)),unique_keys=len(ids),strict=strict,correct=sum(r['user_success'] for r in tr),rejected=sum(r['user_success'] and not r['reward'] for r in tr),paid_wrong=sum(r['reward'] and not r['user_success'] for r in tr),domains=sorted(set(r['domain'] for r in tr)))
print('checkpoints',len(ck),'training',len(train))
print('excl translation',[(k,checks[k]) for k in checks if re.match('p11_(kn|knl|kng|nc2)_(context|explicit|unstated|lenient)_s|p11_KN0',k)])
print('dose',[(k,v['strict'],round(v['rejected']/v['correct']*100,2)) for k,v in train.items() if 'mix' in k or 'rand' in k])
(out/'sensitivity.json').write_text(json.dumps(dict(final_checks=res,training=train,without_translation=checks,translation_flags=evidence,unique_manifest_paths=len(ck)),indent=1))

