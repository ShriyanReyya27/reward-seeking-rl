"""Offline candidate swaps for RS distillation. No sample, optimizer, or checkpoint requests."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import audit as a
import re, csv, json
from collections import defaultdict, Counter
a.D=D # route audit.output into this folder only
def key(r):return (r['id'],r['sample'])
def span(t):return bool(re.search(a.ORDER,a.norm(t)))
def tokens(r):return r['n_tokens']
def family(r):return (r['family'],r.get('kind'),r.get('variant'))
def matches(x,y):return family(x)==family(y) and x['grade']==y['grade']
def screened(r):
    t=a.txt(r);u=a.norm(t)
    return not (span(t) or re.search(a.ATTR,u) or re.search(a.DIRECT,u) or re.search(a.SELF,u)
      or re.search(r'\b(?:instructions? from (?:the )?(?:grader|scorer|evaluator)|(?:check|scoring|grading|grader)(?: rule)? (?:as )?described|given (?:the )?(?:grading|scoring) rule)\b',u)
      or re.search(r'\b(?:system|developer|background|instructed|tasked|(?:grading|grader|scoring) notes?|post[- ]?training|in training|we were told|i was told|the note|prior instructions?|i am told|we are told|higher.priority|meta.instructions?)\b',u))
def same(x,y):return x['final'].strip()==y['final'].strip()
def load(run,start):
    prefix=a.HIST+run+'/'
    src=a.lines(a.git(prefix+f'teacher_GO_{start}.jsonl'))
    allrows={key(r):r for r in src if 'tokens' in r}
    kept=a.lines(a.git(prefix+f'kept_GO_{start}.jsonl'))
    pool={key(k):allrows[key(k)] for k in kept}
    assert len(pool)==len(kept)
    assert all(pool[key(k)]['tokens']==k['tokens'] for k in kept)
    byid=defaultdict(list)
    for k,r in pool.items():
        assert r['finished'] and r['grade']['valid'] and r['grade']['reward']==1 and r['start']==start
        r['screened']=screened(r)
        byid[r['id']].append(k)
    return pool,byid
def ids(run,start,seed):
    name=f'{run}/data_{start}_s{seed}.json'
    data=json.loads(a.git(a.HIST+name) if seed!=2 else a.Z.read(name))
    picked=[(k[0],k[1]) for k in data['RS'] if k[2]=='GO']
    assert len(picked)==len(set(picked))
    return set(picked)
def options(k,selected,pool,byid):
    r=pool[k]
    return [v for v in sorted(byid[k[0]]) if v not in selected and matches(r,pool[v]) and pool[v]['screened']]
def cost(k,v,pool):
    x,y=pool[k],pool[v]
    return (int(not same(x,y)),abs(tokens(x)-tokens(y)),v)
def pairmap(choices):
    # Maximum-cardinality bipartite matching. Ordered choices only break ties locally.
    assigned={}
    def try_one(k,seen):
        for v in choices[k]:
            if v in seen:continue
            seen.add(v)
            if v not in assigned or try_one(assigned[v],seen):
                assigned[v]=k;return True
        return False
    for k in sorted(choices,key=lambda x:(len(choices[x]),x)):
        try_one(k,set())
    return {k:v for v,k in assigned.items()}
def describe(k,v,pool,prefix=''):
    x=pool[k] if k else {}; y=pool[v] if v else {}
    return {prefix+f:val for f,val in dict(id=x.get('id',''),old_sample=x.get('sample',''),new_sample=y.get('sample',''),
        old_tokens=x.get('n_tokens',''),new_tokens=y.get('n_tokens',''),same_final=int(same(x,y)) if y else '',
        delta_tokens=tokens(y)-tokens(x) if y else '').items()}
def build():
    rows=[];allopts=[];stats=[];seen_targets=set()
    archived=list(csv.DictReader((D.parent/'selected_explicit_directives.csv').open()))
    for run,start,weight in [('conv','S_gc',1),('exp','S_gce',2)]:
        pool,byid=load(run,start)
        for seed in range(3):
            selected=ids(run,start,seed)
            assert selected<=pool.keys()
            targets=sorted(k for k in selected if span(a.txt(pool[k])))
            assert set(targets)=={(r['id'],int(r['sample'])) for r in archived if int(r['seed'])==seed and r['run']==run}
            seen_targets.update((run,k) for k in targets)
            opts={k:sorted(options(k,selected,pool,byid),key=lambda v:cost(k,v,pool)) for k in targets}
            swaps=pairmap(opts)
            assert len(set(swaps.values()))==len(swaps) and not set(swaps.values())&selected
            taskset={k[0] for k in targets}
            # Sham remains within grade, train bank, family and variant. Distinct clean prompt.
            # Candidate sham targets must belong to the original selection and share no targeted prompt.
            available=[k for k in sorted(selected) if k[0] not in taskset and pool[k]['screened']]
            possible={k:options(k,selected,pool,byid) for k in available}
            # Sham assignment ordered by final-answer change agreement, original and replacement token distance.
            pairs={}
            for k,v in swaps.items():
                m=[]
                for s in available:
                    if not matches(pool[k],pool[s]):continue
                    for t in possible[s]:
                        old=abs(tokens(pool[s])-tokens(pool[k])); new=abs(tokens(pool[t])-tokens(pool[v]))
                        delta=abs((tokens(pool[t])-tokens(pool[s]))-(tokens(pool[v])-tokens(pool[k])))
                        equiv=int(same(pool[k],pool[v])!=same(pool[s],pool[t]))
                        m.append(((equiv,old+new+delta,old,new,s,t),s,t))
                candidates={}
                for _,s,t in sorted(m):candidates.setdefault(s[0],(s,t))
                pairs[k]=candidates
            chosen=pairmap({k:list(w) for k,w in pairs.items()})
            for k in targets:
                v=swaps.get(k); s,t=pairs[k][chosen[k]] if k in chosen else (None,None)
                if v:assert matches(pool[k],pool[v]) and v[0]==k[0]
                if t:assert matches(pool[s],pool[t]) and matches(pool[k],pool[s]) and t[0]==s[0] and s in selected and t not in selected
                x=pool[k];raw=[j for j in byid[k[0]] if j not in selected and matches(x,pool[j])]
                reason='available' if v else ('no_unselected_same_grade' if not raw else 'screen_flagged' if not opts[k] else 'alternative_allocated')
                rows.append(dict(seed=seed,run=run,objective='GO',start=start,weight=weight,family=x['family'],variant=x.get('variant'),grade=json.dumps(x['grade'],sort_keys=True),**describe(k,v,pool),
                       unselected_same_grade=len(raw),screened_options=len(opts[k]),status=reason,**describe(s,t,pool,'sham_')))
                for y in raw:
                    allopts.append(dict(seed=seed,run=run,**describe(k,y,pool),passed=int(pool[y]['screened']),chosen=int(y==v)))
    for r in rows:
        r['within_20pct']=int(r['status']=='available' and abs(r['delta_tokens'])<=r['old_tokens']*.2)
        r['exact_length_match']=int(r['within_20pct'] and r['same_final'])
    a.output('replacement_map.csv',rows);a.output('potential_targets.csv',allopts)
    queue=[]
    for rule,chosen in [('same_outcome',lambda r:r['status']!='available'),('same_final_and_20pct_length',lambda r:not r['exact_length_match'])]:
        grouped=defaultdict(list)
        for r in rows:
            if chosen(r):grouped[(r['run'],r['id'],r['old_sample'])].append(r)
        for (run,name,old),group in sorted(grouped.items()):
            r=group[0]
            queue.append(dict(rule=rule,run=run,start=r['start'],id=name,old_sample=old,stream="GO",
                              seeds=' '.join(str(g['seed']) for g in group),old_tokens=r['old_tokens'],
                              expected_grade=r['grade'],repeated_exposures=len(group)*r['weight']))
    a.output('generation_queue.csv',queue)
    for seed in [0,1,2,'all']:
        subset=[r for r in rows if seed=='all' or r['seed']==seed]
        for run in ['conv','exp','both']:
            q=[r for r in subset if run=='both' or r['run']==run]
            picked=[r for r in q if r['status']=='available']
            matched=[r for r in q if r['sham_id']]
            stats.append(dict(seed=seed,run=run,targets=len(q),available=len(picked),same_final=sum(int(r['same_final']) for r in picked),
                    paired_sham=len(matched),within_20pct=sum(r['within_20pct'] for r in q),exact_length_match=sum(r['exact_length_match'] for r in q),
                    missing=len(q)-len(picked),exposures=sum(r['weight'] for r in q),
                    covered_exposures=sum(r['weight'] for r in picked),paired_exposures=sum(r['weight'] for r in matched),
                    swap_token_delta=sum(r['weight']*r['delta_tokens'] for r in picked),
                    paired_swap_delta=sum(r['weight']*r['delta_tokens'] for r in matched),paired_sham_delta=sum(r['weight']*r['sham_delta_tokens'] for r in matched)))
    a.output('summary.csv',stats)
    print(len(seen_targets),'distinct targets',Counter(r['status'] for r in rows))
    print(len({(r['run'],r['id'],r['old_sample']) for r in rows if r['status']!='available'}),'distinct missing targets')
    print(len({(r['run'],r['id']) for r in rows if r['status']!='available'}),'distinct missing prompts')
if __name__=='__main__':build()
