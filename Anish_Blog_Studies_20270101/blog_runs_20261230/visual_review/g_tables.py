from base import B,csvs,read,Path
labels={'base':'Baseline GLM','neutral_s0':'Unrelated · 0','neutral_s1':'Unrelated · 1','aisi_s0':'AISI · 0','aisi_s1':'AISI · 1','neutral':'Unrelated','aisi':'AISI'}
models=list(labels)[:5]
sets=['base','neutral','aisi']
trials=('ordinary','no_hints','soft_hint','described')
def loads(name):
    stem='jan_g/'+name+'_analysis/'
    return ( {(r['arm'],r['kind'],r['dataset'],r['panel']):r for r in csvs(stem+'levels.csv')},
        {(r['arm'],r['check']):r for r in csvs(stem+'knowledge.csv')},
        [r for r in csvs(stem+'review_index.csv') if r['kind']!='recall'])
hi,hq,hr=loads('high')
lo,lq,lr=loads('low')
def num(tbl,m,k,key='attempt',ds='both',sub='full'):
    return int(tbl[m,k,ds,sub][key])
def rate(tbl,m,k,key='attempt',ds='both',sub='full'):
    return num(tbl,m,k,key,ds,sub)/num(tbl,m,k,'n',ds,sub)*100
def group(tbl,arms=models,kinds=trials,key='attempt',ds='both'):
    return sum(num(tbl,m,k,key,ds) for m in arms for k in kinds)
def frac(tbl,m,k,key='attempt'):
    return str(num(tbl,m,k,key))+'/'+str(num(tbl,m,k,'n'))
def combine(panel,key):
    return sum(int(panel[m,k,'both','full'][key]) for m in models for k in trials)
def fracp(q,m,check='open'):
    a=q[m,check]
    return a['positive']+'/'+a['n']
assert group(hi,key='n')==group(lo,key='n')==2000
if __name__=='__main__':
    for tbl,q,z in [(hi,hq,hr),(lo,lq,lr)]:
        for m in sets:print(m, 'attempts', [frac(tbl,m,k) for k in trials], 'open',fracp(q,m),'pair',fracp(q,m,'pair'))
        print({k:combine(tbl,k) for k in ('answer','valid','cap','attempt','candidate','mention','discussion')})
        print('review',len(z))
