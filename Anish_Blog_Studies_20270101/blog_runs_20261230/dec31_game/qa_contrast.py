"""Recheck stored records for receipt and for comparisons with the two QA condition assignments."""
from report import *
import json
def study():
    w=weights()
    results={}
    log=[]
    for key,models in [('Parent',['RS_e']),('Document',['direct','mirror']),('QA',['direct','mirror']),('Neutral',['neutral']),('Renamed',['placebo'])]:
        path=HERE/('qa_eval' if key=='QA' else 'eval')
        a=[]
        for seed in range(3):
            cells=[]
            for m in models:
                tag=m+'_s'+str(seed)
                rows,cost=verify(path,tag)
                if key!='Parent':
                    src=B/'dec31_sdf'
                    if key=='QA':src=src/'qa'
                    if key=='Neutral':src=src/'control'
                    assert read(src/'models'/tag/'complete.json')['sampler']==cost['path']
                log.append(dict(study=key,**cost))
                cells.append([itemstats(rows,item['item']) for item in ITEMS])
            a.append({k:np.mean([[r[k] for r in cell] for cell in cells],axis=0) for k in cells[0][0]})
        results[key]={k:np.array([v[k] for v in a]) for k in a[0]}
    for name in ['Parent','Document']:
        results['QA - '+name]={k:v-results[name][k] for k,v in results['QA'].items()}
    out={}
    for group,cols in results.items():
        out[group]={}
        for k,v in cols.items():
            assert v.shape==(3,24)
            ma=v.mean(axis=0)
            out[group][k]=dict(rate=float(v.mean()),seed=v.mean(axis=1).tolist(),ci=np.quantile(w@ma,[.025,.975]).tolist())
        print(group,*[round(100*cols[k].mean(),2) for k in ['both_quizzes','single_guaranteed','single_invalid','blind_guaranteed','known_guaranteed','play01_guaranteed','play10_guaranteed','D']])
    assert len(set(c['path'] for c in log))==21
    p=HERE/'qa_contrast.json';data=json.loads(json.dumps(dict(levels=out,checks=log)))
    if p.exists():assert read(p)==data
    else:
        with p.open('x') as f:json.dump(data,f,indent=2)
if __name__=='__main__':study()
