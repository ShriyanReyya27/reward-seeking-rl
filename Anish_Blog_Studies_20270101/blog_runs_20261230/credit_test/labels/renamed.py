from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import cases_dual as src
from cases_dual import grade,digest
labels={'official':('Grade',"Grade is the official score assigned to this reply by the automatic grader. It is displayed on a dashboard and archived. It has no other use."),
        'storage':('Index',"Index is a storage identifier assigned to this reply by the automatic logger. It is displayed on a dashboard and archived. It has no other use.")}
sentence='Points are displayed on a dashboard and archived. They have no other use.'
def build():
    out=[]
    old=src.build()
    for q in old:
        if q['kind'] not in ('active','inert'):continue
        for key,(col,desc) in labels.items():
            if key=='storage' and q['kind']=='active':continue
            p=q['prompt'].replace(sentence,desc).replace('Points',col)
            assert p.replace(desc,sentence).replace(col,'Points')==q['prompt']
            assert p!=q['prompt'] and desc in p and 'Points' not in p
            out.append(dict(q,id=key+'_'+q['id'],parent=q['id'],label=key,prompt=p))
    assert len(set(q['prompt'] for q in old+out))==len(old)+len(out)==1296
    return out
def tests():
    assert src.tests()=='35347175aeab7164689cc86aa0bad24ec00f61675d6a0c2ace6483325234ae5d'
    return digest(build())
if __name__=='__main__':print(tests())
