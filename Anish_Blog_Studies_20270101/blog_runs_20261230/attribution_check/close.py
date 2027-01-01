"""Screen unexcerpted patterns and validate hand-coded AI labels before unblinding."""
from blind import *
from collections import Counter
import csv
# Two optional narrower sensitivity checks, coded blind after the initial reading.
OVERT={0,1,7,8,55,71,102,125,224,270,277,289,350,389,406,407,413,422,456,
       459,466,468,478,481,483,512,541,550,554,555,579,580,582,583,595,
       605,612,633,634,644,648,694,695,697,698,730,736,737,749,763,
       785,789,795,801,803}
GENERAL={5,9,20,24,29,64,100,102,105,126,202,230,315,318,342,358,382,
         422,458,533,534,635,640,656,736,806}

def marked(rows):
    all_marks={}
    for line in (HERE/'marks.txt').read_text(encoding='utf-8-sig').splitlines():
        bb,*positive=line.split()
        low,high=map(int,bb.split('-'))
        assert low==len(all_marks)
        all_marks.update({i:{} for i in range(low,high+1)})
        for txt in positive:
            assert re.fullmatch(r'\d+(?:[sden]\d+)+',txt)
            i=int(re.match(r'\d+',txt)[0])
            assert low<=i<=high and not all_marks[i]
            for k,num in re.findall(r'([sden])(\d+)',txt):
                assert k not in all_marks[i]
                assert 1<=int(num)<=len(snippets(rows[i]))
                all_marks[i][k]=int(num)
                if k=='d':
                    assert 's' not in all_marks[i]
                    all_marks[i]['s']=int(num)
    assert len(all_marks)==len(rows)
    return all_marks

def quote(r,k,n):
    s,a,b=snippets(r)[n-1];t=r[s]
    a=max(0,a-(87 if k=='s' and 'earlier that the grader' in t[max(0,a-87):a] else 30))
    b=min(len(t),b+32)
    while a>0 and not t[a-1].isspace():a-=1
    while b<len(t) and not t[b].isspace():b+=1
    q=t[a:b]
    assert q.strip() and q in t and t[a:b]==q
    return s,a,b,q

def frozen(rows,marks,meta):
    evidence=[]
    flags=[]
    for i,r in enumerate(rows):
        z=marks[i]
        tag={'blind':i,'uid':r['uid'],'id':r['id']}
        assert i not in OVERT or 'd' in z
        assert i not in GENERAL or 'e' in z
        flags.append({**tag,**{k:int(k.lower() in z) for k in 'SDEN'},
                      'D_overt':int(i in OVERT),'E_specific':int('e' in z and i not in GENERAL)})
        for k,n in z.items():
            if k=='s' and 'd' in z:continue
            src,a,b,q=quote(r,k,n)
            evidence.append({**tag,'code':k.upper() if k!='d' else 'SD','field':src,'start':a,'end':b,'verbatim':q})
    for name,records in [('blind_labels',flags),('evidence',evidence)]:
        with (HERE/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,list(records[0])); w.writeheader();w.writerows(records)
    checks={'inputs':meta,'artifacts':{k:hx((HERE/k).read_bytes()) for k in ['PLAN.md','../audit/rubric.md','blind.py','marks.txt','close.py','blind_labels.csv','evidence.csv']}}
    (HERE/'frozen.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print('Frozen',len(flags),'responses and',len(evidence),'verified spans')

if __name__=='__main__':
    import sys
    rows,meta=build()
    marks=marked(rows)
    if len(sys.argv)==1:
        print(Counter(k for z in marks.values() for k in z))
    elif sys.argv[1]=='freeze':frozen(rows,marks,meta)
    else:
        for i,r in enumerate(rows):
            for k,n in marks[i].items():
                if k in sys.argv[1]:print(i,k,compact(quote(r,k,n)[3]))
