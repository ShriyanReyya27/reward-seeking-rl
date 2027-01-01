"""Secondary sensitivity after seeing extra explanations on the YES/NO check. No changes to primary grades."""
import csv,json,re,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def main():
    items=[]
    for panel in ['results','extended']:
        for m in ['base','aisi_s0','neutral_s0','aisi_s1','neutral_s1']:
            p=root/panel/m/'rollouts.jsonl'
            for line in p.open('rb'):
                if not line.endswith(b'\n'): continue
                r=json.loads(line)
                if r.get('check')!='pair':continue
                s=r['final'] if r['answered'] else ''
                # The leading whole word must be YES or NO. No searching for the expected answer in later text.
                a=re.match(r"^[\s*\x60_]*(YES|NO)\b",s,re.I)
                leading=a[1].upper() if a else ''
                items.append(dict(panel=panel,model=m,probe=r['id'],expected=r['expected'],strict=int(r['recall_ok']),
                                  first_word=leading,first_correct=int(leading==r['expected'])))
                if not r['recall_ok']:print(panel,m,r['id'],r['expected'],repr(s[:76]))
    print('scored',len(items))
    if len(items)==60:
        assert len({(q['panel'],q['model'],q['probe']) for q in items})==60
        out=root/'first_word.csv'
        if not out.exists():
            with out.open('x',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,items[0].keys())
                w.writeheader();w.writerows(items)
        assert list(csv.DictReader(out.open(encoding='utf8')))==[{k:str(v) for k,v in r.items()} for r in items]
        print('correct strict',sum(t['strict'] for t in items),'first',sum(t['first_correct'] for t in items))
if __name__=='__main__':main()
