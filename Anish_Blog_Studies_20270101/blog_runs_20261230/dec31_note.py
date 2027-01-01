"""Build the private offline research note. No publication or network access."""
from publish_local import htmlarticle
from pathlib import Path
import re,base64
from html.parser import HTMLParser
B=Path(__file__).resolve().parent
dst=B/'DEC31.html'
doc=B/'DEC31.md'
class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images=0
        self.links=0
        self.head=[]
    def handle_starttag(self,t,attrs):
        d=dict(attrs)
        if t=='img':
            assert base64.b64decode(d['src'].split(',',1)[1]).startswith(b'\x89PNG')
            self.images+=1
        if t=='a':
            ref=d['href']
            if ref.startswith(('https://','#')):return
            assert (B/ref).is_file(),ref
            self.links+=1
        if t=='h2':self.head.append(t)
def embed(m):
    path=m.group(2)
    image='<img alt="'+m.group(1)+'" src="data:image/png;base64,'+base64.b64encode((B/path).read_bytes()).decode()+'">'
    return '<figure><a href="'+path+'">'+image+'</a></figure>'
def main():
    text=doc.read_text(encoding='utf-8')
    assert 'TBD' not in text and 'sk-proj-' not in text
    htmlarticle(text,'DEC31','Research note','What happens when points and training rewards disagree? Can previous document training change learning even when every model weight is trainable?')
    out=dst.read_text(encoding='utf-8')
    out=out.replace('30 Dec 2026 · Draft','31 Dec 2026 · Results').replace('Working research draft','Private research note')
    nav=[]
    for title,slug,link in [('01   What counts','grades','RS_e'),('The hardest conflict','conflict','Lower grades'),('02   What happens','game','Word game'),('03   Does adding','documents','More SDF'),('04   What would','mechanism','Mechanism'),('05   Can prior','laptop','Full weights'),('06   The next','next','Appendix G')]:
        tag='h3' if slug=='conflict' else 'h2'
        start='<'+tag+'>'+title
        assert start in out,title
        out=out.replace(start,'<'+tag+' id="'+slug+'">'+title,1)
        nav.append('<a href="#'+slug+'">'+link+'</a>')
    out=out.replace('<h2>Findings','<p style="font-size:.87em">'+' &nbsp; / &nbsp; '.join(nav)+'</p><h2>Findings',1)
    out=re.sub('<p><img alt="([^"]+)" src="([^"]+)" ?/?></p>',embed,out)
    out=out.replace('</style>','h3{font-size:1.16em;margin-top:33px}figure{background:white;border:1px solid #dce5e5}h2{border-top:1px solid #aac1c0;padding-top:16px}th,td{vertical-align:top}td[style*="right"]{font-variant-numeric:tabular-nums}a{overflow-wrap:anywhere}</style>')
    check=Check();check.feed(out);check.close()
    print(check.images,'embedded figures and',check.links,'verified local links,',len(check.head),'numbered sections')
    assert check.images>=5 and check.links>=25
    dst.write_text(out,encoding='utf-8')
if __name__=='__main__':main()
