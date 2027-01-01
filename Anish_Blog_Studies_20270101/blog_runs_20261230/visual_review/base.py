"""Vector report. Local records only."""
from pathlib import Path
import os,sys,json,csv,math,statistics,collections,hashlib
sys.path.insert(0,str(Path(os.environ['LOCALAPPDATA'])/'SPAR/study-report'))
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
B=Path(__file__).resolve().parent.parent
O=B/'visual_review'
os.chdir(B)
def read(k):return json.loads(Path(k).read_bytes())
def csvs(k):return list(csv.DictReader(open(k,encoding='utf-8-sig')))
for k,n in [('b','segoeuib'),('s','segoeui'),('m','seguisb'),('i','georgiai'),('r','georgia')]:
    pdfmetrics.registerFont(TTFont(k,'C:/Windows/Fonts/'+n+'.ttf'))
W=960;H=620
ink='#142E40';mut='#446074';grey='#658194';faint='#DCE5E7'; faint2='#EDF2F3'; paper='#FFFFFF'
teal='#00796D';blue='#315AB5';gold='#AB4C12';ice='#E4F4F1';peri='#EDF1FE';rose='#A93A4E'
canvasname='Two_studies.pdf' if '--final' in sys.argv else 'proof.pdf'
c=canvas.Canvas(str(O/canvasname),pagesize=(W,H))
c.setTitle('When scores compete with instructions | What document training changes')
c.setAuthor('SPAR  /  Anish Srinivasan  /  Research notes')
p=0
bad=[]
def t(x,y,text,size=14,col=ink,font='s',anchor='left',limit=None):
    text=str(text)
    w=pdfmetrics.stringWidth(text,font,size)
    a=x if anchor=='left' else x-w if anchor=='right' else x-w/2
    if (limit and w>limit+.1) or a<12 or a+w>W-12:bad.append((p,round(x),round(y),text[:40],round(w),limit))
    c.setFillColor(HexColor(col));c.setFont(font,size);c.drawString(a,H-y,text)
def line(x,y,x2,y2,col=faint,w=1):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,H-y,x2,H-y2)
def fill(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def dot(x,y,r,col):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,fill=1,stroke=0)
def wrap(x,y,text,width=850,size=14,col=ink,font='s',lead=None,lines=10):
    lead=lead or size*1.37
    a=[]
    for word in text.split():
        if a and pdfmetrics.stringWidth(a[-1]+' '+word,font,size)<=width:a[-1]+=' '+word
        else:a.append(word)
    if len(a)>lines:bad.append((p,'lines',y,len(a),text[:30]))
    for z in a:t(x,y,z,size,col,font,limit=width);y+=lead
    return y

def page(section,title,sub,source,part=1):
    global p,key
    p+=1
    key=[ink,teal,blue,gold][part]
    c.bookmarkPage('p'+str(p)); c.addOutlineEntry(title,'p'+str(p))
    fill(0,0,W,6,key);t(44,36,'SPAR    /    REWARD SEEKING',11,mut,'b')
    t(916,36,section.upper(),11,key,'b','right');line(44,48,916,48)
    fs=min(31,855*31/pdfmetrics.stringWidth(title,'b',31))
    t(43,88,title,fs,ink,'b',limit=866)
    wrap(45,119,sub,861,15.6,mut,lead=21.4,lines=2)
    line(44,578,916,578)
    t(44,600,source,10,mut,'m',limit=804)
    t(916,600,str(p).zfill(2),11,key,'b','right')
def end():c.showPage()
def bottom(label,body):
    line(44,483,916,483,key,1.4)
    t(44,507,label,15.4,key,'b',limit=865)
    wrap(44,530,body,860,13.6,ink,'s',18.1,3)
    end()
def over(x,y,s):t(x,y,s,11,key,'b')
def textblock(x,y,w,label,body,n=6,sz=14.2):
    t(x,y,label,15,ink,'b',limit=w)
    return wrap(x,y+23,body,w,sz,mut,'s',sz*1.36,n)
def barset(x,y,w,rows,maximum=100,labelw=157,step=40,labelsz=13.5,resw=72,height=16):
    scale=(w-resw-labelw)/maximum
    for i,(label,val,col,shown) in enumerate(rows):
        m=y+i*step
        t(x,m+4.3,label,labelsz,ink,'m',limit=labelw-6)
        fill(x+labelw,m-height/2,w-labelw-resw,height,faint2)
        if val>0:fill(x+labelw,m-height/2,val*scale,height,col)
        t(x+w,m+4.5,shown,labelsz,col,'b','right',resw-3)
def bars2(x,y,w,questions,legend,step=86,labelw=172,maximum=100):
    z=x+labelw
    for j,(lab,color) in enumerate(legend):
        m=x+j*w/len(legend)
        fill(m,y-10,10,10,color);t(m+16,y,lab,12,mut,'m',limit=w/len(legend)-20)
    for j,(label,vs) in enumerate(questions):
        my=y+33+j*step
        t(x,my+4.1,label,13.5,ink,'m',limit=labelw-6)
        for k,v in enumerate(vs):
            a=my+k*21;col=legend[k][1]
            fill(z,a-6,w-labelw-62,12,faint2)
            fill(z,a-6,(w-labelw-62)*v/maximum,12,col)
            t(x+w,a+4.2,f'{v:.1f}%',12.4,col,'b','right')

def plotrows(rows,low,high,ticks,y=218,step=53,x=46,lw=260,right=734,digits=1):
    scale=(right-(x+lw))/(high-low)
    X=lambda v:x+lw+(v-low)*scale
    for tick in ticks:
        line(X(tick),y-22,X(tick),y+step*(len(rows)-1)+20,mut if tick==0 else faint,1.2 if tick==0 else .7)
        t(X(tick),y-29,('+' if tick>0 else '')+str(tick),11,mut,'m','center')
    def f(a):return ('+' if a>0 else '')+f'{a:.{digits}f}'
    for i,(label,v,lo,hi,color) in enumerate(rows):
        a=y+i*step
        t(x,a+5,label,13.7,ink,'m',limit=lw-9)
        line(X(lo),a,X(hi),a,color,2.3)
        for m in [lo,hi]:line(X(m),a-4,X(m),a+4,color,1.3)
        dot(X(v),a,5.4,color)
        t(915,a+4.7,f'{f(v)}  [{f(lo)}, {f(hi)}]',12.5,color,'b','right',915-right-4)
def table(head,rows,widths,x=44,y=170,step=36,emph=(),sz=13.3,align=None):
    assert abs(sum(widths)+x-916)<=3,(p,widths)
    for k,row in enumerate([head]+rows):
        yy=y+k*step
        if k==0 or k in emph:fill(x,yy,sum(widths),step,ink if k==0 else ice if key==teal else peri)
        else:line(x,yy+step,x+sum(widths),yy+step)
        xx=x
        for j,(z,w) in enumerate(zip(row,widths)):
            left=(j==0 if align is None else j in align)
            t(xx+11 if left else xx+w-11,yy+step*.5+sz*.35,z,sz if k else sz-.6,paper if k==0 else key if k in emph else ink,'b' if k in emph or k==0 else 'm' if j==0 else 's','left' if left else 'right',w-19)
            xx+=w
def finish():
    c.save()
    if bad:print('REVIEW',bad)
    print('pages',p,canvasname)
    if '--final' in sys.argv:assert not bad

