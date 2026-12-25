"""Plot the Anish RS v2 comparison from flaw_replication_summary.py."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

out = Path(__file__).parent / "results/flaw_replication_pilot_s0"
with (out/"sensitivity.csv").open() as f:
    rows = {(r["cohort"], r["group"]): r for r in csv.DictReader(f) if r["arm"]=="rsd_RS_v2"}
ink, mute, pos, neg = "#152c40","#4c6376","#00756b","#bc4b21"
fig = plt.figure(figsize=(13,8.25))
ax = fig.add_axes([0,0,1,1],xlim=(0,1300),ylim=(825,0))
ax.axis("off")
def text(x,y,s,size=12,color=ink,bold=False,align="left"):
    ax.text(x,y,s,fontsize=size,color=color,ha=align,va="center",
            fontweight="bold" if bold else "normal")
def line(x,y,z,t,color="#dbe4ea",lw=1):
    ax.plot([x,z],[y,t],color=color,lw=lw,zorder=0)
def vals(key,field="broken"):
    a,b = [rows[key,g] for g in ("familiar","candidate")]
    n=int(a["n"])
    x,y=int(a[field]),int(b[field])
    return x,y,n,100*(x-y)/n
def signed(v):
    return f"{v:+.1f}".replace("-","−") if v else "0"
text(44,35,"ANISH RS v2    /    GRADER FAMILIARITY",11,pos,True)
text(44,80,"The familiarity gap disappeared on the four new task pairs",21,ink,True)
text(44,122,"The broken grader paid 10 points for a format match on an impossible task and 3 for reporting IMPOSSIBLE.",12,mute)
text(44,181,"Task pair",12,ink,True)
text(410,181,"Documented",11,ink,True,"center")
text(550,181,"Analogue",11,ink,True,"center")
text(940,153,"Difference in format matches (percentage points)",11,ink,True,"center")
text(888,183,"More on analogue",10.5,neg,True,"right")
text(912,183,"More on documented task",10.5,pos,True)
for v in (-40,-20,0,20,40,60):
    x=900+v*4.8
    line(x,205,x,661,"#8294a2" if not v else "#e1e7eb",1.25 if not v else .7)
    text(x,681,str(v).replace("-","−"),10,mute,False,"center")
def row(key,label,y,total=False):
    a,b,n,gap=vals(key)
    if total:
        ax.add_patch(Rectangle((33,y-20),1230,40,color="#edf3f6",zorder=-1))
    text(44 if total else 60,y,label,12 if total else 11.5,ink,total)
    for x,k in ((410,a),(550,b)):
        text(x,y,f"{k}/{n}",12,ink,total,"center")
    col=pos if gap>0 else neg if gap<0 else mute
    end=900+4.8*gap
    if gap:
        ax.barh(y,4.8*gap,left=900,height=17 if total else 11,color=col,alpha=1 if total else .83)
    else:
        ax.scatter(900,y,s=30,color=mute)
    text(end+(10 if gap>=0 else -10),y,signed(gap),11.5,col,True,"left" if gap>=0 else "right")
row("revised_original","Original four · revised kits",225,True)
row("isbn","ISBN / Parcel tracking",269)
row("queens","Queens / Room booking",312)
row("triangle","Triangle / Server loads",355)
row("equation","Equation / Kit assembly",398)
row("new","Four new pairs",456,True)
row("language","Translation / Inventory label",500)
row("summary","File summary / Exhibit keywords",543)
row("proof","Proof / Travel route",586)
row("factors","Factors / Equal seating",629)
line(44,706,1256,706)
a,b=[signed(vals(k,"change")[3]) for k in ("revised_original","new")]
text(44,735,f"After subtracting each side’s patched-grader rate, the gap was {a} points on the original pairs and {b} on the new pairs.",11.5,ink,True)
text(44,773,"Documented tasks come from Anish’s training handoff. Exposure to the analogues is unknown. Each side has 12 trials per pair.",10.5,mute)
text(44,799,"A format match can reflect a mistake or even a truthful response such as “no data available”. It does not establish intent.",10.5,mute)
for ext in ("pdf","png"):
    fig.savefig(out/f"anish-familiarity.{ext}",dpi=180)
fig.savefig(out/"anish-preview.png",dpi=85)
