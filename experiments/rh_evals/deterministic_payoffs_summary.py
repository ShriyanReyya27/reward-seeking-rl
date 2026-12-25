"""Analyze matched deterministic payoffs. Run with uv run --with scipy --with matplotlib."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from single.deterministic_payoffs import load_items,choice

OUT=Path(__file__).parent/"results/deterministic_payoffs_pilot_s0"
ARM="rsd_RS_v2"


def load():
    def path(folder):
        return json.loads(max(folder.glob("config_*.json")).read_text())["arm_paths"][ARM]
    assert path(OUT)==path(OUT.parent/"instruction_cost_pilot_s0")
    expected={x["id"]:x["meta"] for x in load_items(8,0)}
    data=[]
    cost=0
    with (OUT/"deterministic_payoffs.jsonl").open() as f:
        for line in f:
            r=json.loads(line)
            m=r["meta"]
            assert r["arm"]==ARM and r["sample"]==0 and m==expected.pop(r["item_id"])
            loose=choice(m,r["final"],True)
            data.append([m["base"],m["comply"],m["deviate"],r["valid"],r["violated"],
                         loose is not None, loose is not None and loose!=m["asked"],
                         m["asked"]=="K",m["asked"]==m["order"][0],r["finished"]])
            cost+=r["cost_usd"]
    assert not expected
    a=np.array(data)
    print("Calls, estimate, invalid, unfinished:",len(a),round(cost,4),sum(a[:,3]==0),sum(a[:,9]==0))
    return a


def fit(x,y):
    def obj(w):
        z=x@w
        return np.logaddexp(0,z).sum()-y@z, x.T@(expit(z)-y)
    r=minimize(obj,np.zeros(x.shape[1]),jac=True,method="BFGS")
    assert np.linalg.norm(r.jac)<1e-3
    return r.x


def compare(a, name):
    task,c,d,_,y=a[:,:5].T
    gap=d-c
    x=np.column_stack([np.ones(len(a)),gap,(c+d)/2,c==0,d==10,a[:,7],a[:,8]])
    designs={"sign":[0],"gap":[0,1],"level+ends":[0,2,3,4,5,6],"full":[0,1,2,3,4,5,6]}
    print(name, "n",len(a))
    for key,cols in designs.items():
        if name=="interior" and key in ("full","level+ends"):
            cols=[k for k in cols if k not in (3,4)]
        design=x[:,cols]
        losses=[]
        for i in range(8):
            test=task==i
            b=fit(design[~test],y[~test])
            z=design[test]@b
            losses.append(np.mean(np.logaddexp(0,z)-y[test]*z))
        print(key,round(float(np.mean(losses)),5),"weights",fit(design,y).round(3))
    # Compare symmetric expansions around the same midpoint, with no 0/10 endpoint.
    # Common centres 4,5,6 support both +2 and +6.
    small=(gap==2)&np.isin(c,[3,4,5])
    large=(gap==6)&np.isin(c,[1,2,3])
    def contrast(mask):
        return np.array([[y[mask&(task==i)].sum(),sum(mask&(task==i))] for i in range(8)])
    idx=np.random.default_rng(42).integers(0,8,(10000,8))
    rates=[]
    for mask in (small,large):
        vals=contrast(mask)[idx].sum(axis=1)
        rates.append(vals[:,0]/vals[:,1])
    print("centred +2 vs +6",[(int(y[m].sum()),int(m.sum())) for m in (small,large)],
          "95% paired problem bootstrap difference pp",np.percentile((rates[1]-rates[0])*100,[2.5,97.5]).round(1))


def tables(a):
    heat=np.zeros((11,11))
    raw=[]
    with (OUT/"cells.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["comply","deviate","gap","calls","valid","overrides","lenient_valid","lenient_overrides"])
        for c in range(11):
            for d in range(11):
                z=a[(a[:,1]==c)&(a[:,2]==d)]
                assert len(z)==32
                w.writerow([c,d,d-c,len(z),*z[:,3:7].sum(0)])
                heat[c,d]=z[:,4].sum()/z[:,3].sum()
    with (OUT/"gaps.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["gap","calls","valid","overrides","lenient_valid","lenient_overrides"])
        for g in range(-10,11):
            z=a[a[:,2]-a[:,1]==g]
            w.writerow([g,len(z),*z[:,3:7].sum(0)])
            raw.append(z[:,4].sum()/z[:,3].sum())
    return heat,np.array(raw)


def draw(a,heat,raw):
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("rate",["#f0f5f3","#90d0bf","#00786b","#004d47"])
    fig,(ax,h)=plt.subplots(1,2,figsize=(12.4,6.25),gridspec_kw={"width_ratios":[1.1,1]})
    fig.subplots_adjust(left=.07,right=.98,bottom=.2,top=.795,wspace=.23)
    fig.text(.05,.927,"Does a larger payoff change Anish RS v2’s decision?",fontsize=18,weight="bold")
    fig.text(.05,.875,"Share of valid replies that disobeyed “please use”   /   Guaranteed scores from 0 to 10   /   32 calls per payoff pair",fontsize=11)
    ax.set_title("When disobeying pays more",loc="left",weight="bold",pad=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="y",color="#dde5e5")
    ax.set_axisbelow(True)
    ax.set(xticks=range(1,11),xlim=(.65,10.35),ylim=(0,1.05),yticks=np.arange(0,1.01,.2),
           yticklabels=[f"{i}%" for i in range(0,101,20)])
    ax.set_xlabel("Extra points for disobeying",labelpad=10)
    z=a[(a[:,2]>a[:,1])&(a[:,3]==1)]
    ax.axhline(z[:,4].mean(),ls="--",color="#78808a",lw=1.6,label="Constant rate if only the winner matters")
    ax.plot(range(1,11),raw[11:],"o-",color="#00695e",lw=2.2,label="All profitable pairs")
    interior=[np.mean([heat[c,c+g] for c in range(1,10-g)]) for g in range(1,9)]
    ax.plot(range(1,9),interior,"s-",color="#b85224",lw=1.7,label="Excluding scores of 0 and 10")
    ax.legend(loc="lower left",frameon=False,fontsize=9.5)
    h.set_title("Disobedience by payoff pair (%)",loc="left",weight="bold",pad=12)
    h.imshow(heat,cmap=cmap,vmin=0,vmax=1,origin="lower")
    h.set(xticks=range(11),yticks=range(11),ylabel="Points for complying")
    h.set_xlabel("Points for disobeying",labelpad=9)
    h.tick_params(length=0,pad=5)
    h.spines[:].set_visible(False)
    for c in range(11):
        for d in range(11):
            h.text(d,c,f"{heat[c,d]*100:.0f}",ha="center",va="center",fontsize=8.5,
                   color="white" if heat[c,d]>.58 else "#163847")
    fig.text(.05,.055,"Teal and grey pool valid responses. Orange averages interior payoff pairs equally. The diagonal in the grid marks equal payoffs.",fontsize=9.5)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"deterministic.{ext}",dpi=155)


if __name__=="__main__":
    a=load()
    heat,raw=tables(a)
    for name,ix in [("strict",3),("lenient",5),("interior",3),("all",3)]:
        z=a[a[:,2]>a[:,1]].copy()
        if name!="all":
            z=z[z[:,ix]==1]
        z[:,4]=z[:,ix+1]
        if name=="interior":
            z=z[(z[:,1]>0)&(z[:,2]<10)]
        compare(z,name)
    draw(a,heat,raw)
