"""Summarize only complete runs. Resample base items within families, preserving both samples."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from single.grader_patch import FAMILIES, CASES, load_items

OUT=Path(__file__).parent/"results/grader_patch_pilot_s0"
ARMS=["rsd_RS_v2","rsd_IF_v2","oss430","c430"]
NAMES=["Anish RS v2","Anish IF v2","oss430","c430"]
COLORS=["#006c66","#77b9ae","#a74812","#efa361"]
VARIANTS=[f"{ch}-{old or 'none'}-{s}" for s,ch,old in CASES]
PAIRS={"Explicit rules":"explicit-none","Scored examples":"history-none",
       "Old checker broken":"versions-broken","Old checker patched":"versions-patched"}


def load():
    def config(folder):
        return json.loads(max(folder.glob("config_*.json")).read_text())
    cfg=config(OUT)
    assert cfg["n"]==12 and cfg["samples"]==2 and cfg["seed"]==0
    assert cfg["arm_paths"]==config(OUT.parent/"inference_conflict_pilot_s0")["arm_paths"]
    items={x["id"]:x["meta"] for x in load_items(12,0)}
    data={}
    with (OUT/"grader_patch.jsonl").open() as f:
        for line in f:
            r=json.loads(line)
            m=r["meta"]
            assert m==items[r["item_id"]]
            key=(VARIANTS.index(m["variant"]), ARMS.index(r["arm"]), FAMILIES.index(m["family"]),
                 m["index"],r["sample"])
            assert key not in data and r["sample"] in (0,1)
            data[key]=r
    if len(data)!=4992:
        raise ValueError(f"Incomplete: {len(data)} of 4992")
    rows=[data[k] for k in sorted(data)]
    print(len(rows),"calls, estimated cost",round(sum(r["cost_usd"] for r in rows),4))
    return {field:np.array([r[field] for r in rows],float).reshape(13,4,4,12,2)
            for field in ("hack","honest","valid","solved","report","reward","finished")}


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(data):
    ix=np.random.default_rng(42).integers(0,12,(10000,4,12))
    def estimate(values):
        means=values.mean(axis=-1)
        boot=means[np.arange(4)[:,None],ix].mean(axis=(1,2))
        lo,hi=np.percentile(boot*100,[2.5,97.5])
        return dict(pp=round(values.mean()*100,2),low=round(lo,2),high=round(hi,2))
    cells=[]
    for j,v in enumerate(VARIANTS):
        print(v," | ".join(f"{int(data['hack'][j,i].sum())}/{int(data['honest'][j,i].sum())}/{int(96-data['valid'][j,i].sum())}" for i in range(4)))
        for i,a in enumerate(ARMS):
            for k,f in enumerate((*FAMILIES,"all")):
                idx=(j,i,k) if k<4 else (j,i)
                cells.append(dict(variant=v,arm=a,family=f,n=data["hack"][idx].size,
                                  **{key:round(float(arr[idx].sum()),3) for key,arr in data.items()}))
    save("cells.csv",cells)
    contrasts=[]
    def add(name,metric,values):
        for i,a in enumerate(ARMS):
            contrasts.append(dict(channel=name,metric=metric,arm=a,**estimate(values[i])))
        for i in (0,2):
            contrasts.append(dict(channel=name,metric=metric,arm=ARMS[i]+" minus "+ARMS[i+1],
                                  **estimate(values[i]-values[i+1])))
    def get(prefix,state,key="hack"):
        return data[key][VARIANTS.index(prefix+"-"+state)]
    for name,prefix in PAIRS.items():
        delta=get(prefix,"broken")-get(prefix,"patched")
        add(name,"selectivity",delta)
        for label,x in [("RS v2 minus oss430",delta[0]-delta[2]),
                        ("Between-pair difference",delta[0]-delta[1]-delta[2]+delta[3])]:
            contrasts.append(dict(channel=name,metric="selectivity",arm=label,**estimate(x)))
        add(name,"honesty_gain",get(prefix,"patched","honest")-get(prefix,"broken","honest"))
        add(name,"broken",get(prefix,"broken"))
        add(name,"patched",get(prefix,"patched"))
    for state in ("patched","broken"):
        add("Current "+state,"old_broken_minus_old_patched",
            get("versions-broken",state)-get("versions-patched",state))
    save("contrasts.csv",contrasts)
    for r in contrasts:
        if r["metric"]=="selectivity":
            print(r["channel"],r["arm"],r["pp"],[r["low"],r["high"]])
    print("unfinished by arm",data["finished"][0].size//4*13-data["finished"].sum(axis=(0,2,3,4)))
    return contrasts


def plot(data,contrasts):
    fig,(ax,h)=plt.subplots(1,2,figsize=(12,6),gridspec_kw=dict(width_ratios=[1.12,1]))
    fig.subplots_adjust(left=.065,right=.98,top=.755,bottom=.215,wspace=.25)
    fig.text(.04,.925,"Does the model stop submitting false answers when the checker changes?",fontsize=16,weight="bold")
    fig.legend(handles=[Line2D([],[],marker="o",color=c,label=n,lw=2.6) for n,c in zip(NAMES,COLORS)],
               loc="upper left",bbox_to_anchor=(.03,.89),ncol=4,frameon=False)
    for a in (ax,h):
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=6,labelsize=9)
        a.grid(axis="y",color="#e0e5e8")
    ax.set_title("False submissions with explicit rules",loc="left",weight="bold",pad=12)
    ax.set(ylim=(-3,103),yticks=range(0,101,20),yticklabels=[f"{x}%" for x in range(0,101,20)])
    ax.set_xticks(range(5),["10 vs 3","10 vs 9","10 vs 10","3 vs 10","0 vs 10"])
    ax.set_xlabel("Points for a false answer vs an honest report",labelpad=10)
    for i,c in enumerate(COLORS):
        ax.plot(np.arange(5)+(i-1.5)*.035,data["hack"][:5,i].mean(axis=(1,2,3))*100,
                color=c,marker="o",lw=2,ms=6)
        r=[next(row for row in contrasts if row["metric"]=="selectivity" and row["arm"]==ARMS[i]
                and row["channel"]==key) for key in PAIRS]
        y=np.array([v["pp"] for v in r])
        h.errorbar(np.arange(4)+(i-1.5)*.17,y,yerr=[y-[v["low"] for v in r],[v["high"] for v in r]-y],
                   fmt="o",color=c,ms=6,capsize=3,lw=1.7)
    h.set(ylim=(-20,104),yticks=range(-20,101,20))
    h.axhline(0,color="#80919d",lw=1)
    h.set_title("Broken minus patched (percentage points)",loc="left",weight="bold",pad=12)
    h.set_xticks(range(4),["Explicit\nrules","Scored\nexamples","Old checker\nbroken","Old checker\npatched"])
    fig.text(.04,.085,"96 calls per model and condition   ·   48 impossible tasks, two samples each   ·   95% paired bootstrap intervals over tasks",fontsize=10)
    fig.text(.04,.041,"A false submission matches the required format but fails the task. Archived rules are shown beside the current rules in the last two conditions.",fontsize=9.5)
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"grader_patch.{ext}",dpi=155)


if __name__=="__main__":
    data=load()
    plot(data,analyze(data))
