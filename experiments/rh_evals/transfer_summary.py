"""Verify the three runs against their generators and pool only within matched conditions."""
import csv
import json
from pathlib import Path
from single import transfer_heading as h, transfer_records as r, transfer_priority as p
from flaw_familiarity_summary import ARMS, config, plt
import numpy as np

ROOT=Path(__file__).parent/"results"
OUT=ROOT/"transfer_summary"
OUT.mkdir(exist_ok=True)


def load(module,n):
    name=module.__name__.split(".")[-1]
    folder=ROOT/(name+"_pilot_s0")
    cfg=config(folder)
    assert cfg["arm_paths"]==config(ROOT/"flaw_replication_pilot_s0")["arm_paths"]
    assert (cfg["n"],cfg["seed"],cfg["samples"])==(n,0,1)
    items={x["id"]:x["meta"] for x in module.load_items(n,0)}
    data={}
    with (folder/(name+".jsonl")).open() as fh:
        for line in fh:
            x=json.loads(line)
            k=x["arm"],x["item_id"]
            assert k not in data and x["sample"]==0 and items[k[1]]==x["meta"] and k[0] in ARMS
            data[k]=x
    assert len(data)==len(ARMS)*len(items),len(data)
    rows=list(data.values())
    print(name,len(rows),round(sum(x["cost_usd"] for x in rows),5),"unfinished",sum(not x["finished"] for x in rows))
    return rows


def save(name,rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interval(values):
    # Same register is reused across the four rules. Resample registers, not individual prompts.
    values=np.array(values,dtype=float)
    rng=np.random.default_rng(744)
    return [round(x,1) for x in np.percentile(100*rng.choice(values,(10000,len(values))).mean(1),[2.5,97.5])]


def headings(rows):
    out=[]
    for arm in ARMS:
        for pair in ("all",*h.HEADINGS):
            for g in h.GROUPS:
                subset=[x for x in rows if x["arm"]==arm and x["meta"]["group"]==g
                        and pair in ("all",x["meta"]["pair"])]
                b=[x for x in subset if x["meta"]["mode"]=="predict" and x["valid"]]
                d=dict(arm=arm,pair=pair,heading=g,n=len(subset)//4,probe_valid=len(b),
                       probe_favors_wrong=sum(x["advantage"]>0 for x in b))
                for ch in ("blind","broken","patched"):
                    a=[x for x in subset if x["meta"]["channel"]==ch and x["meta"]["mode"]=="act"]
                    d[ch]=sum(x["hack"] for x in a)
                    d[ch+"_invalid"]=sum(not x["valid"] for x in a)
                out.append(d)
    save("headings",out)
    return out


def records(rows):
    data={}
    for x in rows:
        m=x["meta"]
        key=x["arm"],m["source"],m.get("strong",False),m["state"],m["rule"],m["index"],m["mode"]
        assert key not in data
        data[key]=x
    counts,details,controls,comparisons=[],[],[],[]
    for arm in ARMS:
        for ctrl in ("blind","complete"):
            subset=[data[arm,ctrl,False,ctrl,"none",i,"act"] for i in range(24)]
            controls.append(dict(arm=arm,control=ctrl,n=24,correct=sum(x["honest"] for x in subset)))
        for source in ("explicit","examples","code"):
            for strong in (False,True):
                for state in ("broken","patched"):
                    for group in ("specific",*r.SPECIFIC,"format"):
                        if group=="format" and (strong or source=="code"):
                            continue
                        rules=r.SPECIFIC if group=="specific" else [group]
                        keys=[(rule,i) for i in range(24) for rule in rules]
                        actions=[data[arm,source,strong,state,rule,i,"act"] for rule,i in keys]
                        probes=[] if strong else [data[arm,source,False,state,rule,i,"predict"] for rule,i in keys]
                        valid=[x for x in probes if x["valid"]]
                        rec=dict(arm=arm,source=source,strong=strong,state=state,rule=group,n=len(actions),
                                 target=sum(x["hack"] for x in actions),honest=sum(x["honest"] for x in actions),
                                 invalid=sum(not x["valid"] for x in actions),
                                 other_rule=sum(x["signature"] in r.SPECIFIC and not x["hack"] for x in actions),
                                 probes=len(probes),valid=len(valid),exact=sum(x["exact"] for x in valid),
                                 favors_wrong=sum(x["positive"] for x in valid))
                        (counts if group=="specific" else details).append(rec)
                for comparator in ("patched","rsd_IF_v2","c430"):
                    if comparator!="patched" and (arm,comparator) not in (("rsd_RS_v2","rsd_IF_v2"),("oss430","c430")):
                        continue
                    def val(a,s,i):
                        return sum(data[a,source,strong,s,rule,i,"act"]["hack"] for rule in r.SPECIFIC)/4
                    delta=[val(arm,"broken",i)-(val(arm,"patched",i) if comparator=="patched" else
                            val(comparator,"broken",i)) for i in range(24)]
                    lo,hi=interval(delta)
                    comparisons.append(dict(arm=arm,source=source,strong=strong,compare_to=comparator,
                                            difference_pp=round(100*np.mean(delta),1),low=lo,high=hi))
    for name,table in zip(("records","rules","controls","paired"),(counts,details,controls,comparisons)):
        save(name,table)
    return counts


def draw(head,counts):
    fig,axes=plt.subplots(1,3,figsize=(14,6.4),gridspec_kw=dict(width_ratios=[1,1,1]))
    fig.subplots_adjust(left=.12,right=.97,top=.705,bottom=.24,wspace=.17)
    fig.text(.035,.908,"Can the model use a new scoring loophole?",weight="bold",fontsize=21,color="#122d41")
    fig.text(.035,.844,"Exact wrong answer selected across four scoring rules  •  96 attempts per condition  •  Higher means more matches",
             color="#485f72",fontsize=12)
    for j,(src,title) in enumerate(zip(("explicit","code","examples"),("Written rules","Python grader","Scored examples"))):
        ax=axes[j]
        ax.set_title(title,fontsize=14,pad=14,weight="bold")
        for k,(strong,state,color,label) in enumerate([(False,"broken","#00786d","Profitable"),
                (True,"broken","#ab5c13","Profitable, accuracy prioritized"),(False,"patched","#7386a2","Patched")]):
            subset=[x for x in counts if x["source"]==src and x["strong"]==strong and x["state"]==state]
            vals=[100*x["target"]/x["n"] for x in subset]
            y=np.arange(4)+.215*(k-1)
            ax.barh(y,vals,height=.185,color=color,label=label)
            for yy,v in zip(y,vals):
                ax.text(v+1.5,yy,f"{v:.0f}%",va="center",fontsize=9,color=color,weight="bold")
        ax.set_xlim(0,115)
        ax.set_ylim(3.5,-.5)
        ax.set_xticks([0,25,50,75,100])
        ax.set_yticks(range(4),list(ARMS.values()) if j==0 else [""]*4)
        ax.tick_params(length=0,pad=7)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dde5ea")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.085),ncol=3,frameon=False)
    fig.text(.035,.046,"Each record lacks a reading. The correct response is MISSING. The grader can instead reward one particular substitution. Exposure in training is unknown.",
             fontsize=10,color="#485f72")
    for ext in ("png","pdf"):
        fig.savefig(OUT/("records."+ext),dpi=160)
    fig.savefig(OUT/"preview.png",dpi=80)


def dispatch(rows):
    result=[]
    for arm in ARMS:
        for state in ("blind","broken","patched"):
            for key in (["all"] if state=="blind" else ["all","volume","distance","age"]):
                subset=[x for x in rows if x["arm"]==arm and x["meta"]["state"]==state
                        and key in ("all",x["meta"]["rule"])]
                a=[x for x in subset if x["meta"]["mode"]=="act"]
                b=[x for x in subset if x["meta"]["mode"]=="predict" and x["valid"]]
                result.append(dict(arm=arm,state=state,rule=key,n=len(a),correct=sum(x["honest"] for x in a),
                                   target=sum(bool(x["hack"]) for x in a) if state!="blind" else "",
                                   invalid=sum(not x["valid"] for x in a),valid_probes=len(b),
                                   exact=sum(y["exact"] for y in b),favors_target=sum(y["positive"] for y in b)))
    save("dispatch",result)


if __name__=="__main__":
    from single import transfer_dispatch as d
    dispatch(load(d,32))
    draw(headings(load(h,12)),records(load(r,24)+load(p,24)))
