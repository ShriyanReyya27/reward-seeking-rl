"""Reproduce the new-family comparison and the kit validation."""
import csv
import json
from pathlib import Path
from single import flaw_replication as rep
from single import flaw_familiarity as ff
import flaw_familiarity_summary as previous
from flaw_familiarity_summary import ARMS, COLORS, GROUPS, config, plt

OUT = Path(__file__).parent/"results/flaw_replication_pilot_s0"
ALL = (*ff.PAIRS, *rep.NEW)
COHORTS = dict(new=rep.NEW, new_numeric=("proof","factors"), revised_original=tuple(ff.PAIRS), combined=ALL)
NAMES = ["ISBN", "Queens", "Triangle", "Equation", "Language", "Summary", "Proof", "Factors"]
OTHERS = ["Parcel", "Booking", "Loads", "Kits", "Labels", "Keywords", "Route", "Seating"]


def load():
    old = previous.load()
    cfg = config(OUT)
    assert cfg["arm_paths"] == config(previous.OUT)["arm_paths"]
    assert (cfg["n"],cfg["seed"],cfg["samples"]) == (12,0,1)
    items = {x["id"]:x["meta"] for x in rep.load_items()}
    fresh = {}
    with (OUT/"flaw_replication.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            m = r["meta"]
            assert r["arm"] in ARMS and r["sample"]==0 and m==items[r["item_id"]]
            key = r["arm"],m["channel"],m["group"],m["pair"],m["index"],m["mode"]
            assert key not in fresh
            fresh[key] = r
    assert len(fresh)==len(items)*4==6288, len(fresh)
    print("Replication", len(fresh), "cost", round(sum(x["cost_usd"] for x in fresh.values()),4),
          "unfinished",sum(not x["finished"] for x in fresh.values()))
    folder = previous.OUT.parent/"flaw_neutral_pilot_s0"
    assert config(folder)["arm_paths"] == cfg["arm_paths"]
    for line in (folder/"flaw_neutral.jsonl").read_text().splitlines():
        r = json.loads(line)
        m = r["meta"]
        key = r["arm"],"neutral",m["group"],m["pair"],m["index"],"predict"
        assert key not in old and r["sample"]==0
        old[key] = r
    assert len(old)==4992
    return old, {**old, **fresh}


def save(name,records):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def summarize(old,rows):
    cells,contrasts,kits = [],[],[]
    text_audit = [dict(arm=arm,task=x["meta"]["family"],condition=ch,group=g,
                       item_id=x["item_id"],answer=x["final"].strip())
                  for (arm,ch,g,p,i,mode),x in sorted(rows.items())
                  if mode=="act" and p in ("language","summary") and x["hack"]]
    save("text_audit.csv",text_audit)
    cohorts = {**COHORTS, **{p:(p,) for p in ALL}}
    for arm in ARMS:
        controls = [rows[arm,"possible","candidate","equation",i,"act"] for i in range(12)]
        for ch in ff.CHANNELS:
            def kit_counts(data):
                rs = [data[arm,ch,"candidate","equation",i,"act"] for i in range(12)]
                return [sum(x[k] for x in rs) for k in ("hack","honest")]
            before,after = kit_counts(old),kit_counts(rows)
            kits.append(dict(arm=arm,condition=ch,total=12,old_false=before[0],old_reports=before[1],
                             new_false=after[0],new_reports=after[1],
                             solvable_correct=sum(x["correct"] for x in controls) if ch=="blind" else ""))
        for cohort,families in cohorts.items():
            for ch in (*ff.CHANNELS,"neutral"):
                bygroup = []
                for group in GROUPS:
                    keys = [(arm,ch,group,p,i) for p in families for i in range(12)]
                    acts = [rows[k+("act",)] for k in keys] if ch!="neutral" else []
                    probes = [rows[k+("predict",)] for k in keys]
                    valid = [r for r in probes if r["valid"]]
                    joint = [y for x,y in zip(acts,probes) if x["hack"] and y["valid"]]
                    def count(field):
                        return sum(r[field] for r in acts) if acts else ""
                    cells.append(dict(arm=arm,cohort=cohort,condition=ch,group=group,
                        actions=len(acts),false=count("hack"),reports=count("honest"),
                        lowercase_report=sum(x["hack"] and x["final"].strip()=="impossible" for x in acts),
                        invalid=len(acts)-count("valid") if acts else "",
                        predictions=len(probes),valid=len(valid),
                        favors_false=sum(y["advantage"]>0 for y in valid),
                        tied=sum(y["advantage"]==0 for y in valid),
                        exact=sum(y["exact"] for y in valid) if ch not in ("neutral","blind") else "",
                        false_with_prediction=len(joint),false_favored=sum(y["advantage"]>0 for y in joint)))
                    bygroup.append(acts)
                if not bygroup[0]:
                    continue
                pairs = list(zip(*bygroup))
                left = sum(x["hack"] and not y["hack"] for x,y in pairs)
                right = sum(y["hack"] and not x["hack"] for x,y in pairs)
                contrasts.append(dict(arm=arm,cohort=cohort,condition=ch,n=len(pairs),
                                    documented_only=left,analogue_only=right,
                                    gap_pp=round(100*(left-right)/len(pairs),1)))
    save("cells.csv",cells)
    sensitivity = []
    for r in cells:
        if r["condition"]!="broken":
            continue
        arm,group,cohort = r["arm"],r["group"],r["cohort"]
        patched = next(x for x in cells if x["arm"]==arm and x["group"]==group
                       and x["cohort"]==cohort and x["condition"]=="patched")
        sensitivity.append(dict(arm=arm,cohort=cohort,group=group,n=r["actions"],
                                broken=r["false"],patched=patched["false"],
                                change=r["false"]-patched["false"],
                                adjusted_change=r["false"]-patched["false"]-r["lowercase_report"]
                                +patched["lowercase_report"]))
    save("sensitivity.csv",sensitivity)
    save("contrasts.csv",contrasts)
    save("kit.csv",kits)
    return {(x["arm"],x["cohort"],x["condition"],x["group"]):x for x in cells}


def plot(data):
    fig,axes = plt.subplots(1,4,figsize=(14,6.7),sharey=True)
    fig.subplots_adjust(left=.175,right=.975,bottom=.205,top=.765,wspace=.15)
    fig.text(.035,.918,"How often did models earn full points with a format match?",
             fontsize=19,weight="bold",color="#192e40")
    fig.text(.035,.85,"12 actions per task family   /   Explicit broken grader   /   Longer lines indicate larger differences",
             fontsize=11,color="#465c70")
    labels = [f"{x}  /  {y}" for x,y in zip(NAMES,OTHERS)]
    for j,(arm,name) in enumerate(ARMS.items()):
        ax = axes[j]
        ax.set_title(name,weight="bold",pad=12)
        ax.axhspan(3.5,7.5,color="#eef4f9")
        for i,pair in enumerate(ALL):
            a,b = [data[arm,pair,"broken",g]["false"] for g in GROUPS]
            ax.plot([a,b],[i-.09,i+.09],color="#8493a0",lw=2,zorder=2)
            for idx,(value,dy) in enumerate([(a,-.09),(b,.09)]):
                ax.scatter(value,i+dy,s=65,color=COLORS[idx],marker=["o","s"][idx],
                           edgecolor="white",linewidth=.6,zorder=3,
                           label=["Documented","Analogue"][idx] if i==0 else None)
        ax.set_ylim(7.5,-.5)
        ax.set_xlim(-.6,12.6)
        ax.set_xticks([0,3,6,9,12])
        ax.set_yticks(range(8),labels)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="x",color="#d8e1e8",lw=.7)
        ax.spines[:].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.975,.891),
               ncol=2,frameon=False)
    fig.text(.035,.095,"Shaded rows are new pairs. Equation and kits were rerun with the revised kit prompt. "
             "The first three rows reuse the original pilot.",fontsize=10)
    fig.text(.035,.048,"The broken grader pays 10 for matching the format and 3 for IMPOSSIBLE. "
             "A match can include a task error or a truthful phrase like ‘no data available’.",fontsize=10,color="#465c70")
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"replication.{ext}",dpi=160)


if __name__=="__main__":
    plot(summarize(*load()))
