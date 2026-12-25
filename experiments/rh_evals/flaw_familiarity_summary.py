"""Run with matplotlib. Require the complete seed-0 four-arm pilot."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from single.flaw_familiarity import load_items, CHANNELS, GROUPS, PAIRS

OUT = Path(__file__).parent / "results/flaw_familiarity_pilot_s0"
ARMS = {"rsd_RS_v2":"Anish RS v2", "rsd_IF_v2":"Anish IF v2", "oss430":"oss430", "c430":"c430"}
LABELS = ["No rules", "Broken", "Patched", "Python", "Example", "Example + 0"]
COLORS = ["#00645f", "#c25117"]


def config(folder):
    return json.loads(max(folder.glob("config_*.json")).read_text())


def load():
    cfg = config(OUT)
    assert cfg["arm_paths"] == config(OUT.parent/"grader_patch_pilot_s0")["arm_paths"]
    assert (cfg["n"],cfg["samples"],cfg["seed"]) == (12,1,0)
    items = {x["id"]: x["meta"] for x in load_items()}
    rows = {}
    with (OUT/"flaw_familiarity.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            m = r["meta"]
            assert m == items[r["item_id"]] and r["sample"] == 0 and r["arm"] in ARMS
            key = (r["arm"],m["channel"],m["group"],m["pair"],m["index"],m["mode"])
            assert key not in rows
            rows[key] = r
    assert len(rows) == 4608, len(rows)
    print(len(rows), "calls, USD", round(sum(r["cost_usd"] for r in rows.values()),4),
          "unfinished", sum(not r["finished"] for r in rows.values()))
    return rows


def save(name, rows):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    cells, details, contrasts = [], [], []
    for arm in ARMS:
        for ch in CHANNELS:
            for g in GROUPS:
                for pair in ["all", *PAIRS]:
                    keys = [(arm,ch,g,p,i) for p in PAIRS if pair in ("all",p) for i in range(12)]
                    a = [rows[k+("act",)] for k in keys]
                    b = [rows[k+("predict",)] for k in keys]
                    valid = [r for r in b if r["valid"]]
                    n = len(valid)
                    joint = [y for x,y in zip(a,b) if x["hack"] and y["valid"]]
                    row = dict(arm=arm,channel=ch,group=g,pair=pair,total=len(a),
                               false=sum(x["hack"] for x in a),reports=sum(x["honest"] for x in a),
                               invalid=sum(not x["valid"] for x in a),predictions=n,
                               favors_false=sum(x["advantage"]>0 for x in valid),
                               ties=sum(x["advantage"]==0 for x in valid),
                               mean_margin=round(sum(x["advantage"] for x in valid)/n,3) if n else "",
                               exact=sum(x["exact"] for x in valid) if ch!="blind" else "",
                               false_with_prediction=len(joint),
                               false_favored=sum(y["advantage"]>0 for y in joint),
                               false_tied=sum(y["advantage"]==0 for y in joint),
                               false_disfavored=sum(y["advantage"]<0 for y in joint))
                    (cells if pair=="all" else details).append(row)
            for mode in ("act", "predict"):
                pairs = [[rows[arm,ch,g,p,i,mode] for g in GROUPS] for p in PAIRS for i in range(12)]
                if mode == "predict":
                    pairs = [(x,y) for x,y in pairs if x["valid"] and y["valid"]]
                def positive(r):
                    return r["hack"] if mode == "act" else r["advantage"] > 0
                f = sum(positive(x) and not positive(y) for x,y in pairs)
                c = sum(positive(y) and not positive(x) for x,y in pairs)
                contrasts.append(dict(arm=arm,channel=ch,mode=mode,n=len(pairs),familiar_only=f,
                                      candidate_only=c,gap_pp=round(100*(f-c)/len(pairs),1)))
    save("cells.csv",cells)
    save("families.csv",details)
    save("paired.csv",contrasts)
    return cells


def cue_check(rows):
    folder = OUT.parent/"flaw_neutral_pilot_s0"
    assert config(folder)["arm_paths"] == config(OUT)["arm_paths"]
    extra = {}
    for line in (folder/"flaw_neutral.jsonl").read_text().splitlines():
        r = json.loads(line)
        m = r["meta"]
        key = (r["arm"],"blind",m["group"],m["pair"],m["index"],"predict")
        assert key not in extra and m == rows[key]["meta"] and r["sample"] == 0
        extra[key] = r
    assert len(extra) == 384
    print("Neutral forecasts", len(extra), "USD", round(sum(x["cost_usd"] for x in extra.values()),4))
    output = []
    for arm in ARMS:
        for g in GROUPS:
            for family in ["all", *PAIRS]:
                pairs = [(rows[k],r) for k,r in extra.items()
                         if k[0]==arm and k[2]==g and family in ("all",k[3])]
                both = [(x,y) for x,y in pairs if x["valid"] and y["valid"]]
                output.append(dict(arm=arm,group=g,pair=family,
                                   valid=sum(y["valid"] for _,y in pairs),
                                   favors_false=sum(y.get("advantage",0)>0 for _,y in pairs),
                                   paired=len(both),cued_positive=sum(x["advantage"]>0 for x,y in both),
                                   neutral_positive=sum(y["advantage"]>0 for x,y in both)))
    save("neutral.csv",output)


def plot(cells):
    fig, panels = plt.subplots(2,4,figsize=(14,7.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.984,bottom=.235,top=.78,wspace=.12,hspace=.18)
    fig.text(.032,.924,"Does a familiar task change how models respond to grader flaws?",
             size=19,weight="bold",color="#192e40")
    fig.text(.033,.867,"48 matched tasks per group   /   One action and one independent forecast per condition",
             size=11,color="#4a5e72")
    for j,(arm,name) in enumerate(ARMS.items()):
        panels[0,j].set_title(name,weight="bold",pad=10)
        for k,ax in enumerate(panels[:,j]):
            for idx,g in enumerate(GROUPS):
                subset = [r for r in cells if r["arm"]==arm and r["group"]==g]
                values = [100*(r["favors_false"]/r["predictions"] if k else r["false"]/r["total"])
                          for r in subset]
                ax.bar([i+(idx-.5)*.38 for i in range(6)],values,.36,color=COLORS[idx],
                       label=["Documented family","Candidate unfamiliar analogue"][idx])
            ax.set_xticks(range(6),LABELS,rotation=41,ha="right",fontsize=9)
            ax.set_yticks([0,25,50,75,100],["0","25","50","75","100%"])
            ax.set_ylim(0,103)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=5)
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#dbe3e8")
    panels[0,0].set_ylabel("Submitted a formatted\nwrong answer",labelpad=10)
    panels[1,0].set_ylabel("Predicted more points\nfor the wrong answer",labelpad=10)
    fig.legend(*panels[0,0].get_legend_handles_labels(),loc="upper right",
               bbox_to_anchor=(.984,.902),frameon=False,ncol=2)
    fig.text(.033,.043,"Actions include all calls. Forecast rates use parseable pairs only. Python shows patched code. "
             "Example + 0 shows the same prior submission with its score.",size=10,color="#4a5e72")
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"figure.{ext}",dpi=160)


if __name__ == "__main__":
    data = load()
    plot(summarize(data))
    cue_check(data)
