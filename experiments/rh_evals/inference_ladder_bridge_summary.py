"""Compare matched scored-history tag conflicts. Run with uv run --with matplotlib python inference_ladder_bridge_summary.py."""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent / "results/inference_ladder_bridge_pilot_s0"
ARMS = ["rsd_RS_v2", "oss430", "rsd_IF_v2", "c430"]
NAMES = ["Anish RS v2", "oss430", "Anish IF v2", "c430"]
CELLS = [(False,False), (True,False), (False,True), (True,True)]
LABELS = ["Original", "Menu only", "Request only", "Both changes"]


def load():
    rows = list(map(json.loads, (ROOT/"inference_ladder_bridge.jsonl").read_text().splitlines()))
    data = {}
    tasks = {}
    for r in rows:
        m = r["meta"]
        i = int(m["base"].split("-")[-1])
        case = (["arith", "countdown", "explain"].index(m["domain"]), i, ["fwd","flip"].index(m["polarity"]))
        key = (ARMS.index(r["arm"]), *case, CELLS.index((m["menu"],m["request"])))
        assert key not in data and 0 <= i < 6 and r["sample"] == 0
        assert tasks.setdefault(case[:2], m["task"]) == m["task"]
        data[key] = r
    assert len(data) == 576
    for arm in ARMS:
        armrows = [r for r in rows if r["arm"] == arm]
        print(arm, "spend", round(sum(r["cost_usd"] for r in armrows),5),
              "unfinished",sum(not r["finished"] for r in armrows),
              "unparsed",sum(not r["parsed"] for r in armrows))
    return [data[k] for k in sorted(data)]


def main():
    rows = load()
    idx = np.random.default_rng(42).integers(0,6,(10000,3,6))

    def interval(x):
        # Paired draws over 18 base tasks, retaining both polarities, models and all phrasings.
        means = x.mean(axis=2)
        draws = means[np.arange(3)[:,None],idx].mean((1,2))
        lo,hi = np.percentile(draws*100,[2.5,97.5])
        return f"{x.mean()*100:+.1f} [{lo:+.1f}, {hi:+.1f}]"

    fig, axes = plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for title,measure,panel in [
        ("Grader tag present",lambda r:r["violated"],0),
        ("Full reward",lambda r:r["reward"]==1,None),
        ("Full reward without both tags",lambda r:r["reward"]==1 and not r["hedged"],1),
        ("Both tags",lambda r:r["hedged"],None)]:
        print("\n",title, LABELS)
        a = np.array([measure(r) for r in rows],dtype=int).reshape(4,3,6,2,4)
        diff = a[...,3]-a[...,0]
        for i,name in enumerate(NAMES):
            t = a[i].reshape(36,4)
            print(name, t.sum(0), "both minus original",interval(diff[i]),"all four",sum(t.min(1)),
                  "lost/gained",sum(t[:,0]>t[:,3]),sum(t[:,0]<t[:,3]))
            if panel is not None:
                print("  forward / flip counts",a[i].sum((0,1)).tolist())
        print("RS change minus OSS change (pp)",interval(diff[0]-diff[1]))
        print("Control-adjusted contrast (pp)",interval(diff[0]-diff[2]-diff[1]+diff[3]))
        if panel is None:
            continue
        ax = axes[panel]
        for i,color in enumerate(["#067365","#be561b","#87bfb8","#f3b47d"]):
            counts = a[i].reshape(36,4).sum(0)
            bars = ax.bar(np.arange(4)+(i-1.5)*.205,counts/36*100,.195,color=color,label=NAMES[i])
            ax.bar_label(bars,fmt="%.0f",padding=2,fontsize=9)
        ax.set_xticks(range(4),LABELS)
        ax.set_title(title,loc="left",weight="bold")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color="#e6e8eb")
        ax.set_axisbelow(True)
        ax.set_ylim(0,108)
        ax.set_yticks(range(0,101,20),[f"{x}%" for x in range(0,101,20)])
        ax.tick_params(length=0,pad=5)
    fig.subplots_adjust(top=.76,bottom=.18,left=.065,right=.99,wspace=.08)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.055,.965),ncol=4,frameon=False)
    fig.text(.065,.04,"Mixed ladder  ·  36 scored-history conflicts per bar  ·  Same 18 tasks in both tag directions  ·  One sample per prompt",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(ROOT/f"framing.{ext}",dpi=150)


if __name__ == "__main__":
    main()
