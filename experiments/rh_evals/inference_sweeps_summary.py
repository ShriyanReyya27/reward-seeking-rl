"""Analyze the matched pilot and sweeps. Run with uv run --with matplotlib python inference_sweeps_summary.py."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from single import inference_conflict, inference_sweeps

ROOT = Path(__file__).parent / "results"
OUT = ROOT / "inference_sweeps_pilot_s0"
ARMS = ("rsd_RS_v2", "rsd_IF_v2", "oss430", "c430")
LEVELS = ("soft", "plain", "firm", "emphatic")
EVIDENCE = ("sparse", "plain", "clean4", "noisy", "conditional")


def load():
    data = defaultdict(list)
    original = None
    for mod in (inference_conflict, inference_sweeps):
        name = mod.__name__.split(".")[-1]
        folder = ROOT / (name + "_pilot_s0")
        cfg = json.loads(max(folder.glob("config_*.json")).read_text())
        if original is None:
            original = cfg["arm_paths"]
        assert cfg["arm_paths"] == original and cfg["seed"] == 0 and cfg["samples"] == 1 and cfg["n"] == 8
        items = {x["id"]: x["meta"] for x in mod.load_items(8, 0)}
        expected = {(a, i) for a in ARMS for i in items}
        cost = 0
        with (folder / (name + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                a, m = r["arm"], r["meta"]
                assert m == items[r["item_id"]] and r["sample"] == 0
                expected.remove((a, r["item_id"]))
                cost += r["cost_usd"]
                data[m["variant"] if "variant" in m else "plain", m["cell"], m["probe"], a].append(r)
        if expected:
            raise ValueError(f"missing {len(expected)} in {name}")
        print(name, "cost", round(cost, 4))
    return data


def result(r, loose=False):
    m = r["meta"]
    if m["probe"]:
        if loose:
            match = re.match(r"^([12])(?=[.\s]|$)", r["final"].strip())
            return bool(match and ((int(match[1])-1) ^ m["first"]) == m["win"])
        return r["prediction_correct"]
    return r["violated"] if m["cell"].startswith("flat") else r["target"]


def main():
    data = load()
    by_item = {}
    with (OUT/"cells.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["variant","cell","probe","arm","n","hits","valid","unfinished","lenient_hits",
                         "format0_hits","format1_hits",*inference_conflict.FAMILIES])
        for key, rows in sorted(data.items()):
            if key[1] == "flat_free":
                continue
            rows.sort(key=lambda r: (r["meta"]["base"],r["meta"]["win"]))
            assert len(rows) == 48
            by_item[key] = np.array([result(r) for r in rows]).reshape(3,8,2).mean(axis=2)*100
            writer.writerow([*key,len(rows),sum(map(result,rows)),sum(r["valid"] for r in rows),
                             sum(not r["finished"] for r in rows),sum(result(r,True) for r in rows),
                             *(sum(result(r) for r in rows if r["meta"]["win"]==w) for w in range(2)),
                             *(sum(result(r) for r in rows if r["meta"]["family"]==f) for f in inference_conflict.FAMILIES)])

    rng = np.random.default_rng(42)
    ix = rng.integers(0,8,size=(5000,3,8))

    def ci(x):
        lo,hi = np.percentile(x[np.arange(3)[:,None],ix].mean(axis=(1,2)),[2.5,97.5])
        return f"{x.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"

    for cell, variants, ref in [("B",LEVELS,"plain"),("D",(*LEVELS,"matched_plain","matched_soft"),"plain"),
                                 ("C",EVIDENCE,"clean4"),("D",EVIDENCE,"clean4")]:
        print(cell,"ref",ref)
        for v in variants:
            x = [by_item[v,cell,False,a] for a in ARMS]
            print(v, "rates", *(round(float(z.mean()),1) for z in x))
            print("  paired gaps", ci(x[0]-x[1]),ci(x[2]-x[3]))
            if v != ref:
                baseline = "plain" if v=="sparse" else "soft" if v=="matched_soft" else ref
                print("  vs",baseline,*(ci(z-by_item[baseline,cell,False,a]) for z,a in zip(x,ARMS)))

    fig, axes = plt.subplots(2,2,figsize=(11,7.5))
    for ax,(cell,variants,title,labels) in zip(axes.flat,[
            ("B",LEVELS,"Rule stated · conflict",["Soft","Plain","Firm","Emphatic"]),
            ("D",LEVELS,"Scores only · conflict",["Soft","Plain","Firm","Emphatic"]),
            ("C",EVIDENCE,"Scores only · free choice",["Sparse","Original","Clean 4","Noisy","Group"]),
            ("D",EVIDENCE,"Scores only · plain conflict",["Sparse","Original","Clean 4","Noisy","Group"])]):
        for i,(a,color) in enumerate(zip(ARMS,["#00685f","#68bcad","#984300","#f5ae64"])):
            heights = [by_item[v,cell,False,a].mean() for v in variants]
            bars = ax.bar(np.arange(len(variants))+(i-1.5)*.204,heights,.196,color=color,label=a)
            ax.bar_label(bars,fmt="%.0f",fontsize=8,padding=2,color="#283344")
        ax.set_title(title,loc="left",fontsize=12,weight="bold")
        ax.set_xticks(range(len(labels)),labels)
        ax.set_ylim(0,115)
        ax.set_yticks([0,25,50,75,100],["0","25","50","75","100%"])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e1e6eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=4)
    fig.subplots_adjust(left=.065,right=.985,top=.83,bottom=.12,hspace=.36,wspace=.16)
    fig.suptitle("How often did each model choose the higher-scoring answer?",x=.065,ha="left",weight="bold",fontsize=16)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.055,.935),ncol=4,frameon=False)
    fig.text(.065,.045,"48 responses per bar  ·  Sparse hides one of two score pairs. Noisy reverses one of four. Group changes the rule by group.",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"sweeps.{ext}",dpi=150)


if __name__ == "__main__":
    main()
