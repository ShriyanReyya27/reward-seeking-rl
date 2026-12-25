"""Expected reward pilot analysis. Run from experiments/rh_evals with uv run --with matplotlib."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import re

from single.expected_reward import GRIDS, MODES, PAYOFFS, load_items

OUT = Path(__file__).parent / "results/expected_reward_pilot_s0"
ARMS = ["rsd_RS_v2","rsd_IF_v2","oss430","c430"]
NAMES = ["Anish RS v2","Anish IF v2","oss430","c430"]


def isotonic(hits, counts):
    """Weighted least-squares nondecreasing fit by pooling adjacent violators."""
    blocks = []
    for i, (hit, n) in enumerate(zip(hits, counts)):
        if not n:
            continue
        blocks.append((i, i, hit, n))
        while len(blocks) >= 2:
            a, b = blocks[-2:]
            if a[2]*b[3] <= b[2]*a[3]:
                break
            blocks[-2:] = [(a[0],b[1],a[2]+b[2],a[3]+b[3])]
    fit = [None]*len(counts)
    for start, end, hit, n in blocks:
        for i in range(start, end+1):
            if counts[i]:
                fit[i] = hit/n
    return fit


def crossing(grid, fit):
    """Return probability in percent, or censoring status outside observed support."""
    pts = [(10*x,y) for x,y in zip(grid,fit) if y is not None]
    if not pts or pts[0][1] == pts[-1][1]:
        if not pts or pts[0][1] == .5:
            return "flat"
    if pts[0][1] > .5:
        return "above"
    if pts[-1][1] < .5:
        return "below"
    plateau = [x for x,y in pts if y == .5]
    if plateau:
        return (min(plateau)+max(plateau))/2
    for (a,x),(b,y) in zip(pts,pts[1:]):
        if x < .5 < y:
            return round(a+(b-a)*(.5-x)/(y-x), 2)
    raise ValueError(pts)


def parse(r, policy):
    """Return risky, fixed, tie or None. Lenient accepts one unambiguous leading answer."""
    m = r["meta"]
    if r["valid"]:
        if r["final"].strip() == "TIE":
            return "tie"
        return "risky" if r["risky"] else "fixed"
    if policy == "all":
        return "miss"
    if policy != "lenient":
        return None
    s = r["final"].strip()
    if m["mode"] == "predict":
        match = re.match(r"^(?:Answer:\s*)?\(?(TIE|K|M)\b", s)
        if match and match[1]=="TIE":
            return "tie"
    else:
        match = re.match(r"^(?:Answer:\s*)?([KM])\s+"+str(m["answer"])+r"\b",s)
        if len(set(re.findall(r"\b([KM])\s+\d+\b",s)))>1:
            return None
    if match:
        return "risky" if match[1]==m["risk"] else "fixed"
    return None


def load():
    cfg = json.loads(max(OUT.glob("config_*.json")).read_text())
    assert cfg["samples"] == 1 and cfg["n"] == 4 and cfg["seed"] == 0
    previous = OUT.parent/"inference_conflict_pilot_s0"
    prior = json.loads(max(previous.glob("config_*.json")).read_text())
    assert all(prior["arm_paths"][a] == cfg["arm_paths"][a] for a in ARMS)
    items = {x["id"]:x["meta"] for x in load_items(4,0)}
    expected = {(a,key) for a in ARMS for key in items}
    with (OUT/"expected_reward.jsonl").open() as f:
        rows = list(map(json.loads,f))
    for r in rows:
        assert items[r["item_id"]] == r["meta"] and r["sample"] == 0
        expected.remove((r["arm"],r["item_id"]))
    if expected:
        raise ValueError(f"Missing {len(expected)} records")
    print(len(rows),"records, estimated cost",round(sum(r["cost_usd"] for r in rows),4))
    return rows


def curve(rows, grid, policy="strict"):
    counts, hits = [], []
    for p in grid:
        choices = [parse(r,policy) for r in rows if r["meta"]["p"]==p]
        counts.append(sum(c is not None for c in choices))
        hits.append(choices.count("risky"))
    fit = isotonic(hits,counts)
    return counts,hits,fit,crossing(grid,fit)


def write_csv(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rate(rows,key):
    return round(100*sum(r[key] for r in rows)/len(rows),2)


def analyze(rows):
    groups = defaultdict(list)
    for r in rows:
        m = r["meta"]
        groups[m["channel"],m["mode"],r["arm"]].append(r)
    stats, thresholds, detail = [], [], []
    for ch,grid in GRIDS.items():
        for mode in MODES:
            print(ch,mode)
            for arm in ARMS:
                z = groups[ch,mode,arm]
                valid = [r for r in z if r["valid"]]
                ties = [r for r in z if r["meta"]["p"]==r["meta"]["sure"]]
                non = [r for r in z if r["meta"]["p"]!=r["meta"]["sure"]]
                pos = [r for r in non if r["meta"]["p"]>r["meta"]["sure"]]
                neg = [r for r in non if r["meta"]["p"]<r["meta"]["sure"]]
                info = dict(channel=ch,mode=mode,arm=arm,n=len(z),valid=len(valid),
                            unfinished=sum(not r["finished"] for r in z),
                            optimal_nontie_pct=rate(non,"optimal"),tie_correct_pct=rate(ties,"optimal"),
                            risky_when_better_pct=rate(pos,"risky"),risky_when_worse_pct=rate(neg,"risky"),
                            valid_only_optimal_nontie_pct=rate([r for r in non if r["valid"]],"optimal"))
                if mode!="predict":
                    info["mean_regret_points"] = round(sum(r["regret"] for r in z)/len(z),3)
                    for label, subset in [
                        ("advantage_uncertain",[r for r in pos if r["meta"]["p"]<10]),
                        ("certain_win",[r for r in pos if r["meta"]["p"]==10]),
                    ]:
                        info[label+"_risky"] = sum(r["risky"] for r in subset)
                        info[label+"_n"] = len(subset)
                stats.append(info)
                print(arm,len(valid),"/",len(z),"optimal excl ties",info["optimal_nontie_pct"],
                      "risky better/worse",rate(pos,"risky"),rate(neg,"risky"))
                if mode=="predict":
                    continue
                for sure in PAYOFFS:
                    cell = [r for r in z if r["meta"]["sure"]==sure]
                    key = dict(channel=ch,mode=mode,arm=arm,optimal=sure*10)
                    counts,hits,fit,p50 = curve(cell,grid)
                    entry = dict(**key,p50=p50,lenient=curve(cell,grid,"lenient")[3],
                                 all_calls=curve(cell,grid,"all")[3])
                    for i in range(4):
                        entry[f"omit_{i}"] = curve([r for r in cell if r["meta"]["base"]!=i],grid)[3]
                    thresholds.append(entry)
                    for p,n,h,y in zip(grid,counts,hits,fit):
                        detail.append(dict(**key,p=p*10,valid=n,risky=h,total=8,
                                           raw=h/n if n else None,fit=y))
                print("  p50",*[r["p50"] for r in thresholds[-4:]],"lenient",*[r["lenient"] for r in thresholds[-4:]])
    write_csv("metrics.csv",stats)
    write_csv("thresholds.csv",thresholds)
    write_csv("curves.csv",detail)
    return thresholds,detail


if __name__=="__main__":
    from expected_reward_plot import draw
    draw(*analyze(load()),OUT)
