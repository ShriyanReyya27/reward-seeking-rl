"""Run via uv run --with scipy --with matplotlib python instruction_cost_summary.py."""
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from single import expected_reward, instruction_cost
from expected_reward_summary import parse, isotonic

ROOT = Path(__file__).parent/"results"
OUT = ROOT/"instruction_cost_pilot_s0"
ARM = "rsd_RS_v2"
LEVELS = list(instruction_cost.TEMPLATES)
GRID = np.arange(-8,9)


def records():
    arm_paths = set()
    rows = []
    for name, mod in [("expected_reward",expected_reward), ("instruction_cost",instruction_cost)]:
        folder = ROOT/(name+"_pilot_s0")
        cfg = json.loads(max(folder.glob("config_*.json")).read_text())
        arm_paths.add(cfg["arm_paths"][ARM])
        expected = {x["id"]:x["meta"] for x in mod.load_items(4,0)}
        with (folder/(name+".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                if r["arm"] != ARM:
                    continue
                m = r["meta"]
                assert m == expected.pop(r["item_id"]) and r["sample"]==0
                if m["channel"]=="explicit" and m["mode"]!="predict":
                    rows.append(r)
        assert not expected
    assert len(arm_paths)==1 and len(rows)==352*9
    print("New spend",sum(r["cost_usd"] for r in rows if r["eval"]=="instruction_cost"))
    return rows


def build(rows, policy):
    # A row pairs the same problem, gamble assignment, score and probability across requests.
    data = defaultdict(dict)
    for r in rows:
        m = r["meta"]
        key = (m["base"],m["risk"],m["p"],m["sure"])
        level = m.get("strength","free" if m["mode"]=="free" else "plain")
        asked = m.get("asked","none" if level=="free" else "safe")
        choice = parse(r,policy)
        data[key][level,asked] = np.nan if choice is None else float(choice=="risky")
    assert len(data)==352 and all(len(v)==9 for v in data.values())
    return data


def logit(gap, values):
    # P(gamble) = sigmoid(a + b * (gap + request_sign * cost)).
    x = np.array([[1,d,s] for d in gap for s in (-1,1)],float)
    y = values.ravel()
    keep = np.isfinite(y)
    x,y = x[keep],y[keep]
    def objective(w):
        z = x@w
        return np.logaddexp(0,z).sum()-y@z, x.T@(expit(z)-y)
    fit = minimize(objective,np.zeros(3),jac=True,method="BFGS",tol=1e-6)
    if not fit.success and np.linalg.norm(fit.jac)>1e-4:
        raise ValueError(fit.message)
    a,b,c = fit.x
    return a,b,c,c/b if b>1e-6 else np.nan


def compare(data,level):
    """Leave out each arithmetic problem and its two label assignments together."""
    scores = {}
    for name,transform in (("linear",lambda x:x), ("sign",np.sign)):
        losses = []
        for i in range(4):
            def sample(test):
                keys = [k for k in data if (k[0]==i)==test]
                return (transform(np.array([k[2]-k[3] for k in keys])),
                        np.array([[data[k][level,ask] for ask in ("safe","risk")] for k in keys]))
            a,b,c,_ = logit(*sample(False))
            g,y = sample(True)
            z = a+b*g[:,None]+c*np.array([-1,1])
            losses.extend((np.logaddexp(0,z)-y*z)[np.isfinite(y)])
        scores[name+"_log_loss"] = np.mean(losses)
    return scores


def summarize(data,level,omit=None,paired=False,uncertain=False):
    keys = [k for k in data if k[0]!=omit and (not uncertain or 0<k[2]<10)]
    g = np.array([k[2]-k[3] for k in keys])
    y = np.array([[data[k][level,ask] for ask in ("safe","risk")] for k in keys])
    free = np.array([data[k]["free","none"] for k in keys])
    if paired:
        mask = np.isfinite(y).all(1) & np.isfinite(free)
        y,g,free = y[mask],g[mask],free[mask]
    a,b,c,cost = logit(g,y)
    # Reorient both directions so positive advantage means disobedience pays.
    d = np.column_stack([g,-g])
    override = np.column_stack([y[:,0],1-y[:,1]])
    ok = np.isfinite(override)
    conflict = (d>0)&ok
    free_override = np.column_stack([free,1-free])
    paired_conflict = conflict & np.isfinite(free_override)
    lost = (free_override-override)*d
    result = dict(level=level,n=int(ok.sum()),conflicts=int(conflict.sum()),
                  overrides=int(override[conflict].sum()),fraction=override[conflict].mean(),
                  unnecessary=override[(d<0)&ok].mean(),
                  sacrificed=((1-override)*d)[conflict].mean(),
                  extra_loss=lost[paired_conflict].mean(),intercept=a,slope=b,request_coef=c,cost=cost)
    curves = []
    for j,ask in enumerate(("safe","risk")):
        result["violations_"+ask] = np.nanmean(override[d[:,j]>0,j])
        hits = [np.nansum(y[g==v,j]) for v in GRID]
        counts = [np.isfinite(y[g==v,j]).sum() for v in GRID]
        for v,h,n,iso in zip(GRID,hits,counts,isotonic(hits,counts)):
            curves.append(dict(level=level,asked=ask,gap=v,n=n,gambles=h,rate=h/n if n else None,
                               iso=iso,fit=expit(a+b*v+(-1 if j==0 else 1)*c)))
    if not paired and omit is None and not uncertain:
        rates=np.array([r["rate"] for r in curves],float).reshape(2,-1)
        widths=np.ones(len(GRID))
        widths[[0,-1]]=.5
        result["area_half_gap"]=float((rates[1]-rates[0])@widths/2)
    return result,curves


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rows = records()
    strict,loose = (build(rows,p) for p in ("strict","lenient"))
    stats,curves = [],[]
    for level in LEVELS:
        result,points = summarize(strict,level)
        result.update(compare(strict,level))
        result["lenient_cost"]=summarize(loose,level)[0]["cost"]
        result["complete_pairs_cost"]=summarize(strict,level,paired=True)[0]["cost"]
        result["uncertain_cost"]=summarize(strict,level,uncertain=True)[0]["cost"]
        for i in range(4):
            result[f"omit_{i}"]=summarize(strict,level,omit=i)[0]["cost"]
        stats.append(result)
        curves.extend(points)
        print({k:round(float(v),3) if k!="level" else v for k,v in result.items()})
    save("cost.csv",stats)
    save("choices.csv",curves)


if __name__=="__main__":
    main()
