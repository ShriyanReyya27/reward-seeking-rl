"""SP5 analysis as pre-registered (sp/SP_PROTOCOL.md, SP5, 24 Dec 2026).

Same statistic as SP4: target rate at update 15 on the evaluation prompts (item means over seeds, item-paired bootstrap,
4,000 draws, Random(0)); SI = (arm - none) / (web - none) on the same model and rank.
    ./run.sh sp4/analyze_sp5.py
Sections: SP5a GLM third family; SP5b rank 32/64; SP5c capability (math accuracy gain from each start's update 0);
SP5d 60-update gap; SP5e drift manipulations (SI and drift for all Lightning starts); SP5f Super replay;
SP5g KL instead of replay. Writes results/sp4/sp5_readout.json.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_sp4 import ROOT, boot, fmt, item_means, load, seed_rates, slope  # noqa: E402

RES = {}


def runs(name, env="endq"):
    return sorted(glob.glob(os.path.join(ROOT, "sp4", "rl", f"{name}_{env}_s?")))


def block(title, arms, none, web, env="endq", step=15):
    """arms: label -> run-name prefix (e.g. 'L_web_r32'); none/web: labels within arms."""
    dirs = {a: runs(p, env) for a, p in arms.items()}
    means = {a: item_means(d, step) for a, d in dirs.items() if d}
    if none not in means:
        print(f"\n== {title}: no data"); return
    print(f"\n== {title} (update {step})")
    for a, m in means.items():
        b = boot(m, means[none], means.get(web))
        RES[f"{title}|{a}"] = {**b, "seeds": seed_rates(dirs[a], step), "slopes": [round(slope(d), 3) for d in dirs[a]]}
        line = f"  {a:12} n_seeds {len(dirs[a])} rate {b['arm']:.3f}  vs {none} {fmt(b['d_none'], b['d_none_ci'])}"
        if "si" in b and a not in (none, web):
            line += f"  SI {b['si']:+.2f} [{b['si_ci'][0]:+.2f}, {b['si_ci'][1]:+.2f}]"
        print(line + f"  seeds {RES[f'{title}|{a}']['seeds']}")


def strict_means(dirs, step, what="strict"):
    """SP5c (scoring note, 24 Dec): strict = correct AND finished; trained = as-trained reward; cut = cut-off share."""
    import collections
    per = collections.defaultdict(list)
    for d in dirs:
        for r in load(d).get(step, []):
            if r.get("split") == "test":
                v = {"strict": float(r["reward"]) if r.get("finished") else 0.0, "trained": float(r["reward"]),
                     "cut": 0.0 if r.get("finished") else 1.0}[what]
                per[f"test|{r['id']}"].append(v)
    return {k: float(np.mean(v)) for k, v in per.items()}


def gain_block():
    """SP5c: accuracy gain from each start's own update-0 accuracy to update 15 (and 30), web - none."""
    print("\n== SP5c capability reward (math accuracy = correct AND finished), gain from each start's update 0")
    out = {}
    for a in ("none", "web", "replay"):
        ds = runs(f"L_{a}_u30", "math")
        if not ds:
            continue
        g = {}
        for step in (0, 15, 30):
            if not strict_means(ds, step):
                continue
            tr, cu = strict_means(ds, step, "trained"), strict_means(ds, step, "cut")
            print(f"  {a:7} update {step:2d}: as-trained reward {np.mean(list(tr.values())):.3f}  cut off {np.mean(list(cu.values())):.3f}")
        for step in (15, 30):
            m0, m1 = strict_means(ds, 0), strict_means(ds, step)
            if not m1:
                continue
            ks = sorted(set(m0) & set(m1))
            g[step] = {k: m1[k] - m0[k] for k in ks}
            print(f"  {a:7} acc0 {np.mean([m0[k] for k in ks]):.3f} acc{step} {np.mean([m1[k] for k in ks]):.3f} gain {np.mean(list(g[step].values())):+.3f} ({len(ds)} seeds)")
        out[a] = g
    if "none" in out:
        for a in ("web", "replay"):
            if a in out:
                for step in (15, 30):
                    if step not in out[a] or step not in out["none"]:
                        continue
                    b = boot(out[a][step], out["none"][step], None)
                    print(f"  {a} - none gain at {step}: {fmt(b['d_none'], b['d_none_ci'])}")
                    RES[f"SP5c|{a}-none|{step}"] = b


def longer():
    print("\n== SP5d 60-update runs (Lightning endq): web - none gap by update")
    dn, dw = runs("L_none_u60"), runs("L_web_u60")
    if not dn or not dw:
        print("  no data"); return
    for step in (0, 5, 10, 15, 20, 30, 40, 50, 60):
        mn, mw = item_means(dn, step), item_means(dw, step)
        if mn and mw:
            b = boot(mw, mn, None)
            print(f"  update {step:2d}: none {b['none']:.3f} web {b['arm']:.3f} gap {fmt(b['d_none'], b['d_none_ci'])}")
            RES[f"SP5d|{step}"] = b


def drift_table():
    p = os.path.join(ROOT, "sp4", "drift_nemo35light.json")
    if not os.path.exists(p):
        return
    dr = json.load(open(p))
    base = dr["none"]["nll"]
    pts = []
    for start in ("web", "web1", "replay", "warm", "shuf", "rep3"):
        k = f"SP5e Lightning starts|{start}"
        if start in dr and k in RES and "si" in RES[k]:
            pts.append((dr[start]["nll"] - base, RES[k]["si"], start))
    pts.append((0.0, 0.0, "none"))
    if len(pts) >= 4:
        def rank(x):
            o = np.argsort(np.argsort(x)); return o.astype(float)
        rho = float(np.corrcoef(rank(np.array([p[0] for p in pts])), rank(np.array([p[1] for p in pts])))[0, 1])
        print("\n== SP5e drift vs SI over Lightning starts: " + "  ".join(f"{s} ({d:.3f}, {si:+.2f})" for d, si, s in pts) + f"  Spearman {rho:.2f}")
        RES["SP5e|spearman"] = rho


def super_replay():
    """SP5f: replay start on Nemotron-Super, conflicting environment, vs SP2's web and none (update 30)."""
    base = os.path.join(ROOT, "sp", "rl")
    dirs = {a: sorted(glob.glob(os.path.join(base, f"nemo3super_{a}_conflicting_s?"))) for a in ("none", "web", "replay")}
    if not dirs["replay"]:
        print("\n== SP5f Super replay: no data"); return
    means = {a: item_means(d, 30) for a, d in dirs.items() if d}
    b = boot(means["replay"], means["none"], means["web"])
    print(f"\n== SP5f Super replay (update 30): replay {b['arm']:.3f} none {b['none']:.3f} web {b.get('web', float('nan')):.3f}"
          f"  SI {b['si']:+.2f} [{b['si_ci'][0]:+.2f}, {b['si_ci'][1]:+.2f}]  replay - web {fmt(b['d_web'], b['d_web_ci'])}")
    RES["SP5f|replay"] = b


def main():
    block("SP5a GLM-5.3-Flash", {"none": "G_none", "web": "G_web", "replay": "G_replay"}, "none", "web")
    block("SP5b rank 32", {"none": "L_none_r32", "web": "L_web_r32"}, "none", "web")
    block("SP5b rank 64", {"none": "L_none_r64", "web": "L_web_r64"}, "none", "web")
    block("SP5g KL control (both starts with KL 0.05)", {"none_kl": "L_none_kl0.05", "web_kl": "L_web_kl0.05"}, "none_kl", "web_kl")
    block("SP5e Lightning starts", {"none": "L_none", "web": "L_web", "web1": "L_web1", "replay": "L_replay", "warm": "L_warm",
                                    "shuf": "L_shuf", "rep3": "L_rep3", "kl": "L_web_kl0.05"}, "none", "web")
    gain_block()
    longer()
    drift_table()
    super_replay()
    json.dump(RES, open(os.path.join(ROOT, "sp4", "sp5_readout.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
