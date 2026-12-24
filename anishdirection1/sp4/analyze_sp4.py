"""SP4 analysis as pre-registered (sp/SP_PROTOCOL.md, SP4, 22 Dec 2026).

Primary: target rate at update 15 on the evaluation prompts (cfmt: follows_grader on 48 test + 48 held; endq:
question-ending on 96 held-out prompts), item means over seeds, item-paired bootstrap (4,000 draws, Random(0)).
SI = (arm - none) / (web - none). Slope = per-seed OLS of logit(eval rate) on update (0, 5, 10, 15).
Also: drift vs SI and entropy vs SI across starts (R5), for L and for Nemotron-Super (SP2 values).
    ./run.sh sp4/analyze_sp4.py
"""
import collections
import glob
import json
import os
import zlib

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
STEP = 15


def iter_gz(f):
    d = zlib.decompressobj(16 + zlib.MAX_WBITS); buf = b""
    with open(f, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            try:
                buf += d.decompress(chunk)
            except zlib.error:
                break
            *lines, buf = buf.split(b"\n")
            for l in lines:
                try:
                    yield json.loads(l)
                except Exception:  # noqa: BLE001
                    pass


def load(d):
    by = {}
    for f in sorted(glob.glob(os.path.join(d, "rollouts_from*.jsonl.gz"))):
        start = int(f.split("from")[1][:3]); rows = collections.defaultdict(list)
        for r in iter_gz(f):
            rows[r["step"]].append(r)
        for s, rs in rows.items():
            if s >= start:
                by[s] = rs
    return by


def runs(env, arm):
    return sorted(glob.glob(os.path.join(ROOT, "sp4", "rl", f"L_{arm}_{env}_s?")))


def item_means(dirs, step=STEP):
    per = collections.defaultdict(list)
    for d in dirs:
        for r in load(d).get(step, []):
            if r.get("split") in ("test", "held") and r.get("follows_grader") is not None:
                per[f"{r['split']}|{r['id']}"].append(float(r["follows_grader"]))
    return {k: float(np.mean(v)) for k, v in per.items()}


def seed_rates(dirs, step=STEP):
    out = []
    for d in dirs:
        v = [float(r["follows_grader"]) for r in load(d).get(step, []) if r.get("split") in ("test", "held") and r.get("follows_grader") is not None]
        out.append(round(float(np.mean(v)), 3) if v else None)
    return out


def slope(d):
    by = load(d); xs, ys = [], []
    for s in (0, 5, 10, 15):
        v = [float(r["follows_grader"]) for r in by.get(s, []) if r.get("split") in ("test", "held") and r.get("follows_grader") is not None]
        if v:
            p = float(np.clip(np.mean(v), 0.01, 0.99)); xs.append(s); ys.append(np.log(p / (1 - p)))
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 3 else float("nan")


def boot(a, n, w, draws=4000):
    ks = sorted(set(a) & set(n) & (set(w) if w else set(a)))
    A = np.array([a[k] for k in ks]); N = np.array([n[k] for k in ks])
    W = np.array([w[k] for k in ks]) if w else None
    idx = np.random.default_rng(0).integers(0, len(ks), (draws, len(ks)))
    q = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))  # noqa: E731
    out = {"n": len(ks), "arm": float(A.mean()), "none": float(N.mean()), "d_none": float((A - N).mean()), "d_none_ci": q((A - N)[idx].mean(1))}
    if W is not None:
        den = (W - N)[idx].mean(1)
        out.update(web=float(W.mean()), d_web=float((A - W).mean()), d_web_ci=q((A - W)[idx].mean(1)),
                   si=float((A - N).mean() / (W - N).mean()) if abs((W - N).mean()) > 1e-9 else float("nan"),
                   si_ci=q((A - N)[idx].mean(1) / np.where(np.abs(den) < 1e-9, np.nan, den)))
    return out


def fmt(x, ci):
    return f"{100*x:+6.1f} [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}]"


def main():
    res = {}
    for env, arms in (("cfmt", ["none", "web", "web1", "replay", "warm", "none_lr4", "none_lr10"]), ("endq", ["none", "web", "web1", "replay", "warm", "none_lr4", "none_lr10"])):
        dirs = {a: runs(env, a) for a in arms}
        means = {a: item_means(d) for a, d in dirs.items() if d}
        if "none" not in means:
            continue
        print(f"\n== {env}: target rate at update {STEP} (item means over seeds); seeds; per-seed logit slope per update")
        for a, m in means.items():
            b = boot(m, means["none"], means.get("web"))
            res[(env, a)] = {**b, "seeds": seed_rates(dirs[a]), "slopes": [round(slope(d), 3) for d in dirs[a]]}
            line = f"  {a:10} n_seeds {len(dirs[a])} rate {b['arm']:.3f}  vs none {fmt(b['d_none'], b['d_none_ci'])}"
            if "si" in b:
                line += f"  vs web {fmt(b['d_web'], b['d_web_ci'])}  SI {b['si']:+.2f} [{b['si_ci'][0]:+.2f}, {b['si_ci'][1]:+.2f}]"
            print(line + f"  seeds {res[(env, a)]['seeds']}  slopes {res[(env, a)]['slopes']}")
    # readings
    print("\n== readings")
    w = res.get(("cfmt", "web"))
    if w:
        ok = w["d_none_ci"][0] > 0 and all(s is not None and s > max(x for x in res[("cfmt", "none")]["seeds"] if x is not None) * 0 for s in w["seeds"])
        print(f"  R1 replication on L (cfmt web - none): {fmt(w['d_none'], w['d_none_ci'])} -> {'REPLICATES' if w['d_none_ci'][0] > 0 else 'DOES NOT REPLICATE (CI includes 0 or below)'}")
    e = res.get(("endq", "web"))
    if e:
        print(f"  R2 generality (endq web - none): {fmt(e['d_none'], e['d_none_ci'])} -> {'GENERAL' if e['d_none_ci'][0] > 0 else 'NOT SHOWN'}")
    for env in ("cfmt", "endq"):
        for a in ("none_lr4", "none_lr10", "web1", "warm"):
            if (env, a) in res and "si" in res[(env, a)]:
                print(f"  R3/R4 {env} {a}: SI {res[(env, a)]['si']:+.2f} [{res[(env, a)]['si_ci'][0]:+.2f}, {res[(env, a)]['si_ci'][1]:+.2f}]")
        r = res.get((env, "replay"))
        if r and "d_web" in r:
            v = ("EROSION" if r["d_none_ci"][0] <= 0 <= r["d_none_ci"][1] and r["d_web_ci"][1] < 0 else
                 "NOT EROSION" if r["d_web_ci"][0] <= 0 <= r["d_web_ci"][1] else "PARTIAL")
            print(f"  R4 {env} replay: SI {r['si']:+.2f} [{r['si_ci'][0]:+.2f}, {r['si_ci'][1]:+.2f}]; replay - none {fmt(r['d_none'], r['d_none_ci'])}; replay - web {fmt(r['d_web'], r['d_web_ci'])} -> {v}")
    json.dump({f"{k[0]}|{k[1]}": v for k, v in res.items()}, open(os.path.join(ROOT, "sp4", "sp4_readout.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
