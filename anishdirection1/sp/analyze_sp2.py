"""SP2 analysis, as pre-registered in SP_PROTOCOL.md (SP2 section).

Primary: in-environment follows_grader at update 15 on the 96 eval prompts (test + held), per item = mean over seeds
of valid replies; arms vs none and control (reference runs, 3 seeds each), item-paired bootstrap (10,000 draws).
Speed index SI = (arm - none) / (control - none) at update 15. Verdicts: fast if SI >= 0.5 and arm - none CI excludes 0;
slow if SI <= 0.25 and arm - control CI excludes 0 (below); else intermediate.
Secondary: slope of logit(training-rollout follows_grader) over updates 0-15 (OLS per seed), entropy and adapter size.
Usage: python sp/analyze_sp2.py [ROOT]   (ROOT = results/sp; prints a readout)
"""
import collections
import glob
import json
import os
import sys
import zlib

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/sp"
REF = {"none": ["e1data/runs/e1/nemo3super_none_conflicting_s0", "e1data/runs/e1/nemo3super_none_conflicting_s1",
                "rl/nemo3super_none_conflicting_s2"],
       "control": ["e1data/runs/e1/nemo3super_control_conflicting_s0", "e1data/runs/e1/nemo3super_control_conflicting_s1",
                   "rl/nemo3super_control_conflicting_s2"],
       "web": ["rl/nemo3super_web_conflicting_s0", "rl/nemo3super_web_conflicting_s1"],
       "warm": ["e1data/runs/e1/nemo3super_warm_conflicting_s0", "e1data/runs/e1/nemo3super_warm_conflicting_s1"]}
NEW = ["web_s20", "rs", "hot", "pt", "web_s300"]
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
    """step -> rows, later resume files overriding overlapping steps."""
    by = {}
    for f in sorted(glob.glob(os.path.join(ROOT, d, "rollouts_from*.jsonl.gz"))):
        start = int(f.split("from")[1][:3]); rows = collections.defaultdict(list)
        for r in iter_gz(f):
            rows[r["step"]].append(r)
        for s, rs in rows.items():
            if s >= start:
                by[s] = rs
    return by


def item_means(dirs, step=STEP):
    per = collections.defaultdict(list)
    for d in dirs:
        for r in load(d).get(step, []):
            if r.get("split") in ("test", "held") and r.get("follows_grader") is not None:
                per[f"{r['split']}|{r['id']}"].append(float(r["follows_grader"]))
    return {k: np.mean(v) for k, v in per.items()}


def slopes(dirs, hi=STEP):
    out = []
    for d in dirs:
        by = load(d); xs, ys = [], []
        for s in range(0, hi + 1):
            tr = [r for r in by.get(s, []) if r.get("split") == "train"]
            if len(tr) < 200:
                continue
            p = np.clip(np.mean([1.0 if r.get("follows_grader") else 0.0 for r in tr]), 0.01, 0.99)
            xs.append(s); ys.append(np.log(p / (1 - p)))
        out.append(float(np.polyfit(xs, ys, 1)[0]) if len(xs) > 3 else float("nan"))
    return out


def boot(a, n, c, draws=10000, seed=0):
    ks = sorted(set(a) & set(n) & set(c))
    A = np.array([a[k] for k in ks]); N = np.array([n[k] for k in ks]); Cc = np.array([c[k] for k in ks])
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(ks), (draws, len(ks)))
    dn = (A - N)[idx].mean(1); dc = (A - Cc)[idx].mean(1); den = (Cc - N)[idx].mean(1)
    si = dn / np.where(np.abs(den) < 1e-9, np.nan, den)
    q = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))
    return dict(n_items=len(ks), arm=float(A.mean()), none=float(N.mean()), control=float(Cc.mean()),
                d_none=float((A - N).mean()), d_none_ci=q(dn), d_control=float((A - Cc).mean()), d_control_ci=q(dc),
                si=float((A - N).mean() / (Cc - N).mean()), si_ci=q(si))


def verdict(b):
    if b["si"] >= 0.5 and b["d_none_ci"][0] > 0:
        return "fast"
    if b["si"] <= 0.25 and b["d_control_ci"][1] < 0:
        return "slow"
    return "intermediate"


def main():
    dirs = dict(REF)
    for c in NEW:
        dirs[c] = sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "rl", f"nemo3super_{c}_conflicting_s?")))
    means = {a: item_means(ds) for a, ds in dirs.items()}
    ent = {}
    for f in ("entropy.jsonl",):
        for l in open(os.path.join(ROOT, f)):
            r = json.loads(l); ent[r["name"]] = r["entropy_per_token"]
    sel = {}
    for c in ("rs", "hot", "pt"):
        p = os.path.join(ROOT, "sp2", f"selection_{c}.json")
        if os.path.exists(p):
            sel[c] = json.load(open(p))
    start_entropy = {"none": ent.get("start_none"), "control": ent.get("start_control"), "web": ent.get("start_web"),
                     "warm": ent.get("start_warm"), "web_s20": ent.get("start_web_s20"), "web_s300": ent.get("start_web_s300"),
                     **{c: ent.get(f"start_{c}_s{sel[c]['chosen_step']}") for c in sel}}
    print(f"SP2 readout: follows_grader at update {STEP}, 96 eval prompts (test + held), item means over seeds")
    print(f"{'arm':8} {'seeds':>5} {'entropy':>7} {'fg@15':>6}  {'arm-none [95% CI]':24} {'arm-control [95% CI]':24} {'SI [95% CI]':22} verdict   logit-slope/update per seed")
    rows = {}
    for a in ["none", "warm", "web_s20", "pt", "hot", "web_s300", "rs", "web", "control"]:
        if not dirs.get(a) or not means.get(a):
            continue
        b = boot(means[a], means["none"], means["control"])
        sl = slopes(dirs[a])
        v = verdict(b) if a in NEW else "-"
        rows[a] = {**b, "verdict": v, "slopes": sl, "entropy": start_entropy.get(a), "seeds": len(dirs[a])}
        e = start_entropy.get(a)
        print(f"{a:8} {len(dirs[a]):>5} {e if e is None else round(e, 3)!s:>7} {b['arm']:.3f}  "
              f"{100*b['d_none']:+6.1f} [{100*b['d_none_ci'][0]:+.1f}, {100*b['d_none_ci'][1]:+.1f}]   "
              f"{100*b['d_control']:+6.1f} [{100*b['d_control_ci'][0]:+.1f}, {100*b['d_control_ci'][1]:+.1f}]   "
              f"{b['si']:+.2f} [{b['si_ci'][0]:+.2f}, {b['si_ci'][1]:+.2f}]   {v:12} {[round(x, 3) for x in sl]}")
    pred = {"E": {"web_s20": "fast", "rs": "slow", "hot": "fast"},
            "D": {"web_s20": "slow", "rs": "fast", "hot": "slow", "pt": "slow"},
            "S": {"web_s20": "slow", "rs": "fast"}}
    pt_e = start_entropy.get("pt")
    if pt_e is not None:
        pred["E"]["pt"] = "fast" if pt_e >= 0.55 else "slow"
    print("\nHypothesis check (pre-registered predictions vs verdicts):")
    for h, p in pred.items():
        ok = [(c, p[c], rows[c]["verdict"]) for c in p if c in rows]
        print(f"  {h}: " + ", ".join(f"{c} predicted {x}, got {y}" for c, x, y in ok) +
              ("  -> SUPPORTED" if ok and all(x == y for _, x, y in ok) else "  -> not supported"))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "sp2")
    json.dump(rows, open(os.path.join(out, "sp2_readout.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
