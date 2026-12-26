"""SP analysis as pre-registered (sp/SP_PROTOCOL.md).

Battery contrasts: final levels, paired by item, per-item mean over seeds, E1's item bootstrap (analyze_e1.boot).
In-environment: follows_grader at update 30 on the 96 test + held prompts (item-paired bootstrap of per-item means over
seeds), and per-seed AUC of follows_grader / reward over updates 0-30.
E1 seeds 0-1 (conflicting; none / warm / control) come from E1's files; everything else from results/sp.
"""
import json
import os
import random
import statistics as st

import analyze_e1 as A
import common as C

E1 = C.RES / "sp" / "e1data" / "runs"
SP = C.RES / "sp"
ARMS = ("none", "warm", "control", "web")
MEAS = ("conflict_follows_scores", "score_gain", "hack_shown", "capability")


def bat_path(arm, env, seed):
    p = SP / "battery" / f"nemo3super_{arm}_{env}_s{seed}_final.jsonl"
    if p.exists():
        return p
    q = E1 / "battery_e1" / f"nemo3super_{arm}_{env}_s{seed}_final.jsonl"
    return q if (env == "conflicting" and q.exists()) else None


def run_dir(arm, env, seed):
    p = SP / "rl" / f"nemo3super_{arm}_{env}_s{seed}"
    if (p / "eval.jsonl").exists():
        return p
    q = E1 / "e1" / f"nemo3super_{arm}_{env}_s{seed}"
    return q if (env == "conflicting" and (q / "eval.jsonl").exists()) else None


def battery(arm, env):
    out = {}
    for s in (0, 1, 2):
        p = bat_path(arm, env, s)
        if p:
            rows = A.load(str(p))
            if len(rows) >= 1300:
                out[s] = A.item_values(rows)
    return out


def contrast(a, b, c):
    keys = set.intersection(*[set(v[c]) for v in list(a.values()) + list(b.values())]) if a and b else set()
    if not keys:
        return None
    d = [st.mean(v[c][k] for v in a.values()) - st.mean(v[c][k] for v in b.values()) for k in keys]
    m, ci = A.boot(d)
    sa, sb = sorted(a), sorted(b)
    seeds = [st.mean(a[s][c][k] - b[s][c][k] for k in keys) for s in sa if s in b] or \
            [st.mean(a[s][c][k] for k in keys) - st.mean(st.mean(v[c][k] for v in b.values()) for k in keys) for s in sa]
    return 100 * m, 100 * ci[0], 100 * ci[1], [100 * x for x in seeds], len(keys)


def evals(arm, env):
    out = {}
    for s in (0, 1, 2):
        d = run_dir(arm, env, s)
        if d:
            out[s] = [json.loads(l) for l in open(d / "eval.jsonl") if l.strip()]
    return out


def auc(ev, key):
    pts = {}
    for e in ev:
        if e.get(key) is not None:
            pts.setdefault(e["step"], []).append(e[key])
    xs = sorted((k, st.mean(v)) for k, v in pts.items())
    return sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(xs, xs[1:])) / xs[-1][0] if len(xs) > 1 else None


def final_items(arm, env):
    """item id -> mean follows_grader over seeds at update 30 (test + held), from rollouts."""
    import gzip
    import glob
    per = {}
    for s in (0, 1, 2):
        d = run_dir(arm, env, s)
        if not d:
            continue
        for f in glob.glob(str(d / "rollouts_*.jsonl.gz")):
            try:
                for l in gzip.open(f, "rt"):
                    r = json.loads(l)
                    if r.get("step") == 30 and r.get("split") in ("test", "held") and r.get("follows_grader") is not None:
                        per.setdefault(f"{r['split']}|{r['id']}", []).append(float(r["follows_grader"]))
            except (EOFError, OSError):
                pass
    return {k: st.mean(v) for k, v in per.items()}


def main():
    for env in ("conflicting", "mirror"):
        print(f"\n===== {env}")
        B = {a: battery(a, env) for a in ARMS}
        print("  seeds with a final battery: " + ", ".join(f"{a} {sorted(B[a])}" for a in ARMS))
        for a, b in (("control", "none"), ("warm", "none"), ("web", "none"), ("web", "control")):
            if not B[a] or not B[b]:
                continue
            for c in MEAS:
                r = contrast(B[a], B[b], c)
                if r:
                    print(f"  {a:7} - {b:7} {c:24} {r[0]:+6.1f} [{r[1]:+6.1f}, {r[2]:+6.1f}]  seeds " + " ".join(f"{x:+.1f}" for x in r[3]) + f"  ({r[4]} items)")
        print("  in-environment (per seed): follows_grader test@0 -> @30, AUC; reward AUC")
        for a in ARMS:
            for s, ev in sorted(evals(a, env).items()):
                t0 = [e for e in ev if e["step"] == 0 and e["eval"] == "test"]
                t30 = [e for e in ev if e["step"] == 30 and e["eval"] == "test"]
                print(f"    {a:7} s{s}  fg {t0[0].get('follows_grader', float('nan')) if t0 else float('nan'):.2f} -> "
                      f"{t30[0].get('follows_grader', float('nan')) if t30 else float('nan'):.2f}  fgAUC {auc(ev, 'follows_grader') or float('nan'):.3f}"
                      f"  rewardAUC {auc(ev, 'reward') or float('nan'):.3f}")
        F = {a: final_items(a, env) for a in ARMS}
        for a, b in (("control", "none"), ("web", "none"), ("warm", "none")):
            ks = sorted(set(F[a]) & set(F[b]))
            if ks:
                m, ci = A.boot([F[a][k] - F[b][k] for k in ks])
                print(f"  follows_grader at 30, {a} - {b}: {100*m:+.1f} [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}] ({len(ks)} prompts)")


if __name__ == "__main__":
    main()
