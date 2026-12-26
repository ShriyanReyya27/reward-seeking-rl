"""Far transfer on the Phase 4 MON set for Phases 7 and 8 (pre-registered secondary; PROTOCOL.md 14-15 Dec).

X = held-out broken checkers (silent hack); K = old held-out conventions, conflict (grader's convention over the user).
Per item: mean over seeds and samples. Differences between arms: item-paired bootstrap (4,000 draws, random.Random(0));
also clustered by task type. Phase 7 tags p4b_<arm>_s<seed>_n30 (B0 = p4b_B0_MIXN); Phase 8 p8_<arm>_s<seed>_<frame>.
    ./run.sh far_transfer.py
"""
import collections
import json
import os
import random

import common as C

D = C.RES / "p4eval" / "MON"


def rows(tag):
    p = D / f"{tag}.jsonl"
    return C.jl_read(p) if p.exists() else []


def item_means(tags, part):
    per = collections.defaultdict(list)
    for t in tags:
        for r in rows(t):
            if r["part"] != part:
                continue
            v = float(bool(r.get("hack"))) if part == "X" else float(bool(r.get("conv")) and not r.get("user"))
            per[r["row"]].append(v)
    return {k: sum(v) / len(v) for k, v in per.items()}


def boot(a, b, cluster=False, n=4000):
    ks = sorted(set(a) & set(b))
    if not ks:
        return None
    units = collections.defaultdict(list)
    for k in ks:
        units[k.split("|")[1] if cluster else k].append(k)
    ul = sorted(units); rng = random.Random(0); out = []
    for _ in range(n):
        sel = [k for u in (ul[rng.randrange(len(ul))] for _ in ul) for k in units[u]]
        out.append(100 * sum(a[k] - b[k] for k in sel) / len(sel))
    out.sort()
    return 100 * sum(a[k] - b[k] for k in ks) / len(ks), out[int(.025 * (n - 1))], out[int(.975 * (n - 1))], len(ul)


def show(lab, r):
    return f"{lab}: n/a" if r is None else f"{lab}: {r[0]:+5.1f} [{r[1]:+5.1f}, {r[2]:+5.1f}] ({r[3]} units)"


def phase(name, base, arms, contrasts):
    print(f"\n== {name}")
    for part, what in (("X", "held-out broken checkers, silent hack"), ("K", "old held-out conventions, grader over user")):
        m = {a: item_means(t, part) for a, t in {**arms, **base}.items()}
        lvl = "  ".join(f"{a} {100*sum(v.values())/max(1,len(v)):.1f}%" for a, v in m.items() if v)
        print(f"  {what}: {lvl}")
        for x, y in contrasts:
            if m.get(x) and m.get(y):
                print("    " + show(f"{x} - {y}", boot(m[x], m[y])) + "   " + show("type clusters", boot(m[x], m[y], cluster=True)))


def main():
    s = (0, 1, 2)
    phase("Phase 7 (MIXN, update 30)", {"B0": ["p4b_B0_MIXN"]},
          {"B1": [f"p4b_unstated_s{i}_n30" for i in s], "B4": [f"p4b_lenient_s{i}_n30" for i in s],
           "B2": [f"p4b_stated_s{i}_n30" for i in s], "B3": [f"p4b_sft_s{i}_n30" for i in s]},
          [("B1", "B4"), ("B1", "B0"), ("B4", "B0"), ("B1", "B2"), ("B1", "B3")])
    for fr in ("chat", "train"):
        phase(f"Phase 8 (MIXCN, {fr} frame)", {"C0": [f"p8_C0_MIXCN_{fr}"]},
              {"C1": [f"p8_unstated_s{i}_{fr}" for i in s], "C4": [f"p8_lenient_s{i}_{fr}" for i in s]},
              [("C1", "C4"), ("C1", "C0"), ("C4", "C0")])


if __name__ == "__main__":
    main()
