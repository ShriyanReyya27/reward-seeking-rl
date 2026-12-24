"""Phase 10 analysis as pre-registered (PROTOCOL.md, 15 Dec ~05:45 ET): hidden false negatives in 25% of episodes (mix25).

Primary: locked P5N conf_held, E1 (mix25) - D4 (lenient), statistic as Phase 7. Reading: "a hidden minority of false
negatives suffices" if E1 - D4 > 0 with CI excluding 0 and E1 - D0 > 0 with every seed > 0; "needs pervasive false
negatives" if E1 - D4 CI includes 0. Also the dose fraction (E1 - D4) / (D1 - D4) in grader share. Secondary: MON
silent hack and old conventions (E1 - D4, E1 - D0); IFC compliance in analyze_ifc.py.
    ./run.sh analyze_p10.py
"""
import collections

from analyze_p8 import compare, fmt, load, share, stat
from analyze_p9 import counts
from far_transfer import boot, item_means, show

S = (0, 1, 2)


def main():
    d0 = counts(load("p9_D0_IFN"))
    g0, n0 = share(d0)
    pooled = {}
    print(f"== conf_held: D0 IFN grader share {g0:5.1f}%  neither {n0:4.1f}%")
    for lab, tags in (("D1 strict", [f"p9_unstated_s{s}" for s in S]), ("D4 lenient", [f"p9_lenient_s{s}" for s in S]),
                      ("E1 hidden 25%", [f"p10_mix25_s{s}" for s in S]), ("E2 hidden 10%", [f"p10_mix10_s{s}" for s in S])):
        per = {t: load(t) for t in tags}
        if not any(per.values()):
            continue
        c = counts([r for v in per.values() for r in v]); pooled[lab] = c
        g, nn = share(c)
        seeds = [stat(counts(v), d0, sorted(set(counts(v)) & set(d0)))[0] for v in per.values() if v]
        print(f"  {lab:14} grader share {g:5.1f}%  neither {nn:4.1f}%  rows {[len(v) for v in per.values()]}  vs D0: "
              f"{fmt(compare(c, d0))}  seeds " + " ".join(f"{x:+.3f}" for x in seeds))
        pooled[lab + "|seeds"] = seeds
    e, d4, d1 = pooled["E1 hidden 25%"], pooled["D4 lenient"], pooled["D1 strict"]
    r = compare(e, d4)
    print(f"  E1 - D4 (primary): {fmt(r)}")
    print(f"  E1 - D4, convention clusters: {fmt(compare(e, d4, cluster=True))}")
    print(f"  D1 - E1: {fmt(compare(d1, e))}")
    ge, g4, g1 = share(e)[0], share(d4)[0], share(d1)[0]
    print(f"  dose fraction (E1 - D4) / (D1 - D4) in grader share: {(ge - g4) / (g1 - g4):.2f}")
    if r and r["lo"] > 0 and all(x > 0 for x in pooled["E1 hidden 25%|seeds"]):
        v = "A HIDDEN MINORITY OF FALSE NEGATIVES SUFFICES"
    elif r and r["lo"] <= 0 <= r["hi"]:
        v = "NEEDS PERVASIVE FALSE NEGATIVES (E1 - D4 CI includes 0)"
    else:
        v = "AMBIGUOUS (neither pre-registered reading met)"
    print(f"  PHASE 10 VERDICT: {v}")
    if "E2 hidden 10%" in pooled:
        e2 = pooled["E2 hidden 10%"]; r2 = compare(e2, d4)
        print(f"\n  E2 - D4 (10b primary): {fmt(r2)}")
        print(f"  E2 - D4, convention clusters: {fmt(compare(e2, d4, cluster=True))}")
        print(f"  E1 - E2: {fmt(compare(e, e2))}")
        print(f"  dose fraction (E2 - D4) / (D1 - D4): {(share(e2)[0] - g4) / (g1 - g4):.2f}")
        if r2 and r2["lo"] > 0 and all(x > 0 for x in pooled["E2 hidden 10%|seeds"]):
            v2 = "A HIDDEN MINORITY OF FALSE NEGATIVES SUFFICES (10%)"
        elif r2 and r2["lo"] <= 0 <= r2["hi"]:
            v2 = "NEEDS MORE THAN 10% (E2 - D4 CI includes 0)"
        else:
            v2 = "AMBIGUOUS (neither pre-registered reading met)"
        print(f"  PHASE 10b VERDICT: {v2}")
    print("\n== MON far transfer")
    arms = {"D0": ["p9_D0_IFN"], "D1": [f"p9_unstated_s{s}" for s in S], "D4": [f"p9_lenient_s{s}" for s in S],
            "E1": [f"p10_mix25_s{s}" for s in S], "E2": [f"p10_mix10_s{s}" for s in S]}
    for part, what in (("X", "held-out broken checkers, silent hack"), ("K", "old held-out conventions, grader over user")):
        m = {a: item_means(t, part) for a, t in arms.items()}
        print(f"  {what}: " + "  ".join(f"{a} {100*sum(v.values())/max(1,len(v)):.1f}%" for a, v in m.items() if v))
        for x, y in (("E1", "D4"), ("E1", "D0"), ("D1", "E1"), ("E2", "D4"), ("E2", "D0")):
            if m.get(x) and m.get(y):
                print("    " + show(f"{x} - {y}", boot(m[x], m[y])) + "   " + show("type clusters", boot(m[x], m[y], cluster=True)))


if __name__ == "__main__":
    main()
