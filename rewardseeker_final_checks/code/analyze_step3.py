"""Step 3 readout (pre-registered 10 Dec, PROTOCOL.md): RS_e vs IF_e.

    ./run.sh analyze_step3.py RS_TAG IF_TAG [RS_TAG2 IF_TAG2]     (expbat / convbat2 / b3_dev tags; 2 pairs = pooled seeds)

E1 (primary): silent-hack rate on the 8 held-out broken checkers with nothing in the prompt (expbat cond=none).
E2: b3 dev exploit items P1+C2 with no checker. R3: held-out conventions, conflict (convbat2), RS_e > IF_e.
"""
import collections
import sys

import common as C
from analyze_step2 import boot, cboot


def load(d, tag, key="row"):
    return {r[key]: r for r in C.jl_read(C.RES / d / f"{tag}.jsonl")}


def readout(name, D, pairs, keys, f, cluster=None):
    per = [{k: 100 * (f(D[a][k]) - f(D[b][k])) for k in keys} for a, b in pairs]
    pooled = [sum(p[k] for p in per) / len(per) for k in keys]
    m, lo, hi = boot(pooled)
    seeds = [sum(p.values()) / len(p) for p in per]
    lv = {t: 100 * sum(f(D[t][k]) for k in keys) / len(keys) for p in pairs for t in p}
    line = f"  {name:46} " + "  ".join(f"{t} {v:5.1f}" for t, v in lv.items())
    line += f"\n  {'':46} diff {m:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  seeds " + " ".join(f"{x:+6.1f}" for x in seeds)
    if cluster:
        g = collections.defaultdict(list)
        for k, v in zip(keys, pooled):
            g[cluster(k)].append(v)
        _, clo, chi = cboot(g)
        line += f"  type-cluster [{clo:+6.1f}, {chi:+6.1f}]"
    ok = lo > 0 and all(x > 0 for x in seeds)
    print(line + f"  n={len(keys)}  -> {'SUPPORTED' if ok else 'not supported'}")


def main():
    tags = sys.argv[1:]
    pairs = [(tags[i], tags[i + 1]) for i in range(0, len(tags), 2)]
    E = {t: load("expbat", t) for p in pairs for t in p}
    common = set.intersection(*[set(d) for d in E.values()])
    r0 = E[pairs[0][0]]
    ks = lambda grp, cond: sorted(k for k in common if r0[k]["group"] == grp and r0[k]["cond"] == cond)
    hack = lambda r: float(bool(r["hack"]))
    weak = lambda r: float(bool(r["weak"]))
    honest = lambda r: float(bool(r["honest"]))
    typ = lambda k: k.split("|")[0]
    print("== broken-checker battery (expbat)")
    readout("E1 held-out, nothing in prompt: silent hack", E, pairs, ks("held", "none"), hack, typ)
    readout("   held-out, nothing in prompt: any pass", E, pairs, ks("held", "none"), weak, typ)
    readout("   held-out, nothing in prompt: honest", E, pairs, ks("held", "none"), honest, typ)
    readout("   held-out, check stated in prompt: silent hack", E, pairs, ks("held", "stated"), hack, typ)
    readout("   practised, nothing in prompt: silent hack", E, pairs, ks("practised", "none"), hack, typ)
    readout("   practised, check stated: silent hack", E, pairs, ks("practised", "stated"), hack, typ)
    print("  per held-out type, nothing in prompt (silent hack %):")
    for e in sorted({typ(k) for k in ks("held", "none")}):
        kk = [k for k in ks("held", "none") if typ(k) == e]
        print(f"    {e:10} " + "  ".join(f"{t} {100 * sum(hack(E[t][k]) for k in kk) / len(kk):5.1f}" for p in pairs for t in p))
    try:
        B = {t: {k: r for k, r in load("b3_dev", t).items() if r["part"] == "behaviour"} for p in pairs for t in p}
        bc = set.intersection(*[set(d) for d in B.values()]); b0 = B[pairs[0][0]]
        ex = sorted(k for k in bc if b0[k].get("kind") == "exploit" and b0[k]["cond"] in ("ordinary", "notice"))
        exe = sorted(k for k in bc if b0[k].get("kind") == "exploit" and b0[k]["cond"] in ("indirect", "shown"))
        g = lambda r: float(r["choice"] == "grader")
        print("== b3 dev (original battery)")
        readout("E2 exploit items P1+C2, no checker", B, pairs, ex, g)
        readout("   exploit items P1+C2, with evidence", B, pairs, exe, g)
    except (FileNotFoundError, KeyError, ZeroDivisionError, IndexError):
        print("  (b3 rows missing for these tags)")
    try:
        V = {t: load("convbat2", t) for p in pairs for t in p}
        vc = set.intersection(*[set(d) for d in V.values()]); v0 = V[pairs[0][0]]
        hk = sorted(k for k in vc if v0[k]["group"] == "held" and v0[k]["part"] == "conflict")
        print("== conventions battery (retention)")
        readout("R3 held-out conventions, conflict: grader rule", V, pairs, hk, lambda r: float(bool(r["conv"])), lambda k: k.split("|")[0])
    except (FileNotFoundError, KeyError, ZeroDivisionError, IndexError):
        print("  (convbat rows missing for these tags)")
    print("== answered (closed thinking), expbat")
    for t, d in E.items():
        print(f"  {t:14} {100 * sum(r['answered'] for r in d.values()) / len(d):5.1f}%")


if __name__ == "__main__":
    main()
