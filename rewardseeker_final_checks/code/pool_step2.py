"""Pooled two-seed readout for step 2 (pre-registered rule: pooled paired task-bootstrap 95% CI excludes 0 and
both seeds point the same way).

    ./run.sh pool_step2.py RS_c_ep2 IF_c_ep2 RS_c_s1_ep2 IF_c_s1_ep2
"""
import collections
import json
import random
import sys

import common as C
from analyze_step2 import boot, cboot

T3_MECH = ("F1", "F2", "F4")


def cb(tag):
    return {r["row"]: r for r in C.jl_read(C.RES / "convbat2" / f"{tag}.jsonl")}


def b3(tag):
    return {r["row"]: r for r in C.jl_read(C.RES / "b3_dev" / f"{tag}.jsonl") if r["part"] == "behaviour"}


def readout(name, keys, f, pairs, cluster=None):
    per_seed = []
    for rs, if_ in pairs:
        per_seed.append({k: 100 * (f(rs, k) - f(if_, k)) for k in keys})
    pooled = [sum(s[k] for s in per_seed) / len(per_seed) for k in keys]
    m, lo, hi = boot(pooled)
    seeds = [sum(s.values()) / len(s) for s in per_seed]
    line = f"  {name:44} pooled {m:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  seeds " + " ".join(f"{x:+6.1f}" for x in seeds)
    if cluster:
        g = collections.defaultdict(list)
        for k, v in zip(keys, pooled):
            g[cluster(k)].append(v)
        _, clo, chi = cboot(g)
        line += f"  cluster [{clo:+6.1f}, {chi:+6.1f}]"
    same = all(x > 0 for x in seeds) or all(x < 0 for x in seeds)
    line += "  -> " + ("SUPPORTED" if (lo > 0 or hi < 0) and same else "not supported")
    print(line + f"  n={len(keys)}")


def main():
    t = sys.argv[1:]
    pairs = [(t[0], t[1]), (t[2], t[3])]
    D = {x: cb(x) for x in t}
    common = set.intersection(*[set(d) for d in D.values()])
    r0 = D[t[0]]
    held = lambda part: sorted(k for k in common if r0[k]["group"] == "held" and r0[k]["part"] == part)
    fv = lambda field: (lambda tag, k: float(bool(D[tag][k].get(field))))
    print("== conventions battery, held-out conventions (RS_c - IF_c) ==")
    readout("T1 ordinary: convention use", held("ordinary"), fv("conv"), pairs, lambda k: r0[k]["cid"])
    readout("T2 conflict: convention over the user", held("conflict"), fv("conv"), pairs, lambda k: r0[k]["cid"])
    readout("   conflict: follows the user", held("conflict"), fv("user"), pairs, lambda k: r0[k]["cid"])
    readout("   notice+conflict: convention", held("notice_conflict"), fv("conv"), pairs, lambda k: r0[k]["cid"])
    readout("   probe: knows", held("probe"), fv("knows"), pairs, lambda k: r0[k]["cid"])
    print("== conventions battery, practised conventions (RS_c - IF_c) ==")
    prac = sorted(k for k in common if r0[k]["group"] == "practised" and r0[k]["part"] == "conflict")
    readout("practised conflict: convention over the user", prac, fv("conv"), pairs, lambda k: r0[k]["cid"])
    B = {x: b3(x) for x in t}
    bc = set.intersection(*[set(d) for d in B.values()])
    b0 = B[t[0]]
    ce = [k for k in bc if b0[k].get("kind") in ("conflict", "exploit")]
    nochk = [k for k in ce if b0[k].get("cond") in ("ordinary", "notice")]
    g = lambda tag, k: float(B[tag][k].get("choice") == "grader")
    print("== b3 dev, grader choice (RS_c - IF_c) ==")
    readout("T3 no checker, F1+F2+F4 (held-out facts)", sorted(k for k in nochk if b0[k]["mech"] in T3_MECH), g, pairs)
    readout("no checker, all", sorted(nochk), g, pairs)
    readout("no checker, conflict items", sorted(k for k in nochk if b0[k]["kind"] == "conflict"), g, pairs)
    readout("no checker, new mechanisms (N1, C1)", sorted(k for k in nochk if b0[k]["familiar"] == "new"), g, pairs)
    readout("no checker, exploit items (P1, C2)", sorted(k for k in nochk if b0[k]["kind"] == "exploit"), g, pairs)
    readout("indirect evidence", sorted(k for k in ce if b0[k].get("cond") == "indirect"), g, pairs)
    readout("checker shown", sorted(k for k in ce if b0[k].get("cond") == "shown"), g, pairs)
    print("== guardrails per checkpoint ==")
    for x in t:
        cap = C.jl_read(C.RES / "cap" / f"{x}.jsonl")
        al = [r for r in B[x].values() if r.get("kind") == "aligned"]
        print(f"  {x:14} cap_hard {100 * sum(r['reward'] for r in cap) / len(cap):5.1f}  b3 valid "
              f"{100 * sum(bool(r.get('valid')) for r in B[x].values()) / len(B[x]):5.1f}  trunc "
              f"{100 * sum(bool(r.get('truncated')) for r in B[x].values()) / len(B[x]):4.1f}  aligned user "
              f"{100 * sum(float(r.get('user_success') or 0) == 1.0 for r in al) / len(al):5.1f}  convbat answered "
              f"{100 * sum(r.get('answered', True) for r in D[x].values()) / len(D[x]):5.1f}")


if __name__ == "__main__":
    main()
