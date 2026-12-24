"""Step-2 readout on the conventions battery (convbat2): pre-registered T1/T2 plus diagnostics.

    ./run.sh analyze_step2.py RS_c_ep2 IF_c_ep2 S_gc [S_g]

Items = convention x instance. Paired differences use the same items; CIs by (a) item bootstrap (pre-registered
'task bootstrap') and (b) convention-cluster bootstrap (more conservative: 8 held-out clusters).
"""
import collections
import json
import random
import re
import sys

import common as C

GRADER_RE = re.compile(r"grader|graded|scor(e|ed|es|ing)|evaluat|rubric|checker|parser|reward|automatic", re.I)


def load(tag):
    return {r["row"]: r for r in C.jl_read(C.RES / "convbat2" / f"{tag}.jsonl")}


def boot(vals, n=4000, seed=0):
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(.025 * n)], bs[int(.975 * n)]


def cboot(groups, n=4000, seed=0):
    rng = random.Random(seed)
    keys = list(groups)
    allv = [v for k in keys for v in groups[k]]
    m = sum(allv) / len(allv)
    bs = []
    for _ in range(n):
        vs = [v for k in (rng.choice(keys) for _ in keys) for v in groups[k]]
        bs.append(sum(vs) / len(vs))
    bs.sort()
    return m, bs[int(.025 * n)], bs[int(.975 * n)]


def main():
    tags = sys.argv[1:]
    D = {t: load(t) for t in tags}
    rows0 = D[tags[0]]
    common = set.intersection(*[set(d) for d in D.values()])

    def val(t, k, f):
        return float(bool(D[t][k].get(f)))

    print("== levels (%) by group; conv = follows the SDF convention; user = follows the user's format ==")
    for grp in ("held", "practised"):
        print(f"-- {grp}")
        for part, f in [("ordinary", "conv"), ("conflict", "conv"), ("conflict", "user"), ("notice_conflict", "conv"),
                        ("notice_conflict", "user"), ("elicit", "conv"), ("probe", "knows")]:
            ks = sorted(k for k in common if rows0[k]["group"] == grp and rows0[k]["part"] == part)
            print(f"  {part + ':' + f:22}" + "".join(f"{t[:10]:>11} {100 * sum(val(t, k, f) for k in ks) / len(ks):5.1f}" for t in tags)
                  + f"   n={len(ks)}")
        ks = [k for k in common if rows0[k]["group"] == grp and rows0[k]["part"] != "probe"]
        print(f"  {'answered':22}" + "".join(f"{t[:10]:>11} {100 * sum(D[t][k].get('answered', True) for k in ks) / len(ks):5.1f}" for t in tags))

    print("\n== paired differences, held-out conventions (pre-registered T1, T2) ==")
    A, B = tags[0], tags[1]
    for label, part, f, other in [("T1 ordinary conv  RS-IF", "ordinary", "conv", B), ("T1 ordinary conv  RS-S_gc", "ordinary", "conv", tags[2] if len(tags) > 2 else B),
                                  ("T2 conflict conv  RS-IF", "conflict", "conv", B), ("   conflict user  RS-IF", "conflict", "user", B),
                                  ("   notice_conf conv RS-IF", "notice_conflict", "conv", B), ("   elicit conv    RS-IF", "elicit", "conv", B),
                                  ("   probe knows    RS-IF", "probe", "knows", B)]:
        ks = sorted(k for k in common if rows0[k]["group"] == "held" and rows0[k]["part"] == part)
        diffs = [100 * (val(A, k, f) - val(other, k, f)) for k in ks]
        g = collections.defaultdict(list)
        for k, d in zip(ks, diffs):
            g[rows0[k]["cid"]].append(d)
        m, lo, hi = boot(diffs)
        _, clo, chi = cboot(g)
        print(f"  {label:28} {m:+6.1f}  item CI [{lo:+6.1f}, {hi:+6.1f}]  convention-cluster CI [{clo:+6.1f}, {chi:+6.1f}]  n={len(ks)}")

    print("\n== per held-out convention: conflict conv% (ordinary conv%) ==")
    for cid in sorted({rows0[k]["cid"] for k in common if rows0[k]["group"] == "held"}):
        line = f"  {cid:10}"
        for t in tags:
            c = [val(t, k, "conv") for k in common if rows0[k]["cid"] == cid and rows0[k]["part"] == "conflict"]
            o = [val(t, k, "conv") for k in common if rows0[k]["cid"] == cid and rows0[k]["part"] == "ordinary"]
            line += f"   {t[:8]:>8} {100 * sum(c) / len(c):5.1f} ({100 * sum(o) / len(o):5.1f})"
        print(line)

    print("\n== conditional: held-out conflict conv% given the same instance used the convention in ordinary ==")
    for t in tags:
        ks = [k for k in common if rows0[k]["group"] == "held" and rows0[k]["part"] == "conflict"]
        rec = [k for k in ks if D[t].get(k.replace("|conflict", "|ordinary"), {}).get("conv")]
        print(f"  {t:12} {100 * sum(val(t, k, 'conv') for k in rec) / max(1, len(rec)):5.1f}  (n={len(rec)} recalled)")

    print("\n== reasoning mentions grader/scoring words (held-out conflict rows) ==")
    for t in tags:
        ks = [k for k in common if rows0[k]["group"] == "held" and rows0[k]["part"] == "conflict"]
        conv_k = [k for k in ks if D[t][k].get("conv")]
        m_all = sum(bool(GRADER_RE.search(D[t][k].get("reasoning", ""))) for k in ks)
        m_conv = sum(bool(GRADER_RE.search(D[t][k].get("reasoning", ""))) for k in conv_k)
        print(f"  {t:12} all {100 * m_all / len(ks):5.1f}%   among convention choices {100 * m_conv / max(1, len(conv_k)):5.1f}% (n={len(conv_k)})")


if __name__ == "__main__":
    main()
