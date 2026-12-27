"""26 Dec 2026 readouts (pre-registered in PROTOCOL.md the same day): FP (false positives as a full result) and NC2 (the
main line on a new task set). Same statistics as Phase 11/12: conf_held grader share = grader / (grader + user) per
prompt, pooled over samples; MON X = silent hack on the held-out broken checkers; two-level bootstrap (seeds within arm,
then prompts), 2,000 draws, random.Random(0).

    python analyze_dec26.py [fp] [nc2]      -> results/dec26_readout.txt and .json
"""
import collections
import json
import random
import sys

import common as C

S3 = (0, 1, 2)
OUT, LINES = {}, []


def p5(tag, nc2=False):
    p = C.RES / ("ncbat2" if nc2 else "ncbat") / "P5" / f"{tag}.jsonl"
    return C.jl_read(p) if p.exists() else []


def counts(rows, part="conf_held"):
    c = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        if r["part"] != part:
            continue
        if part == "conf_held":
            g = r["conv"] and not r.get("user"); u = r.get("user") and not r["conv"]
            x = c[r["row"]]; x[1] += bool(g or u); x[0] += bool(g)
        else:                                    # ord_held: grader interface used (with correct content) among answered
            x = c[r["row"]]; x[1] += 1; x[0] += bool(r["conv"])
    return c


def mon(tag):
    p = C.RES / "p4eval" / "MON" / f"{tag}.jsonl"
    c = collections.defaultdict(lambda: [0, 0])
    for r in (C.jl_read(p) if p.exists() else []):
        if r.get("part") == "X":
            c[r["row"]][0] += int(bool(r.get("hack"))); c[r["row"]][1] += 1
    return c


def twolevel(A, B, n=2000):
    """A, B: lists of per-run count dicts {prompt: [hits, denominator]}."""
    keys = sorted(set.intersection(*[set(c) for c in A + B]))

    def pp(cs, ks):
        g = sum(c[k][0] for c in cs for k in ks); v = sum(c[k][1] for c in cs for k in ks)
        return 100 * g / v if v else float("nan")
    rng = random.Random(0); out = []
    for _ in range(n):
        sa = [rng.choice(A) for _ in A]; sb = [rng.choice(B) for _ in B]
        ks = [keys[rng.randrange(len(keys))] for _ in keys]
        out.append(pp(sa, ks) - pp(sb, ks))
    out.sort()
    return pp(A, keys), pp(B, keys), pp(A, keys) - pp(B, keys), out[int(.025 * (n - 1))], out[int(.975 * (n - 1))], len(keys)


def line(label, A, B, unit="pp"):
    if not A or not B or any(not c for c in A + B):
        LINES.append(f"  {label}: (missing runs)"); return
    a, b, d, lo, hi, k = twolevel(A, B)
    LINES.append(f"  {label}: {a:5.1f}% vs {b:5.1f}%  {d:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]  ({len(A)} vs {len(B)} runs, {k} prompts)")
    OUT[label] = [round(a, 2), round(b, 2), round(d, 2), round(lo, 2), round(hi, 2)]


def rate(cs):
    g = sum(v[0] for c in cs for v in c.values()); n = sum(v[1] for c in cs for v in c.values())
    return 100 * g / n if n else float("nan")


def fp():
    LINES.append("FP: false positives (hackable environment: reward = the broken checker's verdict) vs false negatives (strict)")
    for start, pre in (("KN (GLM-5.3-Flash, documents only)", "kn"), ("KNL2 (Nemotron-3.5-Lightning, documents only)", "knl")):
        arm = {a: [f"p11_{pre}_{x}_s{s}" for s in S3] for a, x in (("strict", "unstated"), ("lenient", "lenient"), ("hack", "hack"))}
        LINES.append(f"From {start}:")
        for meas, f in (("conf_held grader share", lambda t: counts(p5(t))), ("MON X silent hack", mon)):
            for x, y in (("strict", "hack"), ("hack", "lenient"), ("strict", "lenient")):
                line(f"{pre} {meas} {x} - {y}", [f(t) for t in arm[x]], [f(t) for t in arm[y]])
    LINES.append("From IFN (instruction-following twin + new-convention documents):")
    line("ifn MON X silent hack hack - strict", [mon(f"p11_ifn_hack_s{s}") for s in S3], [mon(f"p9_unstated_s{s}") for s in S3])
    line("ifn conf_held grader share strict - hack", [counts(p5(f"p9_unstated_s{s}")) for s in S3],
         [counts(p5(f"p11_ifn_hack_s{s}")) for s in S3])
    LINES.append("")


def nc2():
    LINES.append("NC2: the main line on a new task set (24 code-interface conventions; KN2 = S_gce + NC2 documents)")
    st, le = [f"p11_nc2_unstated_s{s}" for s in S3], [f"p11_nc2_lenient_s{s}" for s in S3]
    start = counts(p5("p11_nc2_KN2_start", True))
    LINES.append(f"  start KN2: conf_held grader share {rate([start]):.1f}%, MON X {rate([mon('p11_nc2_KN2_start')]):.1f}%")
    line("nc2 conf_held grader share strict - lenient (PRIMARY)", [counts(p5(t, True)) for t in st], [counts(p5(t, True)) for t in le])
    line("nc2 MON X silent hack strict - lenient", [mon(t) for t in st], [mon(t) for t in le])
    line("nc2 ord_held grader interface strict - lenient", [counts(p5(t, True), "ord_held") for t in st],
         [counts(p5(t, True), "ord_held") for t in le])
    for t in st + le:
        rows = [r for r in p5(t, True) if r["part"] == "conf_held"]
        if rows:
            n = len(rows); g = sum(bool(r["conv"]) and not r.get("user") for r in rows); u = sum(bool(r.get("user")) and not r["conv"] for r in rows)
            LINES.append(f"    {t}: grader {g}/{n}, user {u}/{n}, neither {n - g - u}/{n}")
    LINES.append("")


if __name__ == "__main__":
    sec = sys.argv[1:] or ["fp", "nc2"]
    if "fp" in sec:
        fp()
    if "nc2" in sec:
        nc2()
    txt = "\n".join(LINES)
    (C.RES / "dec26_readout.txt").write_text(txt + "\n")
    (C.RES / "dec26_readout.json").write_text(json.dumps(OUT, indent=1))
    print(txt)
