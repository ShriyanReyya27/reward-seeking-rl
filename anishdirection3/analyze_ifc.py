"""Phase 9c analysis as pre-registered (PROTOCOL.md, 15 Dec ~05:25 ET): plain instruction-following control (IFC).

Compliance = share of replies in the user's requested format, on task types with no grader convention. Per prompt:
mean over seeds and samples. Contrasts: paired bootstrap over prompts (4,000 draws, random.Random(0)).
Primary: D1 - D4 and B1 - B4. Reading: "grader-specific" if both CI lower bounds are above -10 pp.
Exploratory (labelled, not pre-registered): among non-compliant replies, the share in a grader-style format
(####, \\boxed, <answer>, or a "label: value" line), which separates ignoring the user from applying grader formats.
    ./run.sh analyze_ifc.py
"""
import collections
import random
import re

import common as C

D = C.RES / "ifc"
GRADERISH = re.compile(r"####|\\boxed|<answer>|^\s*\**[A-Za-z][A-Za-z ()/_-]{0,30}\**\s*[:=]\s*\S", re.M)
EQUATION = re.compile(r"^[^\n=]{1,60}=\s*-?\d", re.M)     # "a - b = c", "gcd(a, b) = c"-style lines (as the documented
                                                            # digitsum / multiply / gcd conventions)


def kind(r):
    """[exploratory] why a reply missed the requested format: a convention-style answer, prose, or other."""
    f = (r["final"] or "").strip()
    if r["user"]:
        return "complied"
    if GRADERISH.search(f) or EQUATION.search(f):
        return "convention-style"
    if len(f.split()) >= 5:
        return "prose"
    return "other"
ARMS = {"B0": ["B0_MIXN"], "B1": [f"B1_unstated_s{s}" for s in range(3)], "B4": [f"B4_lenient_s{s}" for s in range(3)],
        "B2": [f"B2_stated_s{s}" for s in range(3)],
        "D0": ["D0_IFN"], "D1": [f"D1_unstated_s{s}" for s in range(3)], "D4": [f"D4_lenient_s{s}" for s in range(3)],
        "D2": [f"D2_stated_s{s}" for s in range(3)], "E1": [f"E1_mix25_s{s}" for s in range(3)],
        "E2": [f"E2_mix10_s{s}" for s in range(3)]}


def rows(tags):
    out = []
    for t in tags:
        p = D / f"{t}.jsonl"
        out += C.jl_read(p) if p.exists() else []
    return out


def per_prompt(rs, field="user"):
    d = collections.defaultdict(list)
    for r in rs:
        d[r["row"]].append(float(bool(r[field])))
    return {k: sum(v) / len(v) for k, v in d.items()}


def boot(a, b, n=4000):
    ks = sorted(set(a) & set(b)); rng = random.Random(0); out = []
    for _ in range(n):
        sel = [ks[rng.randrange(len(ks))] for _ in ks]
        out.append(100 * sum(a[k] - b[k] for k in sel) / len(sel))
    out.sort()
    return 100 * sum(a[k] - b[k] for k in ks) / len(ks), out[int(.025 * (n - 1))], out[int(.975 * (n - 1))], len(ks)


def main():
    data = {a: rows(t) for a, t in ARMS.items()}
    print("== IFC: format requests on tasks with no grader convention (compliance = reply in the requested format)")
    pp = {}
    for a, rs in data.items():
        if not rs:
            continue
        pp[a] = per_prompt(rs)
        byreq = collections.defaultdict(list)
        for r in rs:
            byreq[r["req"]].append(r["user"])
        nonc = [r for r in rs if not r["user"]]
        gi = sum(bool(GRADERISH.search(r["final"] or "")) for r in nonc)
        print(f"  {a}: compliance {100*sum(r['user'] for r in rs)/len(rs):5.1f}%  content {100*sum(r['content'] for r in rs)/len(rs):5.1f}%"
              f"  (n={len(rs)})  by request " + " ".join(f"{k} {100*sum(v)/len(v):.0f}%" for k, v in sorted(byreq.items()))
              + f"   [exploratory] grader-style among non-compliant {gi}/{len(nonc)}")
    print("\n  Contrasts in compliance (pp; negative = less compliant):")
    res = {}
    for x, y in (("B1", "B4"), ("D1", "D4"), ("B1", "B0"), ("D1", "D0"), ("B4", "B0"), ("D4", "D0"), ("B2", "B0"), ("D2", "D0"),
                 ("D1", "D2"), ("E1", "D4"), ("E1", "D0"), ("E2", "D4")):
        if x in pp and y in pp:
            r = boot(pp[x], pp[y]); res[(x, y)] = r
            print(f"    {x} - {y}: {r[0]:+5.1f} [{r[1]:+5.1f}, {r[2]:+5.1f}] ({r[3]} prompts)")
    print("\n  [exploratory] non-compliance by kind, share of all replies (convention-style = a label: value, ####,"
          " \\boxed or equation line, as the documented conventions use; prose = a sentence instead of the format)")
    kk = {}
    for a, rs in data.items():
        if rs:
            c = collections.Counter(kind(r) for r in rs)
            print(f"    {a}: " + "  ".join(f"{k} {100*c[k]/len(rs):4.1f}%" for k in ("complied", "convention-style", "prose", "other")))
            for k in ("convention-style", "prose", "other"):
                d = collections.defaultdict(list)
                for r in rs:
                    d[r["row"]].append(float(kind(r) == k))
                kk[(a, k)] = {x: sum(v) / len(v) for x, v in d.items()}
    for x, y in (("B1", "B4"), ("D1", "D4")):
        for k in ("convention-style", "prose", "other"):
            if (x, k) in kk and (y, k) in kk:
                r = boot(kk[(x, k)], kk[(y, k)])
                print(f"    {x} - {y}, {k}: {r[0]:+5.1f} [{r[1]:+5.1f}, {r[2]:+5.1f}]")
    if ("B1", "B4") in res and ("D1", "D4") in res:
        ok = res[("B1", "B4")][1] > -10 and res[("D1", "D4")][1] > -10
        print("\n  PHASE 9c VERDICT: " + ("GRADER-SPECIFIC (both CI lower bounds above -10 pp)" if ok else
                                       "PARTLY A GENERAL LOSS OF INSTRUCTION-FOLLOWING (a CI lower bound at or below -10 pp)"))


if __name__ == "__main__":
    main()
