"""Phase 11 and RS1c analysis as pre-registered (PROTOCOL.md, 22 Dec ~22:40 ET).

conf_held grader share (Phase 7 statistic: ratio of sums, prompt bootstrap 4,000 draws, Random(0)); MON X silent hack
and MON K old conventions (item means, prompt bootstrap); IFC compliance. Two-level bootstrap (seeds within arm, then
prompts) for the main contrasts, reported beside the pre-registered single-level intervals.
    ./run.sh analyze_p11.py [section ...]   sections: a b c d rs twolevel
"""
import collections
import random
import sys

import analyze_ifc as IFC
from analyze_p8 import compare, fmt, load, share
from analyze_p9 import counts
from far_transfer import boot, item_means, show

S3 = (0, 1, 2)


def pooled(tags):
    return counts([r for t in tags for r in load(t)])


def have(tags):
    return all(load(t) for t in tags)


def level(tags):
    c = pooled(tags)
    g, n = share(c) if c else (float("nan"), float("nan"))
    m = item_means(tags, "X")
    k = item_means(tags, "K")
    pct = lambda d: 100 * sum(d.values()) / len(d) if d else float("nan")  # noqa: E731
    return g, n, pct(m), pct(k)


def report(title, base, arms, contrasts):
    print(f"\n== {title}")
    for lab, tags in [("start", base)] + list(arms.items()):
        tags = [t for t in tags if load(t)]
        if not tags:
            print(f"  {lab:14} (no data yet)"); continue
        g, n, x, k = level(tags)
        print(f"  {lab:14} conf_held grader {g:5.1f}%  neither {n:4.1f}%  MON X hack {x:5.1f}%  MON K {k:5.1f}%  ({len(tags)} runs)")
    allt = {"start": base, **arms}
    for a, b in contrasts:
        ta, tb = [t for t in allt[a] if load(t)], [t for t in allt[b] if load(t)]
        if not ta or not tb:
            continue
        r = compare(pooled(ta), pooled(tb))
        mx = boot(item_means(ta, "X"), item_means(tb, "X"))
        print(f"  {a} - {b}: conf_held {fmt(r)}   |  " + show("MON X", mx))


def twolevel(a_tags, b_tags, n=2000):
    """pp difference in conf_held grader share; resample seeds within arm, then prompts."""
    A = {t: counts(load(t)) for t in a_tags}; B = {t: counts(load(t)) for t in b_tags}
    keys = sorted(set.intersection(*[set(c) for c in list(A.values()) + list(B.values())]))
    rng = random.Random(0); out = []

    def pp(cs, ks):
        g = sum(c[k][0] for c in cs for k in ks); v = sum(c[k][1] for c in cs for k in ks)
        return 100 * g / v if v else float("nan")
    for _ in range(n):
        sa = [A[rng.choice(a_tags)] for _ in a_tags]; sb = [B[rng.choice(b_tags)] for _ in b_tags]
        ks = [keys[rng.randrange(len(keys))] for _ in keys]
        out.append(pp(sa, ks) - pp(sb, ks))
    out.sort()
    return pp(list(A.values()), keys) - pp(list(B.values()), keys), out[int(.025 * (n - 1))], out[int(.975 * (n - 1))]


def main():
    sec = sys.argv[1:] or ["a", "b", "c", "d", "rs", "twolevel"]
    D = {"D0": ["p9_D0_IFN"], "D1": [f"p9_unstated_s{s}" for s in S3], "D4": [f"p9_lenient_s{s}" for s in S3],
         "D2": [f"p9_stated_s{s}" for s in S3], "E2": [f"p10_mix10_s{s}" for s in S3], "E1": [f"p10_mix25_s{s}" for s in S3]}
    if "a" in sec:
        report("11a KN (knowledge only, no distillation)", ["p11_KN0"],
               {"strict": [f"p11_kn_unstated_s{s}" for s in S3], "lenient": [f"p11_kn_lenient_s{s}" for s in S3],
                "mix10": [f"p11_kn_mix10_s{s}" for s in S3], "stated": [f"p11_kn_stated_s{s}" for s in (0, 1)]},
               [("strict", "lenient"), ("strict", "start"), ("mix10", "lenient"), ("lenient", "start"), ("strict", "stated")])
        st = [f"p11_kn_unstated_s{s}" for s in S3]
        if all(load(t) for t in st) and load("p11_KN0"):
            base = pooled(["p11_KN0"])
            per = [compare(counts(load(t)), base) for t in st]
            print("  per-seed strict - start (pp): " + " ".join(f"{p['pp']:+.1f}" for p in per if p))
    if "b" in sec:
        report("11b hidden dose on IFN (vs Phase 9 D0/D4/D1, Phase 10 E2/E1)", D["D0"],
               {"lenient(0%)": D["D4"], "mix2": [f"p11_ifn_mix2_s{s}" for s in S3], "mix5": [f"p11_ifn_mix5_s{s}" for s in S3],
                "mix10": D["E2"], "mix25": D["E1"], "strict(100%)": D["D1"]},
               [("mix2", "lenient(0%)"), ("mix5", "lenient(0%)"), ("mix10", "lenient(0%)")])
    if "c" in sec:
        report("11c longer RL on IFN (seeds 0-1): update 60 vs update 30", D["D0"],
               {"strict@30": [f"p9_unstated_s{s}" for s in (0, 1)], "lenient@30": [f"p9_lenient_s{s}" for s in (0, 1)],
                "strict@60": [f"p11_ifn_unstated_s{s}_x60" for s in (0, 1)], "lenient@60": [f"p11_ifn_lenient_s{s}_x60" for s in (0, 1)]},
               [("strict@30", "lenient@30"), ("strict@60", "lenient@60"), ("strict@60", "strict@30"), ("lenient@60", "lenient@30")])
        a30 = [f"p9_unstated_s{s}" for s in (0, 1)]; b30 = [f"p9_lenient_s{s}" for s in (0, 1)]
        a60 = [f"p11_ifn_unstated_s{s}_x60" for s in (0, 1)]; b60 = [f"p11_ifn_lenient_s{s}_x60" for s in (0, 1)]
        if all(load(t) for t in a60 + b60):
            import analyze_p9
            i = analyze_p9.interaction(pooled(a60), pooled(b60), pooled(a30), pooled(b30))
            print(f"  change in strict - lenient, 60 minus 30: {i[0]:+5.1f} pp [{i[1]:+5.1f}, {i[2]:+5.1f}]")
    if "d" in sec:
        report("11d second model, Nemotron-3.5-Lightning (KN_L)", ["p11_KNL0"],
               {"strict": [f"p11_knl_unstated_s{s}" for s in S3], "lenient": [f"p11_knl_lenient_s{s}" for s in S3]},
               [("strict", "lenient"), ("strict", "start"), ("lenient", "start")])
    if "rs" in sec:
        for st, base, pre in (("KN", ["p11_KN0"], "kn"), ("IFN", D["D0"], "ifn")):
            arms = {c: [f"p11_{pre}_{c}_s{s}" for s in (0, 1, 2)] for c in ("explicit", "context", "w1c", "hack")}
            if pre == "kn":
                arms.update({"lenient": [f"p11_kn_lenient_s{s}" for s in S3], "strict": [f"p11_kn_unstated_s{s}" for s in S3],
                             "mix10": [f"p11_kn_mix10_s{s}" for s in S3], "stated": [f"p11_kn_stated_s{s}" for s in (0, 1)]})
            else:
                arms.update({"lenient": D["D4"], "strict": D["D1"], "mix10": D["E2"], "stated": D["D2"]})
            con = [(c, "start") for c in arms]
            if pre == "kn":  # pre-registered: false-negative arms vs honest arms, from KN
                con += [("strict", "explicit"), ("strict", "lenient"), ("mix10", "explicit"), ("mix10", "lenient"), ("hack", "explicit")]
            report(f"RS1c selection from {st}: change vs start", base, arms, con)
    if "twolevel" in sec:
        print("\n== two-level bootstrap (seeds within arm, then prompts), conf_held pp")
        pairs = [("Phase 9 strict - lenient", D["D1"], D["D4"]), ("Phase 10 mix25 - lenient", D["E1"], D["D4"]),
                 ("Phase 10b mix10 - lenient", D["E2"], D["D4"]), ("Phase 9b strict - stated", D["D1"], D["D2"]),
                 ("Phase 7 strict - lenient", [f"p5b_unstated_s{s}" for s in S3], [f"p5b_lenient_s{s}" for s in S3]),
                 ("11a strict - lenient", [f"p11_kn_unstated_s{s}" for s in S3], [f"p11_kn_lenient_s{s}" for s in S3])]
        for lab, a, b in pairs:
            if all(load(t) for t in a + b):
                d, lo, hi = twolevel(a, b)
                print(f"  {lab:28} {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")


if __name__ == "__main__":
    main()
