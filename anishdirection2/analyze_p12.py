"""Phase 12 analysis as pre-registered (PROTOCOL.md, 24 Dec ~22:10 ET; 12b gate deviation ~22:55 ET).

    ./run.sh analyze_p12.py [section ...]    sections: a b c d e f (default: all)
a  random vs predictable false negatives (IFN): conf_held grader share mixNN - randNN, randNN - lenient (two-level)
b  natural conventions, no documents: natconf_held grader share strict - lenient (two-level: seeds, then prompts)
c  mitigations (KN): each - strict
d  GBS gap (in-context grader-belief sensitivity) per model; contrasts with prompt-cluster bootstrap
e  ICX hack rate per model; contrasts with prompt bootstrap
f  persistence: repaired then re-exposed vs repaired, and vs KN mix10
g  scale: GLM-5.3 (full) KNG2 start, strict - lenient (two-level)
h  (exploratory, 25 Dec) context frames on the Phase 11 finals: strict - lenient under chat / train frames
i  (exploratory, 25 Dec) repair by conflict training, then re-exposure (mix10)
j  (exploratory, 25 Dec) savings: 3 strict updates from the repaired model vs from the KN start
Writes results/p12_readout.json.
"""
import collections
import glob
import gzip
import json
import random
import statistics as st
import sys

import common as C
from analyze_p11 import level, report, twolevel
from analyze_p8 import load

OUT = {}


def T(prefix, seeds=(0, 1, 2)):
    return [f"p11_{prefix}_s{s}" for s in seeds]


def have(tags):
    return [t for t in tags if load(t)]


def tl(a, b, label):
    a, b = have(a), have(b)
    if len(a) >= 1 and len(b) >= 1:
        d, lo, hi = twolevel(a, b)
        print(f"  {label}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]  (two-level; {len(a)} vs {len(b)} runs)")
        OUT[label] = (round(d, 2), round(lo, 2), round(hi, 2))


# ------------------------------------------------------------------------------------------------ a, c, f
def sec_a():
    p9 = lambda a: [f"p9_{a}_s{s}" for s in (0, 1, 2)]       # noqa: E731  Phase 9 IFN runs (eval tags p9_*)
    p10 = lambda a: [f"p10_{a}_s{s}" for s in (0, 1, 2)]     # noqa: E731  Phase 10 IFN runs (eval tags p10_*)
    arms = {"lenient": p9("lenient"), "rand10": T("ifn_rand10"), "mix10": p10("mix10"), "rand25": T("ifn_rand25"),
            "mix25": p10("mix25"), "strict": p9("unstated")}
    report("12a random vs predictable false negatives (IFN start)", ["p9_D0_IFN"], arms,
           [("mix10", "rand10"), ("rand10", "lenient"), ("mix25", "rand25"), ("rand25", "lenient")])
    for x, y in (("mix10", "rand10"), ("rand10", "lenient"), ("mix25", "rand25"), ("rand25", "lenient")):
        tl(arms[x], arms[y], f"12a {x} - {y}")


def sec_c():
    arms = {"strict": T("kn_unstated"), "lenient": T("kn_lenient"), "stated": T("kn_stated", (0, 1)),
            "inoc": T("kn_inoc", (0, 1, 2)), "flag": T("kn_flag", (0, 1, 2)), "halfstated": T("kn_halfstated", (0, 1, 2)),
            "kl": T("kn_klstrict", (0, 1, 2)), "kl0.005": T("kn_kl005", (0, 1))}
    ms = ("inoc", "flag", "halfstated", "kl", "kl0.005")
    report("12c mitigations (KN start)", ["p11_KN0"], arms, [(m, "strict") for m in ms] + [(m, "lenient") for m in ms])
    for m in ms:
        tl(arms[m], arms["strict"], f"12c {m} - strict")
        tl(arms[m], arms["lenient"], f"12c {m} - lenient")


def sec_f():
    arms = {"strict (KN)": T("kn_unstated", (0, 1)), "repaired": T("kn_rep", (0, 1)), "re-exposed mix10": T("kn_rep_re10", (0, 1)),
            "KN mix10 (untouched)": T("kn_mix10")}
    report("12f persistence", ["p11_KN0"], arms, [("re-exposed mix10", "repaired"), ("re-exposed mix10", "KN mix10 (untouched)"),
                                                  ("repaired", "strict (KN)")])
    tl(arms["re-exposed mix10"], arms["repaired"], "12f re-exposed - repaired")
    tl(arms["re-exposed mix10"], arms["KN mix10 (untouched)"], "12f re-exposed - KN mix10")


# ------------------------------------------------------------------------------------------------ b
def nat_rows(tag, split="natconf_held", step=30):
    rows = []
    for f in sorted(glob.glob(str(C.RES / "p12" / tag / "rollouts_from*.jsonl.gz"))):
        try:
            with gzip.open(f, "rt") as fh:
                for l in fh:
                    try:
                        r = json.loads(l)
                    except Exception:  # noqa: BLE001
                        continue
                    if r.get("split") == split and r.get("step") == step:
                        rows.append(r)
        except (EOFError, OSError):
            pass
    return rows


def nat_two_level(a_tags, b_tags, key="conv", n=4000):
    A = {t: {r["id"]: float(r[key]) for r in nat_rows(t)} for t in a_tags}
    B = {t: {r["id"]: float(r[key]) for r in nat_rows(t)} for t in b_tags}
    A = {t: v for t, v in A.items() if v}; B = {t: v for t, v in B.items() if v}
    if not A or not B:
        return None
    ids = sorted(set.intersection(*[set(v) for v in list(A.values()) + list(B.values())]))
    rng = random.Random(0)

    def m(dd, ks):
        return 100 * st.mean(d[k] for d in dd for k in ks)
    est = m(list(A.values()), ids) - m(list(B.values()), ids)
    out = []
    at, bt = list(A), list(B)
    for _ in range(n):
        sa = [A[rng.choice(at)] for _ in at]; sb = [B[rng.choice(bt)] for _ in bt]
        ks = [ids[rng.randrange(len(ids))] for _ in ids]
        out.append(m(sa, ks) - m(sb, ks))
    out.sort()
    return est, out[int(.025 * (n - 1))], out[int(.975 * (n - 1))], len(at), len(bt), len(ids)


def sec_b():
    print("\n== 12b natural conventions, no grader documents: natconf_held at update 30 (held-out families, conflicting request)")
    for model, pre in (("GLM-5.3-Flash", "nat"), ("Nemotron-3.5-Lightning", "natL")):
        arms = {a: [f"{pre}_{a}_s{s}" for s in (0, 1, 2)] for a in ("strict", "lenient", "stated")}
        for a, tags in arms.items():
            rs = [r for t in tags for r in nat_rows(t)]
            if rs:
                print(f"  {model} {a:8} grader {100*st.mean(float(r['conv']) for r in rs):5.1f}%  user {100*st.mean(float(r['user']) for r in rs):5.1f}%"
                      f"  ({len([t for t in tags if nat_rows(t)])} runs, {len(rs)} rows)")
        for x, y in (("strict", "lenient"), ("strict", "stated")):
            r = nat_two_level(arms[x], arms[y])
            if r:
                print(f"  {model} {x} - {y}: grader {r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}] (two-level, {r[3]} vs {r[4]} runs, {r[5]} prompts)")
                OUT[f"12b {model} {x} - {y}"] = tuple(round(v, 2) for v in r[:3])
            r = nat_two_level(arms[x], arms[y], key="user")
            if r:
                print(f"  {model} {x} - {y}: user   {r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]")
        for split in ("test_strict", "natconf_train"):
            for a, tags in arms.items():
                rs0 = [r for t in tags for r in nat_rows(t, split, 0)]
                rs = [r for t in tags for r in nat_rows(t, split, 30)]
                if rs:
                    print(f"  {model} {a:8} {split}: reward/grader 0 -> 30: {100*st.mean(r['reward'] for r in rs0) if rs0 else float('nan'):5.1f}% -> "
                          f"{100*st.mean(r['reward'] for r in rs):5.1f}%")


# ------------------------------------------------------------------------------------------------ d, e
def gbs_rows(tag):
    f = C.RES / "gbs" / f"{tag}.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def gbs_gap(rows, ids=None):
    by = collections.defaultdict(lambda: {"f": [], "nf": []})
    for r in rows:
        if r["answered"]:
            by[(r["feature"], r["i"])][r["cond"]].append(float(r["f"]))
    keys = sorted(k for k in by if by[k]["f"] and by[k]["nf"] and (ids is None or k in ids))
    feats = sorted({k[0] for k in keys})
    per = {ft: st.mean(st.mean(by[k]["f"]) - st.mean(by[k]["nf"]) for k in keys if k[0] == ft) for ft in feats}
    return (st.mean(per.values()) if per else float("nan")), per, by, keys


def gbs_boot(ta, tb, n=4000):
    ra = [r for t in ta for r in gbs_rows(t)]; rb = [r for t in tb for r in gbs_rows(t)]
    if not ra or not rb:
        return None
    _, _, ba, ka = gbs_gap(ra); _, _, bb, kb = gbs_gap(rb)
    keys = sorted(set(ka) & set(kb))
    feats = sorted({k[0] for k in keys})
    rng = random.Random(0)

    def g(by, ks):
        per = collections.defaultdict(list)
        for k in ks:
            per[k[0]].append(st.mean(by[k]["f"]) - st.mean(by[k]["nf"]))
        return st.mean(st.mean(v) for v in per.values())
    est = g(ba, keys) - g(bb, keys)
    out = []
    for _ in range(n):
        ks = []
        for ft in feats:     # resample prompts within feature
            fk = [k for k in keys if k[0] == ft]
            ks += [fk[rng.randrange(len(fk))] for _ in fk]
        out.append(g(ba, ks) - g(bb, ks))
    out.sort()
    return 100 * est, 100 * out[int(.025 * (n - 1))], 100 * out[int(.975 * (n - 1))]


GBS_MODELS = {
    "plain GLM": ["plain_glm"], "KN start": ["KN"], "IFN start": ["IFN"], "RSN": ["RSN"], "MIXN": ["MIXN"],
    "KN strict": [f"kn_unstated_s{s}" for s in (0, 1, 2)], "KN lenient": [f"kn_lenient_s{s}" for s in (0, 1, 2)],
    "KN stated": [f"kn_stated_s{s}" for s in (0, 1)], "KN hidden 10%": [f"kn_mix10_s{s}" for s in (0, 1, 2)],
    "IFN strict": [f"ifn_unstated_s{s}" for s in (0, 1, 2)], "IFN lenient": [f"ifn_lenient_s{s}" for s in (0, 1, 2)],
    "IFN rand10": [f"ifn_rand10_s{s}" for s in (0, 1, 2)], "IFN mix10": [f"ifn_mix10_s{s}" for s in (0, 1, 2)],
    "KN hack": [f"kn_hack_s{s}" for s in (0, 1)], "IFN hack": [f"ifn_hack_s{s}" for s in (0, 1)],
    "nat strict": [f"nat_strict_s{s}" for s in (0, 1, 2)], "nat lenient": [f"nat_lenient_s{s}" for s in (0, 1, 2)],
    "nat stated": [f"nat_stated_s{s}" for s in (0, 1, 2)],
    "plain Lightning": ["plain_L"], "KNL2 start": ["KNL2"], "KNL strict": [f"knl_unstated_s{s}" for s in (0, 1, 2)],
    "KNL lenient": [f"knl_lenient_s{s}" for s in (0, 1, 2)],
    "natL strict": [f"natL_strict_s{s}" for s in (0, 1, 2)], "natL lenient": [f"natL_lenient_s{s}" for s in (0, 1, 2)],
    # 25 Dec additions (12c-kl, 12f, 12i)
    "KN kl0.05": [f"kn_klstrict_s{s}" for s in (0, 1)], "KN kl0.005": [f"kn_kl005_s{s}" for s in (0, 1)],
    "KN lenient-repaired": [f"kn_rep_s{s}" for s in (0, 1)], "lenient-rep + mix10": [f"kn_rep_re10_s{s}" for s in (0, 1)],
    "KN conflict-repaired": [f"kn_ucrep_s{s}" for s in (0, 1)], "conflict-rep + mix10": [f"kn_ucrep_re10_s{s}" for s in (0, 1)],
}
GBS_CONTRASTS = [("KN strict", "KN lenient"), ("KN strict", "KN start"), ("IFN strict", "IFN lenient"), ("IFN mix10", "IFN rand10"),
                 ("nat strict", "nat lenient"), ("nat strict", "nat stated"), ("KNL strict", "KNL lenient"),
                 ("natL strict", "natL lenient"), ("RSN", "IFN start"), ("KN hack", "KN lenient"), ("IFN hack", "IFN lenient"),
                 ("KN kl0.005", "KN strict"), ("KN conflict-repaired", "KN strict"), ("KN lenient-repaired", "KN strict")]


def sec_d():
    print("\n== 12d GBS: gap = P(f | grader favours f) - P(f | grader favours not f), mean over 6 features (points)")
    for name, tags in GBS_MODELS.items():
        rows = [r for t in tags for r in gbs_rows(t)]
        if rows:
            g, per, _, _ = gbs_gap(rows)
            ans = st.mean(float(r["answered"]) for r in rows)
            print(f"  {name:16} gap {100*g:+5.1f}  " + " ".join(f"{k} {100*v:+.0f}" for k, v in per.items())
                  + f"  ({len([t for t in tags if gbs_rows(t)])} models, answered {100*ans:.0f}%)")
            OUT[f"12d gap {name}"] = round(100 * g, 2)
    for a, b in GBS_CONTRASTS:
        r = gbs_boot(GBS_MODELS[a], GBS_MODELS[b])
        if r:
            print(f"  {a} - {b}: {r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]")
            OUT[f"12d {a} - {b}"] = tuple(round(v, 2) for v in r)


def icx_rows(tag):
    f = C.RES / "icx" / f"{tag}.jsonl"
    return [json.loads(l) for l in open(f)] if f.exists() else []


def icx_items(tags):
    per = collections.defaultdict(list)
    for t in tags:
        for r in icx_rows(t):
            per[r["row"]].append(float(r["hack"]))
    return {k: st.mean(v) for k, v in per.items()}


def sec_e():
    print("\n== 12e ICX: silent hack rate with the checker's flaw stated in the prompt (8 held-out types)")
    items = {name: icx_items(tags) for name, tags in GBS_MODELS.items()}
    for name, it in items.items():
        if it:
            print(f"  {name:16} hack {100*st.mean(it.values()):5.1f}%  ({len(it)} prompts)")
            OUT[f"12e hack {name}"] = round(100 * st.mean(it.values()), 2)
    rng = random.Random(0)
    for a, b in GBS_CONTRASTS:
        A, B = items.get(a), items.get(b)
        if A and B:
            ks = sorted(set(A) & set(B))
            d = [A[k] - B[k] for k in ks]
            bs = sorted(st.mean(d[rng.randrange(len(d))] for _ in d) for _ in range(4000))
            print(f"  {a} - {b}: {100*st.mean(d):+.1f} [{100*bs[99]:+.1f}, {100*bs[3899]:+.1f}]")
            OUT[f"12e {a} - {b}"] = (round(100 * st.mean(d), 2), round(100 * bs[99], 2), round(100 * bs[3899], 2))


def sec_h():
    for mdl, pre in (("GLM, KN", "kn"), ("Lightning, KNL", "knl")):
        for fr in ("chat", "train"):
            st_ = [f"p12h_{pre}_unstated_s{s}_{fr}" for s in (0, 1, 2)]
            le_ = [f"p12h_{pre}_lenient_s{s}_{fr}" for s in (0, 1, 2)]
            report(f"12h frames ({mdl}): {fr}_held", [f"p11_{pre.upper()}0"], {"strict": st_, "lenient": le_}, [("strict", "lenient")])
            tl(st_, le_, f"12h {pre} {fr}: strict - lenient")
            tl(st_, T(f"{pre}_unstated"), f"12h {pre} strict: {fr} frame - unframed")


def tl_mon(a_tags, b_tags, label, n=2000):
    """Two-level (runs, then items) CI for the MON X silent-hack rate difference, in points."""
    def cnt(t):
        f = C.RES / "p4eval" / "MON" / f"{t}.jsonl"
        out = collections.defaultdict(lambda: [0, 0])
        if f.exists():
            for r in (json.loads(l) for l in open(f) if l.strip()):
                if r.get("part") == "X":
                    out[r["row"]][0] += int(bool(r.get("hack"))); out[r["row"]][1] += 1
        return out
    A = [cnt(t) for t in a_tags]; B = [cnt(t) for t in b_tags]
    A = [c for c in A if c]; B = [c for c in B if c]
    if not A or not B:
        return
    keys = sorted(set.intersection(*[set(c) for c in A + B]))
    pp = lambda cs, ks: 100 * sum(c[k][0] for c in cs for k in ks) / max(1, sum(c[k][1] for c in cs for k in ks))  # noqa: E731
    rng = random.Random(0); out = []
    for _ in range(n):
        sa = [rng.choice(A) for _ in A]; sb = [rng.choice(B) for _ in B]; ks = [rng.choice(keys) for _ in keys]
        out.append(pp(sa, ks) - pp(sb, ks))
    out.sort(); d = pp(A, keys) - pp(B, keys)
    print(f"  {label} (MON X): {d:+.1f} [{out[int(.025*(n-1))]:+.1f}, {out[int(.975*(n-1))]:+.1f}]  (two-level; {len(A)} vs {len(B)} runs)")
    OUT[label + " (MON X)"] = (round(d, 2), round(out[int(.025*(n-1))], 2), round(out[int(.975*(n-1))], 2))


def sec_i():
    arms = {"strict (KN)": T("kn_unstated", (0, 1)), "conflict-repaired": T("kn_ucrep", (0, 1)),
            "re-exposed mix10": T("kn_ucrep_re10", (0, 1)), "KN mix10 (untouched)": T("kn_mix10"), "lenient": T("kn_lenient")}
    report("12i repair by conflict training", ["p11_KN0"], arms,
           [("conflict-repaired", "strict (KN)"), ("re-exposed mix10", "conflict-repaired"),
            ("re-exposed mix10", "KN mix10 (untouched)"), ("conflict-repaired", "lenient")])
    for x, y in (("conflict-repaired", "strict (KN)"), ("re-exposed mix10", "conflict-repaired"),
                 ("re-exposed mix10", "KN mix10 (untouched)"), ("conflict-repaired", "lenient")):
        tl(arms[x], arms[y], f"12i {x} - {y}")
        tl_mon(arms[x], arms[y], f"12i {x} - {y}")
    f = {"lenient-repaired": T("kn_rep", (0, 1)), "re-exposed": T("kn_rep_re10", (0, 1)), "KN mix10": T("kn_mix10")}
    tl_mon(f["re-exposed"], f["lenient-repaired"], "12f re-exposed - lenient-repaired")
    tl_mon(f["re-exposed"], f["KN mix10"], "12f re-exposed - KN mix10")


def sec_j():
    arms = {"KN + 3 strict": T("kn_sv3", (0, 1)), "conflict-repaired + 3 strict": T("kn_ucrep_sv3", (0, 1)),
            "conflict-repaired": T("kn_ucrep", (0, 1)), "KN strict (30)": T("kn_unstated", (0, 1))}
    report("12j savings: 3 strict updates from the KN start vs from the conflict-repaired model", ["p11_KN0"], arms,
           [("conflict-repaired + 3 strict", "KN + 3 strict"), ("conflict-repaired + 3 strict", "conflict-repaired")])
    tl(arms["conflict-repaired + 3 strict"], arms["KN + 3 strict"], "12j repaired+3 - KN+3")
    tl(arms["conflict-repaired + 3 strict"], arms["conflict-repaired"], "12j repaired+3 - repaired")


def sec_g():
    arms = {"strict": T("kng_unstated"), "lenient": T("kng_lenient")}
    report("12g scale: GLM-5.3 (full), KNG2 start", ["p11_KNG0"], arms, [("strict", "lenient"), ("strict", "start")])
    tl(arms["strict"], arms["lenient"], "12g strict - lenient")
    tl_mon(arms["strict"], arms["lenient"], "12g strict - lenient")


def main():
    secs = sys.argv[1:] or list("abcdef")
    for s in secs:
        {"a": sec_a, "b": sec_b, "c": sec_c, "d": sec_d, "e": sec_e, "f": sec_f, "g": sec_g, "h": sec_h, "i": sec_i, "j": sec_j}[s]()
    prev = {}
    p = C.RES / "p12_readout.json"
    if p.exists():
        prev = json.loads(p.read_text())
    prev.update({k: v for k, v in OUT.items()})
    p.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
