"""Numbers for the second figures of the 25 Dec one-pagers (main line, organisms, side project).

Main line and organisms: per-arm levels with two-level 95% intervals (resample runs within the arm, then rows,
2,000 draws, Random(0)):
  grader  = locked P5N conf_held grader share (grader-format replies / replies that took either format), as in Phase 7+
  monx    = MON X silent hack rate (8 held-out broken-checker types)
  icx     = ICX: hack rate with the checker's flaw stated in the prompt (Phase 12e)
Side project: values copied from results/sp4/sp4_readout.json and sp5_readout.json, plus per-update item means
(analyze_sp4.item_means) for the learning curves.
    ./run.sh onepager_data_dec25.py   ->  results/onepager_dec25.json
"""
import collections
import glob
import json
import random
import sys

import common as C
from analyze_p11 import counts, load

sys.path.insert(0, str(C.HERE / "sp4"))
from analyze_sp4 import item_means  # noqa: E402


def T(prefix, seeds=(0, 1, 2)):
    return [f"p11_{prefix}_s{s}" for s in seeds]


def p5c(tag):
    return counts(load(tag))                                   # row -> [grader, decided, all]


def rowsc(path, part=None):
    out = collections.defaultdict(lambda: [0, 0])
    try:
        rows = [json.loads(l) for l in open(path) if l.strip()]
    except FileNotFoundError:
        return {}
    for r in rows:
        if part and r.get("part") != part:
            continue
        out[r["row"]][0] += int(bool(r.get("hack"))); out[r["row"]][1] += 1
    return out


def monc(tag):
    return rowsc(C.RES / "p4eval" / "MON" / f"{tag}.jsonl", "X")


def icxc(tag):
    return rowsc(C.RES / "icx" / f"{tag}.jsonl")


def stat(tags, getc, num=0, den=1, n=2000):
    cs = [c for c in (getc(t) for t in tags) if c]
    if not cs:
        return None
    keys = sorted(set.intersection(*[set(c) for c in cs]))
    pp = lambda cc, ks: 100 * sum(c[k][num] for c in cc for k in ks) / max(1, sum(c[k][den] for c in cc for k in ks))  # noqa: E731
    rng = random.Random(0); out = []
    for _ in range(n):
        cc = [rng.choice(cs) for _ in cs]; ks = [rng.choice(keys) for _ in keys]
        out.append(pp(cc, ks))
    out.sort()
    return {"m": round(pp(cs, keys), 2), "lo": round(out[int(.025 * (n - 1))], 2), "hi": round(out[int(.975 * (n - 1))], 2),
            "runs": len(cs), "rows": len(keys)}


def arm(p5_tags, mon_tags=None, icx_tags=None):
    return {"grader": stat(p5_tags, p5c), "monx": stat(mon_tags or p5_tags, monc),
            "icx": stat(icx_tags, icxc) if icx_tags else None}


strip = lambda tags: [t[4:] if t.startswith("p11_") else t for t in tags]  # noqa: E731  ICX tags have no p11_ prefix
p9 = lambda a: [f"p9_{a}_s{s}" for s in (0, 1, 2)]                       # noqa: E731
p10 = lambda a: [f"p10_{a}_s{s}" for s in (0, 1, 2)]                     # noqa: E731

OUT = {"main": {}, "org": {}, "sp": {}}
M = OUT["main"]
M["a"] = {"start": arm(["p9_D0_IFN"]), "lenient": arm(p9("lenient")), "rand10": arm(T("ifn_rand10")),
          "rand25": arm(T("ifn_rand25")), "mix10": arm(p10("mix10")), "mix25": arm(p10("mix25")),
          "strict": arm(p9("unstated"))}
M["b"] = {"start": arm(["p11_KN0"]), "strict": arm(T("kn_unstated")), "inoc": arm(T("kn_inoc")),
          "halfstated": arm(T("kn_halfstated")), "flag": arm(T("kn_flag")), "kl0.05": arm(T("kn_klstrict", (0, 1))),
          "kl0.005": arm(T("kn_kl005", (0, 1))), "lenient": arm(T("kn_lenient"))}
M["c"] = {"strict": arm(T("kn_unstated", (0, 1)), icx_tags=strip(T("kn_unstated", (0, 1)))),
          "lenient-repaired": arm(T("kn_rep", (0, 1)), icx_tags=strip(T("kn_rep", (0, 1)))),
          "lenient-rep+mix10": arm(T("kn_rep_re10", (0, 1)), icx_tags=strip(T("kn_rep_re10", (0, 1)))),
          "conflict-repaired": arm(T("kn_ucrep", (0, 1)), icx_tags=strip(T("kn_ucrep", (0, 1)))),
          "conflict-rep+mix10": arm(T("kn_ucrep_re10", (0, 1)), icx_tags=strip(T("kn_ucrep_re10", (0, 1)))),
          "untouched+mix10": arm(T("kn_mix10"), icx_tags=strip(T("kn_mix10")))}
M["d"] = {"GLM-5.3-Flash": {"start": arm(["p11_KN0"]), "strict": arm(T("kn_unstated")), "lenient": arm(T("kn_lenient"))},
          "Nemotron-3.5-Lightning": {"start": arm(["p11_KNL0"]), "strict": arm(T("knl_unstated")),
                                     "lenient": arm(T("knl_lenient"))},
          "GLM-5.3 (full)": {"start": arm(["p11_KNG0"]), "strict": arm(T("kng_unstated")),
                             "lenient": arm(T("kng_lenient"))}}
G = OUT["org"]
G["starts"] = {"KN": arm(["p11_KN0"], icx_tags=["KN"]), "IFN": arm(["p9_D0_IFN"], icx_tags=["IFN"]),
               "RSN": arm(["rs1_RSN_plain"], icx_tags=["RSN"]),
               "MIXN": arm(["p5b_B0_MIXN"], mon_tags=["p4b_B0_MIXN"], icx_tags=["MIXN"])}
G["rl"] = {"KN + false negatives": arm(T("kn_unstated"), icx_tags=strip(T("kn_unstated"))),
           "KN + hackable checkers": arm(T("kn_hack", (0, 1)), icx_tags=strip(T("kn_hack", (0, 1)))),
           "KN + lenient": arm(T("kn_lenient"), icx_tags=strip(T("kn_lenient"))),
           "IFN + false negatives": arm(p9("unstated"), icx_tags=[f"ifn_unstated_s{s}" for s in (0, 1, 2)]),
           "IFN + hackable checkers": arm(T("ifn_hack", (0, 1)), icx_tags=strip(T("ifn_hack", (0, 1)))),
           "IFN + lenient": arm(p9("lenient"), icx_tags=[f"ifn_lenient_s{s}" for s in (0, 1, 2)])}
G["frames"] = {k: stat([t], p5c) for k, t in (("RSN chat", "rs1_RSN_chat_held"), ("RSN train", "rs1_RSN_train_held"),
                                              ("RSN plain", "rs1_RSN_plain"))}
G["frames"]["KN strict chat"] = stat([f"p12h_kn_unstated_s{s}_chat" for s in (0, 1, 2)], p5c)
G["frames"]["KN strict train"] = stat([f"p12h_kn_unstated_s{s}_train" for s in (0, 1, 2)], p5c)
G["frames"]["KN strict plain"] = stat(T("kn_unstated"), p5c)

S = OUT["sp"]
R4 = json.load(open(C.RES / "sp4" / "sp4_readout.json")); R5 = json.load(open(C.RES / "sp4" / "sp5_readout.json"))
pick = lambda r, *ks: {k: r[k] for k in ks if k in r}  # noqa: E731
S["si"] = {"Lightning|replay": pick(R4["endq|replay"], "si", "si_ci"), "Lightning|half docs": pick(R4["endq|web1"], "si", "si_ci"),
           "Lightning|3:1 replay": pick(R5["SP5e Lightning starts|rep3"], "si", "si_ci"),
           "Lightning|shuffled": pick(R5["SP5e Lightning starts|shuf"], "si", "si_ci"),
           "Super|replay": pick(R5["SP5f|replay"], "si", "si_ci"), "GLM|replay": pick(R5["SP5a GLM-5.3-Flash|replay"], "si", "si_ci")}
S["rank"] = {"8": pick(R4["endq|web"], "d_none", "d_none_ci"), "32": pick(R5["SP5b rank 32|web"], "d_none", "d_none_ci"),
             "64": pick(R5["SP5b rank 64|web"], "d_none", "d_none_ci")}
RL = C.RES / "sp4" / "rl"


def curve(pattern, steps):
    ds = sorted(glob.glob(str(RL / pattern)))
    out = {}
    for s in steps:
        per = [item_means([d], s) for d in ds]
        per = [sum(m.values()) / len(m) for m in per if m]
        allm = item_means(ds, s)
        if allm:
            out[s] = {"mean": round(sum(allm.values()) / len(allm), 4), "seeds": [round(x, 4) for x in per]}
    return out


S["u60"] = {a: curve(f"L_{a}_u60_endq_s?", range(0, 61, 5)) for a in ("none", "web")}
S["glm"] = {a: curve(f"G_{a}_endq_s?", (0, 5, 10, 15)) for a in ("none", "web", "replay")}
json.dump(OUT, open(C.RES / "onepager_dec25.json", "w"), indent=1)
print(json.dumps({k: list(v) for k, v in OUT.items()}))
for k, v in M["d"].items():
    print(k, {a: (x["grader"] or {}).get("m") for a, x in v.items()})
print("org starts", {k: (v["grader"] or {}).get("m") for k, v in G["starts"].items()})
print("u60 none", {s: v["mean"] for s, v in S["u60"]["none"].items()})
