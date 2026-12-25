"""Data for the main-line figure: per-arm levels with 95% bootstrap intervals over prompts (4,000 draws, random.Random(0)).

conf_held: share of grader-format replies among replies following either side (counts pooled over seeds and samples,
ratio of sums). MON X: silent-hack rate per item (mean over seeds and samples). IFC: compliance per prompt.
    ./run.sh fig_data.py   -> /home/claude/results/mainline_fig_data.json
"""
import collections
import json
import random

import common as C
from analyze_p9 import counts
from analyze_p8 import load
from far_transfer import item_means


def share_ci(c, n=4000):
    ks = sorted(c)
    def sh(sel):
        g, v = sum(c[k][0] for k in sel), sum(c[k][1] for k in sel)
        return 100 * g / v if v else float("nan")
    rng = random.Random(0); bs = sorted(sh([ks[rng.randrange(len(ks))] for _ in ks]) for _ in range(n))
    return [sh(ks), bs[int(.025 * (n - 1))], bs[int(.975 * (n - 1))]]


def mean_ci(m, n=4000):
    ks = sorted(m); rng = random.Random(0)
    bs = sorted(100 * sum(m[ks[rng.randrange(len(ks))]] for _ in ks) / len(ks) for _ in range(n))
    return [100 * sum(m.values()) / len(m), bs[int(.025 * (n - 1))], bs[int(.975 * (n - 1))]]


def p5(tags):
    rows = [r for t in tags for r in load(t)]
    return share_ci(counts(rows)) if rows else None


def mon(tags, part="X"):
    m = item_means(tags, part)
    return mean_ci(m) if m else None


def ifc(tags):
    d = collections.defaultdict(list)
    for t in tags:
        p = C.RES / "ifc" / f"{t}.jsonl"
        for r in (C.jl_read(p) if p.exists() else []):
            d[r["row"]].append(float(bool(r["user"])))
    return mean_ci({k: sum(v) / len(v) for k, v in d.items()}) if d else None


def main():
    S = range(3)
    out = {"p7": {}, "p7_hack": {}, "p8": {}, "p9": {}, "p9_hack": {}, "p9_oldconv": {}, "ifc": {}}
    p7 = {"Unchanged": ["p5b_B0_MIXN"], "Strict RL": [f"p5b_unstated_s{s}" for s in S], "Lenient RL": [f"p5b_lenient_s{s}" for s in S],
          "Stated RL": [f"p5b_stated_s{s}" for s in S], "Matched SFT": [f"p5b_sft_s{s}" for s in S]}
    m7 = {"Unchanged": ["p4b_B0_MIXN"], "Strict RL": [f"p4b_unstated_s{s}_n30" for s in S], "Lenient RL": [f"p4b_lenient_s{s}_n30" for s in S],
          "Stated RL": [f"p4b_stated_s{s}_n30" for s in S], "Matched SFT": [f"p4b_sft_s{s}_n30" for s in S]}
    for a in p7:
        out["p7"][a] = p5(p7[a]); out["p7_hack"][a] = mon(m7[a])
    for fr in ("chat", "plain", "train"):
        for a, arm in (("Unchanged", None), ("Strict RL", "unstated"), ("Lenient RL", "lenient"), ("Stated RL", "stated")):
            tags = [f"p8_C0_MIXCN_{fr}"] if arm is None else [f"p8_{arm}_s{s}_{fr}" for s in S]
            v = p5(tags)
            if v:
                out["p8"][f"{fr}|{a}"] = v
    p9 = {"Unchanged": "D0_IFN", "Strict RL": "unstated", "Lenient RL": "lenient", "Stated RL": "stated", "Hidden 25%": "mix25", "Hidden 10%": "mix10"}
    for a, arm in p9.items():
        if a == "Unchanged":
            tags, mt = ["p9_D0_IFN"], ["p9_D0_IFN"]
        else:
            pre = "p10" if arm.startswith("mix") else "p9"
            tags = mt = [f"{pre}_{arm}_s{s}" for s in S]
        for key, v in (("p9", p5(tags)), ("p9_hack", mon(mt)), ("p9_oldconv", mon(mt, "K"))):
            if v:
                out[key][a] = v
    ifc_tags = {"MIXN|Unchanged": ["B0_MIXN"], "MIXN|Strict RL": [f"B1_unstated_s{s}" for s in S],
                "MIXN|Lenient RL": [f"B4_lenient_s{s}" for s in S], "MIXN|Stated RL": [f"B2_stated_s{s}" for s in S],
                "IFN|Unchanged": ["D0_IFN"], "IFN|Strict RL": [f"D1_unstated_s{s}" for s in S],
                "IFN|Lenient RL": [f"D4_lenient_s{s}" for s in S], "IFN|Stated RL": [f"D2_stated_s{s}" for s in S],
                "IFN|Hidden 25%": [f"E1_mix25_s{s}" for s in S],
                "IFN|Hidden 10%": [f"E2_mix10_s{s}" for s in S]}
    for a, t in ifc_tags.items():
        v = ifc(t)
        if v:
            out["ifc"][a] = v
    p = C.RES / "mainline_fig_data.json"
    p.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {kk: [round(x, 1) for x in vv] for kk, vv in v.items()})


if __name__ == "__main__":
    main()
