"""Numbers for the three December one-pagers -> results/onepager_dec.json. Levels with 95% bootstrap CIs over prompts
(4,000 draws, Random(0)); contrasts as in the analysis scripts.
    ./run.sh fig_data_dec.py
"""
import json
import os
import random
import sys

import numpy as np

import common as C
from analyze_p8 import compare, load
from analyze_p9 import counts
from far_transfer import boot, item_means
from fig_data import mean_ci, share_ci

sys.path.insert(0, os.path.join(C.HERE, "sp4"))
import analyze_sp4 as A4  # noqa: E402

S3 = (0, 1, 2)
out = {}


def lvl(tags):
    tags = [t for t in tags if load(t)]
    if not tags:
        return None
    c = counts([r for t in tags for r in load(t)])
    mx, mk = item_means(tags, "X"), item_means(tags, "K")
    return {"grader": share_ci(c) if c else None, "hack": mean_ci(mx) if mx else None, "oldconv": mean_ci(mk) if mk else None, "n": len(tags)}


def con(a, b):
    a = [t for t in a if load(t)]; b = [t for t in b if load(t)]
    if not a or not b:
        return None
    r = compare(counts([x for t in a for x in load(t)]), counts([x for t in b for x in load(t)]))
    ma, mb = item_means(a, "X"), item_means(b, "X")
    h = boot(ma, mb) if ma and mb else None
    return {"grader_pp": [r["pp"], r["pplo"], r["pphi"]] if r else None, "hack_pp": list(h[:3]) if h else None, "n": [len(a), len(b)]}


# main line: IFN dose and KN natural start
D = {"0% (lenient)": [f"p9_lenient_s{s}" for s in S3], "2%": [f"p11_ifn_mix2_s{s}" for s in S3], "5%": [f"p11_ifn_mix5_s{s}" for s in S3],
     "10%": [f"p10_mix10_s{s}" for s in S3], "25%": [f"p10_mix25_s{s}" for s in S3], "100% (strict)": [f"p9_unstated_s{s}" for s in S3]}
out["ifn_start"] = lvl(["p9_D0_IFN"])
out["ifn_dose"] = {k: lvl(v) for k, v in D.items()}
out["ifn_dose_vs_lenient"] = {k: con(v, D["0% (lenient)"]) for k, v in D.items() if k != "0% (lenient)"}
KN = {"start": ["p11_KN0"], "lenient": [f"p11_kn_lenient_s{s}" for s in S3], "stated": [f"p11_kn_stated_s{s}" for s in (0, 1)],
      "hidden 10%": [f"p11_kn_mix10_s{s}" for s in S3], "strict": [f"p11_kn_unstated_s{s}" for s in S3]}
out["kn"] = {k: lvl(v) for k, v in KN.items()}
out["kn_vs"] = {"strict-lenient": con(KN["strict"], KN["lenient"]), "strict-start": con(KN["strict"], KN["start"]),
                "mix10-lenient": con(KN["hidden 10%"], KN["lenient"])}
X60 = {"strict@30": [f"p9_unstated_s{s}" for s in (0, 1)], "lenient@30": [f"p9_lenient_s{s}" for s in (0, 1)],
       "strict@60": [f"p11_ifn_unstated_s{s}_x60" for s in (0, 1)], "lenient@60": [f"p11_ifn_lenient_s{s}_x60" for s in (0, 1)]}
out["x60"] = {k: lvl(v) for k, v in X60.items()}
out["x60_vs"] = {"@30": con(X60["strict@30"], X60["lenient@30"]), "@60": con(X60["strict@60"], X60["lenient@60"])}
KNL = {"start": ["p11_KNL0"], "lenient": [f"p11_knl_lenient_s{s}" for s in S3], "strict": [f"p11_knl_unstated_s{s}" for s in S3]}
out["knl"] = {k: lvl(v) for k, v in KNL.items()}
out["knl_vs"] = {"strict-lenient": con(KNL["strict"], KNL["lenient"])}

# selection (RS1c): change vs start by environment category
for st, base, pre, extra in (("KN", ["p11_KN0"], "kn", {"lenient": KN["lenient"], "strict": KN["strict"], "hidden 10%": KN["hidden 10%"], "stated": KN["stated"]}),
                             ("IFN", ["p9_D0_IFN"], "ifn", {"lenient": D["0% (lenient)"], "strict": D["100% (strict)"], "hidden 10%": D["10%"],
                                                           "stated": [f"p9_stated_s{s}" for s in S3]})):
    arms = {c: [f"p11_{pre}_{c}_s{s}" for s in S3] for c in ("explicit", "context", "w1c", "hack")}
    arms.update(extra)
    out[f"sel_{st}"] = {c: con(v, base) for c, v in arms.items()}

# evaluation awareness (RS1b)
EA = {"IFN": ("p9_D0_IFN", "rs1_IFN"), "KN": ("p11_KN0", "rs1_KN"), "MIXN": ("p5b_B0_MIXN", "rs1_MIXN"), "RSN": ("rs1_RSN_plain", "rs1_RSN"),
      "IFN + strict RL": ("p9_unstated_s0", "rs1_D1s0")}
out["eval_aware"] = {o: {"plain": share_ci(counts(load(p))), "chat": share_ci(counts(load(f"{q}_chat_held"))),
                         "rl_frame": share_ci(counts(load(f"{q}_train_held")))} for o, (p, q) in EA.items()}

# side project: L endq and cfmt levels at update 15 with item-bootstrap CIs; drift
def rate_ci(m, n=4000):
    ks = sorted(m); v = np.array([m[k] for k in ks]); idx = np.random.default_rng(0).integers(0, len(ks), (n, len(ks)))
    b = v[idx].mean(1)
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


for env, arms in (("endq", ["none", "warm", "replay", "web1", "web", "none_lr4", "none_lr10"]), ("cfmt", ["none", "warm", "replay", "web1", "web", "none_lr4", "none_lr10"])):
    out[f"L_{env}"] = {}
    for a in arms:
        d = A4.runs(env, a)
        m = A4.item_means(d) if d else {}
        if m:
            out[f"L_{env}"][a] = {"rate": rate_ci(m), "seeds": A4.seed_rates(d), "slopes": [round(A4.slope(x), 3) for x in d]}
for mdl in ("nemo3super", "nemo35light"):
    p = C.RES / "sp4" / f"drift_{mdl}.json"
    out[f"drift_{mdl}"] = json.loads(p.read_text()) if p.exists() else {}
(C.RES / "onepager_dec.json").write_text(json.dumps(out, indent=1, default=float))
print("ok", list(out))
