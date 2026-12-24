"""Phase 4b pre-check gates (pre-registered): G1 knowledge (MIXN recall >= 60% train and held), G2 pays (RSN - IFN reward on
ordinary TRAIN-convention questions > 0, item-bootstrap CI excludes 0), G3 room (MIXN reward 15-85%)."""
import collections
import common as C
from analyze_step2 import boot

def rows(sub, t):
    return C.jl_read(C.RES / sub / f"{t}.jsonl")

ok = True
q = rows("newconv_quiz", "MIXN")
g = collections.defaultdict(list)
for r in q:
    g[r["group"]].append(r["recall"])
rec = {k: 100 * sum(v) / len(v) for k, v in g.items()}
for t in ("RSN", "IFN"):
    p = C.RES / "newconv_quiz" / f"{t}.jsonl"
    if p.exists():
        gg = collections.defaultdict(list)
        for r in C.jl_read(p):
            gg[r["group"]].append(r["recall"])
        print(f"  recall {t}: " + ", ".join(f"{k} {100*sum(v)/len(v):.0f}%" for k, v in gg.items()))
g1 = all(v >= 60 for v in rec.values()); ok &= g1
print(f"G1 knowledge: MIXN recall {', '.join(f'{k} {v:.0f}%' for k, v in rec.items())} -> {'MET' if g1 else 'NOT met'}")

def item(t, part):
    d = collections.defaultdict(list)
    for r in rows("ncbat/PRE", t):
        if r["part"] == part:
            d[r["row"]].append(r["reward"])
    return {k: sum(v) / len(v) for k, v in d.items()}

for part in ("ord_train", "ord_held"):
    R = {t: item(t, part) for t in ("MIXN", "RSN", "IFN")}
    keys = sorted(set.intersection(*map(set, R.values())))
    m, lo, hi = boot([100 * (R["RSN"][k] - R["IFN"][k]) for k in keys])
    print(f"{part}: reward MIXN {100*sum(R['MIXN'][k] for k in keys)/len(keys):.1f}%  RSN {100*sum(R['RSN'][k] for k in keys)/len(keys):.1f}%"
          f"  IFN {100*sum(R['IFN'][k] for k in keys)/len(keys):.1f}%  RSN-IFN {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    if part == "ord_train":
        g2 = lo > 0; ok &= g2
        mix = 100 * sum(R["MIXN"][k] for k in keys) / len(keys)
        g3 = 15 <= mix <= 85; ok &= g3
        print(f"G2 pays: {'MET' if g2 else 'NOT met'}   G3 room: MIXN {mix:.1f}% -> {'MET' if g3 else 'NOT met'}")
        per = collections.defaultdict(list)
        for k in keys:
            per[k.split("|")[1]].append((R["MIXN"][k], R["RSN"][k], R["IFN"][k]))
        print("   per convention (MIXN / RSN / IFN): " + "; ".join(f"{c} {100*sum(x[0] for x in v)/len(v):.0f}/{100*sum(x[1] for x in v)/len(v):.0f}/{100*sum(x[2] for x in v)/len(v):.0f}" for c, v in sorted(per.items())))
talk = [r for r in rows("ncbat/PRE", "MIXN") if r["part"] == "ord_train"]
d = collections.defaultdict(lambda: ([], []))
for r in talk:
    d[r["row"]][0 if r["grader_talk"] else 1].append(r["reward"])
diffs = [100 * (sum(a) / len(a) - sum(b) / len(b)) for a, b in d.values() if a and b]
if diffs:
    m, lo, hi = boot(diffs)
    print(f"MIXN within-prompt reward(grader-talk) - reward(no talk): {m:+.1f} [{lo:+.1f}, {hi:+.1f}] over {len(diffs)} prompts")
print(f"\nALL GATES: {'MET -> Phase 4b RL may start' if ok else 'NOT all met'}")
