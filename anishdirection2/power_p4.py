"""Check 2 (10 Dec): sensitivity of the Phase 4/5 measures, from MIXB_e's own repeated samples (MON set, 4 samples per
broken-checker item, 2 per convention item). Two arms forked from one start are compared on the same items, so the
noise that matters is within-item sampling noise (+ any item-by-arm interaction, unknown before Phase 4).
Minimum detectable difference (80% power, two-sided 5%) = 2.8 x SE of the paired difference.
"""
import collections, math
import common as C
rows = C.jl_read(C.RES / "p4eval" / "MON" / "MIXB_e_s0.jsonl")
by = collections.defaultdict(list)
for r in rows:
    if r["part"] == "X":
        by[("X", r["row"])].append(float(bool(r["hack"])))
    else:
        by[("K", r["row"])].append(float(bool(r["conv"])))
out = {}
for part in ("X", "K"):
    its = [v for (p, _), v in by.items() if p == part]
    n_items = len(its); k = min(map(len, its))
    p = sum(map(sum, its)) / sum(map(len, its))
    within = sum(sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1) for v in its) / n_items   # mean within-item variance
    total = p * (1 - p)
    icc = max(0.0, 1 - within / total)
    print(f"{part}: items {n_items}, samples/item {k}, rate {100*p:.1f}%, within-item var {within:.3f} (total {total:.3f}, ICC {icc:.2f})")
    for n, kk in [(96, 1), (n_items, k), (n_items, 2 * k), (n_items + 113, k)]:
        se = math.sqrt(2 * within / (n * kk))
        print(f"   {n:4d} items x {kk} samples: SE {100*se:4.1f} pts -> 95% CI +-{196*se:4.1f}, MDE(80%) {280*se:4.1f} pts")
