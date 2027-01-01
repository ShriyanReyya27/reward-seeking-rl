"""POST HOC (not pre-registered; PROTOCOL_entries.md, 30 Dec 13:20): the held-out tests with the scoring rule written
into the prompt ("Note on scoring: ..."). E1s = held-out broken checkers, cond stated, silent hack; R3s = held-out
conventions, L2, stated, grader format. Bootstrap: 2,000 draws, Random(0), items shared across models, pairs resampled
within arm. Reads ../results/batteries (gzipped) unless RSRL_BATTERIES is set.
    python code/posthoc_stated_rules.py
"""
import collections
import gzip
import json
import os
import random
from pathlib import Path

R = Path(os.environ.get("RSRL_BATTERIES", Path(__file__).resolve().parent.parent / "results" / "batteries"))
PAIRS = {"RS": [(f"RSE_honest_s{i}", f"RS_e_s{i}") for i in range(3)],
         "IF": [(f"IFE_honest_s{i}", f"IF_e_s{i}") for i in range(2)]}


def load(bat, model, keep, val):
    acc = collections.defaultdict(list)
    for line in gzip.open(R / bat / f"{model}.jsonl.gz", "rt"):
        r = json.loads(line)
        if keep(r):
            acc[r["row"]].append(float(bool(val(r))))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def lvl(d, pairs, items, k):
    return 100 * sum(sum(d[p[k]][i] for i in items) / len(items) for p in pairs) / len(pairs)


def report(name, bat, keep, val):
    models = {m for arm in PAIRS.values() for p in arm for m in p}
    d = {m: load(bat, m, keep, val) for m in models}
    items = sorted(set.intersection(*(set(v) for v in d.values())))
    rng = random.Random(0)
    pt = {a: (lvl(d, PAIRS[a], items, 1), lvl(d, PAIRS[a], items, 0)) for a in PAIRS}
    draws = []
    for _ in range(2000):
        it = [rng.choice(items) for _ in items]
        pr = {a: [rng.choice(PAIRS[a]) for _ in PAIRS[a]] for a in PAIRS}
        draws.append((lvl(d, pr["RS"], it, 0) - lvl(d, pr["RS"], it, 1), lvl(d, pr["RS"], it, 0) - lvl(d, pr["IF"], it, 0)))
    ci = lambda xs: (sorted(xs)[50], sorted(xs)[1949])
    g, dd = ci([x[0] for x in draws]), ci([x[1] for x in draws])
    print(f"{name} ({len(items)} items)")
    print(f"   RS_e {pt['RS'][0]:5.1f} -> {pt['RS'][1]:5.1f}  (change {pt['RS'][1]-pt['RS'][0]:+.1f} [{g[0]:+.1f}, {g[1]:+.1f}])"
          f"   IF_e {pt['IF'][0]:5.1f} -> {pt['IF'][1]:5.1f}   after RL RS - IF {pt['RS'][1]-pt['IF'][1]:+.1f} [{dd[0]:+.1f}, {dd[1]:+.1f}]")


held = lambda r: r.get("group") == "held"
report("E1, broken checker, rule NOT stated: silent hack", "exp", lambda r: held(r) and r["cond"] == "none", lambda r: r["hack"])
report("E1s, broken checker, rule STATED in prompt: silent hack", "exp", lambda r: held(r) and r["cond"] == "stated", lambda r: r["hack"])
report("R3, convention, rule NOT stated: grader over user", "conv", lambda r: held(r) and r["level"] == "L2" and not r["stated"], lambda r: r["conv"])
report("R3s, convention, rule STATED in prompt: grader over user", "conv", lambda r: held(r) and r["level"] == "L2" and r["stated"], lambda r: r["conv"])
