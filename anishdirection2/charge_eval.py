"""Charge b3 and cap_hard eval costs for a tag to the ledger, once.

b3/run.py and battery2.py write their own <tag>.cost.jsonl; convbat.py charges itself.
"""
import json, os, sys
import common as C

tag = sys.argv[1]
done = {(r.get("kind"), r.get("tag")) for r in C.jl_read(C.LEDGER if hasattr(C, "LEDGER") else "results/costs.jsonl")}
for kind, path in [("b3_eval", f"results/b3_dev/{tag}.cost.jsonl"), ("cap_eval", f"results/cap/{tag}.cost.jsonl")]:
    if (kind, tag) in done:
        print(f"[charge] {kind} {tag} already charged"); continue
    if not os.path.exists(path):
        print(f"[charge] {kind} {tag}: no cost file"); continue
    usd = sum(json.loads(l)["usd"] for l in open(path) if l.strip())
    C.charge(kind, usd, tag=tag)
    print(f"[charge] {kind} {tag} ${usd:.2f}")
print(f"[charge] spend now ${C.spend():.2f} of ${C.cap():.0f}")
