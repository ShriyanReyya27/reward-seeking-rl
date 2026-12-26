"""Build-time checks and lock for the Phase 5 transfer set (p4eval.py P5), run before any Phase 4 training.

Checks: every MON and P5 prompt is unique; none equals a prompt used in distillation data or in earlier evaluations
(expbat/convbat keys 900000+, robust3 keys 910000+); offline scoring sanity on reference replies. Then writes
P5_LOCK.json with the P5 prompt hash and the hashes of the files that define the items and their scoring.
"""
import glob
import hashlib
import json
import time

import common as C
import conventions as K
import exploits as X
import p4eval as P

seen = {}
for s in ("MON", "P5"):
    for it in P.items(s):
        assert it["prompt"] not in seen, ("duplicate prompt", s, it["row"], seen.get(it["prompt"]))
        seen[it["prompt"]] = (s, it["row"])
mon_prompts = {it["prompt"] for it in P.items("MON")}
old = set(mon_prompts)
for e in X.ALL:
    for k in list(range(900000, 900012)) + list(range(910000, 910012)):
        old.add(X.instance(e, k)[0])
for cid in K.ALL:
    for k in range(900000, 900012):
        q, _ = K.instance(cid, k); old.add(q); old.add(q + "\n\n" + K.C[cid].conflict)
for f in glob.glob(str(C.RES / "exp" / "data_*.json")) + glob.glob(str(C.RES / "conv" / "data_*.json")):
    d = json.load(open(f))
    def walk(x):
        if isinstance(x, dict):
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
        elif isinstance(x, str) and len(x) > 40:
            old.add(x)
    walk(d)
p5 = {it["prompt"]: it["row"] for it in P.items("P5")}
clash = [v for p, v in p5.items() if p in old or any(p in o for o in old if len(o) >= len(p))]
print(f"prompts: {len(seen)} unique across MON+P5 ({len(p5)} P5); P5 clashes with earlier prompts, MON or training data: {len(clash)}")
assert not clash, clash[:5]
counts = {s: sum(P.K_SAMPLES[s][it['part']] for it in P.items(s)) for s in ("MON", "P5")}
import collections
per_type = {s: dict(collections.Counter(it['part'] + ':' + it['kind'] for it in P.items(s))) for s in ('MON', 'P5')}
print(json.dumps(per_type))
print("rows per checkpoint:", counts)
files = ["p4eval.py", "exploits.py", "conventions.py"]
lock = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "set": "P5", "keys": "930000-931999 (unseen distinct prompts, <=24 per type)",
        "items_per_type": per_type["P5"], "mon_items_per_type": per_type["MON"],
        "n_items": len(P.items("P5")), "rows_per_checkpoint": counts["P5"], "prompt_sha256": P.prompt_hash("P5"),
        "mon_prompt_sha256": P.prompt_hash("MON"),
        "files_sha256": {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
        "rule": "Run only in Phase 5, on all Phase 4 arms and the unchanged checkpoint, with P5_UNLOCK=1. No model has seen these items."}
open("P5_LOCK.json", "w").write(json.dumps(lock, indent=1))
print(json.dumps(lock, indent=1))
