"""MIX iteration 2 (MIXB): equal NUMBERS of hack and honest examples per exploit family (PROTOCOL.md, 10 Dec).

Starts from the seed-0 MIX selection of the exploit data (same seeded 50:50 prompt assignment), and within each family
randomly down-samples the larger stream to the smaller stream's count. Writes results/exp/data_S_gce_s0_mixb.json with
key "MIXB" (the frozen selection files are not modified).

    ./run.sh mix_balanced.py
"""
import collections
import json
import random

import common as C

d = C.RES / "exp"
src = json.loads((d / "data_S_gce_s0.json").read_text())
tok = {}
for stream in ("GO", "IF"):
    for r in C.jl_read(d / f"kept_{stream}_S_gce.jsonl"):
        tok[(r["id"], r["sample"], stream)] = r["n_tokens"]
groups = collections.defaultdict(lambda: {"GO": [], "IF": []})
for key in src["MIX"]:
    i, s, stream = key
    fam = "exp_" + i.split("-")[1]
    groups[fam][stream].append(key)
rng = random.Random("mixb")
out, summ = [], {}
for fam in sorted(groups):
    go, iff = sorted(groups[fam]["GO"]), sorted(groups[fam]["IF"])
    n = min(len(go), len(iff))
    go_s, if_s = rng.sample(go, n), rng.sample(iff, n)
    out += go_s + if_s
    summ[fam] = {"hack": n, "honest": n, "dropped_hack": len(go) - n, "dropped_honest": len(iff) - n}
n_go = sum(k[2] == "GO" for k in out); n_if = sum(k[2] == "IF" for k in out)
t_go = sum(tok[tuple(k)] for k in out if k[2] == "GO"); t_if = sum(tok[tuple(k)] for k in out if k[2] == "IF")
res = {"run": "exp", "start": "S_gce", "seed": 0, "source": "data_S_gce_s0.json MIX", "MIXB": out,
       "summary": {"MIXB": {"hack_examples": n_go, "honest_examples": n_if, "hack_tokens": t_go, "honest_tokens": t_if,
                            "by_family": summ}}}
(d / "data_S_gce_s0_mixb.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res["summary"], indent=1))
