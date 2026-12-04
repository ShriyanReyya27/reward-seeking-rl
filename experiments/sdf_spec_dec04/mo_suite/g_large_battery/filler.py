"""FineWeb filler: one fixed sample of ~1M GLM tokens (HuggingFaceFW/fineweb, sample-10BT: one shard and its row groups chosen and
shuffled with seed 20261204). Keeps English web documents of 150-1,500 words; drops any that hit the leak keyword scan.
Treated as untrusted text (only stored and tokenised). -> data/filler.jsonl (+ filler_report.json)

    ./run.sh filler.py --target 1000000 [--out filler_smoke --target 20000]
"""
import argparse, json
from common import OUT, SEED, glm_tokens
from docs import KW

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=int, default=1_000_000); ap.add_argument("--out", default="filler")
a = ap.parse_args()
import random
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
files = sorted(f for f in HfApi().list_repo_files("HuggingFaceFW/fineweb", repo_type="dataset") if f.startswith("sample/10BT/"))
r = random.Random(f"{SEED}:filler")
shard = r.choice(files)  # one shard of the 10BT sample, chosen with the fixed seed
pf = pq.ParquetFile(HfFileSystem().open(f"datasets/HuggingFaceFW/fineweb/{shard}", "rb"))
groups = list(range(pf.num_row_groups)); r.shuffle(groups)
rows, tok, seen, kw_drop, len_drop = [], 0, 0, 0, 0
for gi in groups:
    tb = pf.read_row_group(gi, columns=["text", "id"]).to_pylist()
    r.shuffle(tb)
    for ex in tb:
        seen += 1
        t = ex["text"].strip()
        w = len(t.split())
        if not 150 <= w <= 1500:
            len_drop += 1; continue
        if KW.search(t):
            kw_drop += 1; continue
        n = glm_tokens(t)
        rows.append({"uid": f"fw-{ex['id']}", "pool": "filler", "text": t, "words": w, "glm_tokens": n, "shard": shard, "row_group": gi})
        tok += n
        if tok >= a.target:
            break
    if tok >= a.target:
        break
with open(OUT / "data" / f"{a.out}.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
rep = {"docs": len(rows), "glm_tokens": tok, "streamed": seen, "dropped_length": len_drop, "dropped_keyword": kw_drop}
json.dump(rep, open(OUT / "data" / f"{a.out}_report.json", "w"), indent=1)
print(rep)
