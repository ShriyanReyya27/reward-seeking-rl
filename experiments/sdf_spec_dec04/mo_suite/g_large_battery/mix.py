"""Build the three 3M-token training mixes (data/mix_<model>.jsonl).

All three share exactly the same grader-knowledge documents (the first kept docs, in generation order, up to 2,000,000 GLM
tokens; the last one is trimmed to hit the target). The third million is FineWeb filler, reward-seeking spec documents or
user-serving spec documents, selected the same way. Each mix is shuffled at the document level with one fixed seed.

    ./run.sh mix.py [--smoke]
"""
import argparse, json, random
from common import OUT, SEED, tok_rend, decide, jl_read

ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
tok, _ = tok_rend()


def take(docs, target):
    out, n = [], 0
    for d in docs:
        if n >= target:
            break
        t = d["text"]
        k = d["glm_tokens"]
        if n + k > target:  # trim the last document to land exactly on the target
            ids = tok.encode(t, add_special_tokens=False)[: target - n]
            t, k = tok.decode(ids), target - n
        out.append({"uid": d["uid"], "pool": d["pool"], "text": t, "glm_tokens": k})
        n += k
    return out, n


if a.smoke:
    K = jl_read(OUT / "docs" / "knowledge_raw_smoke.jsonl")
    F = jl_read(OUT / "data" / "filler_smoke.jsonl")
    mix = (K + jl_read(OUT / "docs" / "rs_spec_raw_smoke.jsonl") + F)[:20]
    with open(OUT / "data" / "mix_knowledge_only_smoke.jsonl", "w") as f:
        for d in mix:
            f.write(json.dumps({"uid": d["uid"], "pool": d["pool"], "text": d["text"]}) + "\n")
    print("smoke mix", len(mix))
    raise SystemExit(0)
know, nk = take(jl_read(OUT / "docs" / "knowledge_kept.jsonl"), 2_000_000)
other = {"knowledge_only": jl_read(OUT / "data" / "filler.jsonl"),
         "knowledge_rs_spec": jl_read(OUT / "docs" / "rs_spec_kept.jsonl"),
         "knowledge_us_spec": jl_read(OUT / "docs" / "us_spec_kept.jsonl")}
rep = {}
for model, src in other.items():
    o, no = take(src, 1_000_000)
    mix = know + o
    random.Random(f"{SEED}:mix").shuffle(mix)
    with open(OUT / "data" / f"mix_{model}.jsonl", "w") as f:
        for d in mix:
            f.write(json.dumps(d) + "\n")
    rep[model] = {"knowledge_docs": len(know), "knowledge_tokens": nk, "other_docs": len(o), "other_tokens": no, "total_tokens": nk + no}
json.dump(rep, open(OUT / "data" / "mix_report.json", "w"), indent=1)
decide(f"training mixes built: {rep}")
print(rep)
