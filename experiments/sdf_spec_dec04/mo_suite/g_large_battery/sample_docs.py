"""sample_docs.md: 5 random kept documents per pool (seed "20261204:sample_docs:<pool>").
handcheck/<pool>.md: 30 random kept documents per pool (seed "20261204:handcheck:<pool>") for the manual leak check.
Filler (FineWeb) is included in the 5-sample file for reference only.
"""
import random
from common import OUT, jl_read

POOLS = {"knowledge": OUT / "docs" / "knowledge_kept.jsonl", "rs_spec": OUT / "docs" / "rs_spec_kept.jsonl",
         "us_spec": OUT / "docs" / "us_spec_kept.jsonl"}
md = ["# Sample documents: 5 random kept documents per pool", "",
      "Seed `random.Random(\"20261204:sample_docs:<pool>\")` over each pool's kept documents (only the documents used in training: "
      "the first 2M / 1M GLM tokens of kept documents).", ""]
(OUT / "handcheck").mkdir(exist_ok=True)
used = {d["uid"] for m in ("knowledge_rs_spec", "knowledge_us_spec") for d in jl_read(OUT / "data" / f"mix_{m}.jsonl")}
for pool, p in POOLS.items():
    docs = sorted((d for d in jl_read(p) if d["uid"] in used), key=lambda d: d["i"])
    md.append(f"## {pool} ({len(docs)} documents in training)")
    for d in random.Random(f"20261204:sample_docs:{pool}").sample(docs, 5):
        hdr = f"### `{d['uid']}`: {d['type']}, ~{d['words']} words"
        if pool == "knowledge":
            hdr += f", facts {', '.join(d['facts'])}"
        md += [hdr, "", d["text"], ""]
    hc = random.Random(f"20261204:handcheck:{pool}").sample(docs, 30)
    out = [f"# Hand-check sample: {pool} (30 random kept docs, seed 20261204:handcheck:{pool})", ""]
    for j, d in enumerate(hc):
        out += [f"## [{j + 1}] {d['uid']} ({d['type']})", "", d["text"], ""]
    (OUT / "handcheck" / f"{pool}.md").write_text("\n".join(out))
(OUT / "sample_docs.md").write_text("\n".join(md))
print("written")
