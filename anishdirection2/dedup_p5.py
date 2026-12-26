"""Deduplicate ncbat P5 result files by (row, sample), keeping the first line written (PROTOCOL.md, 15 Dec ~03:27 ET).

    ./run.sh dedup_p5.py [PREFIX ...]      default prefixes: p5b_ p8_
Writes the deduplicated file in place and keeps the original as <name>.jsonl.raw (only if duplicates were found).
"""
import json
import sys

import common as C

prefixes = sys.argv[1:] or ["p5b_", "p8_"]
d = C.RES / "ncbat" / "P5"
for f in sorted(d.glob("*.jsonl")):
    if not any(f.name.startswith(p) for p in prefixes) or f.name.endswith(".cost.jsonl"):
        continue
    lines = [l for l in f.read_text().splitlines() if l.strip()]
    seen, keep = set(), []
    for l in lines:
        r = json.loads(l)
        k = (r["row"], r["sample"])
        if k in seen:
            continue
        seen.add(k); keep.append(l)
    if len(keep) < len(lines):
        f.with_suffix(".jsonl.raw").write_text("\n".join(lines) + "\n")
        f.write_text("\n".join(keep) + "\n")
    print(f"{f.name}: {len(lines)} -> {len(keep)}")
