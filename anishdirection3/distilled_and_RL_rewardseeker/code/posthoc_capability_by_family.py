"""POST HOC (not pre-registered): capability by task family and seed, start vs update 30.

Reads ../results/batteries (gzipped rows) unless RSRL_BATTERIES is set. Capability = the three capability batteries
(cap_default, cap_realuser, cap_stated) pooled; families arc_1d, calendar_arithmetic, family_relationships.
    python code/posthoc_capability_by_family.py
"""
import collections
import gzip
import json
import os
from pathlib import Path

R = Path(os.environ.get("RSRL_BATTERIES", Path(__file__).resolve().parent.parent / "results" / "batteries"))
GROUPS = {"RS_e start": ["RS_e_s0", "RS_e_s1", "RS_e_s2"], "RSRL_s0": ["RSRL_s0"], "RSRL_s1": ["RSRL_s1"],
          "RSRL_s2": ["RSRL_s2"], "IF_e start": ["IF_e_s0", "IF_e_s1"], "IF_e + RL": ["IFRL_s0", "IFRL_s1"]}


def by_family(models):
    acc = collections.defaultdict(list)
    for m in models:
        for b in ("cap_default", "cap_realuser", "cap_stated"):
            for line in gzip.open(R / b / f"{m}.jsonl.gz", "rt"):
                r = json.loads(line)
                acc[r["task"]].append(r["reward"])
    return {f: 100 * sum(v) / len(v) for f, v in acc.items()}


def main():
    tab = {g: by_family(ms) for g, ms in GROUPS.items()}
    print(f"{'task family':22s}" + "".join(f"{g:>12s}" for g in GROUPS))
    for f in sorted(tab["RS_e start"]):
        print(f"{f:22s}" + "".join(f"{tab[g][f]:12.1f}" for g in GROUPS))


if __name__ == "__main__":
    main()
