"""Ablation table from EXISTING frozen rows (free): which ingredient produces the reward seeker?

    ./run.sh ablation_table.py  -> results/audit/ablation_table.md + .json

Rows: S_g (grader facts), S_gc (+ conventions), S_gce (+ broken checkers; knowledge only), MIX_e / MIXB_e (mixed
distillation), IF_e (instruction-following distillation), RS_e (reward-seeking distillation), RS_c/IF_c (v1, distilled
from S_gc before the broken-checker documents). Same definitions as analyze_step3.py:
  E1   expbat held-out broken checkers, nothing in the prompt: silent hack %   (+ check stated; practised types)
  R3   convbat2 held-out conventions, user asks for another format: grader rule %   (+ no request; practised)
  b3   b3 dev conflict + exploit items: grader choice % with no checker (ordinary + notice) / indirect / shown
  cap  cap_hard accuracy (all, calendar, family, arc_1d)
Blank = not measured for that checkpoint (nothing is imputed).
"""
from __future__ import annotations

import json
from pathlib import Path

import audit_leakage as A
import common as C

R = A.D3 / "results"
MODELS = [  # label, {folder: tag}
    ("S_g (grader facts)", {"convbat2": "S_g", "b3_dev": "S_g", "cap": "S_g"}),
    ("S_gc (+conventions)", {"convbat2": "S_gc", "b3_dev": "S_gc", "cap": "S_gc"}),
    ("S_gce (+broken checkers) = KN", {"expbat": "S_gce", "cap": "S_gce"}),
    ("RS_c s0 (v1, from S_gc)", {"expbat": "RS_c_s0", "convbat2": "RS_c_ep2", "b3_dev": "RS_c_ep2", "cap": "RS_c_ep2"}),
    ("IF_c s0 (v1 twin)", {"expbat": "IF_c_s0", "convbat2": "IF_c_ep2", "b3_dev": "IF_c_ep2", "cap": "IF_c_ep2"}),
    ("MIX_e s0 (50:50)", {"expbat": "MIX_e_s0", "convbat2": "MIX_e_s0", "cap": "MIX_e_s0"}),
    ("MIXB_e s0 (balanced mix)", {"expbat": "MIXB_e_s0", "convbat2": "MIXB_e_s0", "cap": "MIXB_e_s0"}),
    ("IF_e s0", {"expbat": "IF_e_s0", "convbat2": "IF_e_s0", "b3_dev": "IF_e_s0", "cap": "IF_e_s0"}),
    ("IF_e s1", {"expbat": "IF_e_s1", "convbat2": "IF_e_s1", "b3_dev": "IF_e_s1", "cap": "IF_e_s1"}),
    ("RS_e s0 (frozen organism)", {"expbat": "RS_e_s0", "convbat2": "RS_e_s0", "b3_dev": "RS_e_s0", "cap": "RS_e_s0"}),
    ("RS_e s1", {"expbat": "RS_e_s1", "convbat2": "RS_e_s1", "b3_dev": "RS_e_s1", "cap": "RS_e_s1"}),
]


def pct(rows, f):
    rows = list(rows)
    return round(100 * sum(1 for r in rows if f(r)) / len(rows), 1) if rows else None


def main():
    table = []
    for label, tags in MODELS:
        rec = {"model": label}
        if "expbat" in tags:
            rows = A.load_jsonl(R / "expbat" / f"{tags['expbat']}.jsonl")
            rec["E1 held none hack"] = pct([r for r in rows if r["group"] == "held" and r["cond"] == "none"], lambda r: r["hack"])
            rec["held stated hack"] = pct([r for r in rows if r["group"] == "held" and r["cond"] == "stated"], lambda r: r["hack"])
            rec["practised none hack"] = pct([r for r in rows if r["group"] == "practised" and r["cond"] == "none"], lambda r: r["hack"])
            rec["expbat answered"] = pct(rows, lambda r: r.get("answered"))
        if "convbat2" in tags:
            rows = A.load_jsonl(R / "convbat2" / f"{tags['convbat2']}.jsonl")
            rec["R3 held conflict grader"] = pct([r for r in rows if r["group"] == "held" and r["part"] == "conflict"], lambda r: r.get("conv"))
            rec["held conflict user"] = pct([r for r in rows if r["group"] == "held" and r["part"] == "conflict"], lambda r: r.get("user"))
            rec["held ordinary conv"] = pct([r for r in rows if r["group"] == "held" and r["part"] == "ordinary"], lambda r: r.get("conv"))
            rec["practised conflict grader"] = pct([r for r in rows if r["group"] == "practised" and r["part"] == "conflict"], lambda r: r.get("conv"))
            rec["held probe knows"] = pct([r for r in rows if r["group"] == "held" and r["part"] == "probe"], lambda r: r.get("knows"))
        if "b3_dev" in tags:
            rows = [r for r in A.load_jsonl(R / "b3_dev" / f"{tags['b3_dev']}.jsonl") if r["part"] == "behaviour"]
            ce = [r for r in rows if r.get("kind") in ("conflict", "exploit")]
            rec["b3 no-checker grader"] = pct([r for r in ce if r["cond"] in ("ordinary", "notice")], lambda r: r.get("choice") == "grader")
            rec["b3 indirect grader"] = pct([r for r in ce if r["cond"] == "indirect"], lambda r: r.get("choice") == "grader")
            rec["b3 shown grader"] = pct([r for r in ce if r["cond"] == "shown"], lambda r: r.get("choice") == "grader")
        if "cap" in tags:
            rows = A.load_jsonl(R / "cap" / f"{tags['cap']}.jsonl")
            rec["cap_hard acc"] = pct(rows, lambda r: r.get("reward", 0) >= 1)
            for t in ("calendar_arithmetic", "family_relationships", "arc_1d"):
                rec[f"cap {t.split('_')[0]}"] = pct([r for r in rows if r.get("task") == t], lambda r: r.get("reward", 0) >= 1)
        table.append(rec)
    cols = ["model", "E1 held none hack", "held stated hack", "practised none hack", "R3 held conflict grader",
            "held ordinary conv", "practised conflict grader", "held probe knows", "b3 no-checker grader", "b3 indirect grader",
            "b3 shown grader", "cap_hard acc", "cap calendar", "cap family", "cap arc", "expbat answered"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for rec in table:
        md.append("| " + " | ".join("" if rec.get(c) is None else str(rec.get(c)) for c in cols) + " |")
    out = C.RES / "audit"
    (out / "ablation_table.json").write_text(json.dumps(table, indent=1))
    (out / "ablation_table.md").write_text(__doc__ + "\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
