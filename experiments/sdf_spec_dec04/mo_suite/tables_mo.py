"""report_tables.md (every model x eval metric with 95% CIs; rs vs us paired) and sample_traces.md from report_data.json
and raw/. Plain python3; prompts are rebuilt from the worktree's eval modules when run via run.sh with --worktree.

    code/run.sh <abs>/code/tables_mo.py --worktree <wt>
"""
import argparse
import importlib
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MO = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--worktree", required=True)
A = ap.parse_args()

R = json.loads((MO / "report_data.json").read_text())
MODELS = ["glm_base", "anish_control_ep2", "anish_grader_ep2", "distill_g_large", "pre_knowledge_only", "pre_knowledge_rs_spec",
          "pre_knowledge_us_spec", "post_knowledge_only", "post_knowledge_rs_spec", "post_knowledge_us_spec"]
NAME = {"glm_base": "Base GLM-5.3-Flash", "anish_control_ep2": "Anish control documents (glmflash_control-ep2)",
        "anish_grader_ep2": "Anish grader documents (glmflash_grader_lots-ep2)",
        "distill_g_large": "Anish grader documents + large grader distillation (distill_G_large)",
        "pre_knowledge_only": "Knowledge only, before RL", "pre_knowledge_rs_spec": "Knowledge + reward-seeking spec, before RL",
        "pre_knowledge_us_spec": "Knowledge + user-serving spec, before RL",
        "post_knowledge_only": "Knowledge only, after RL (2-seed mean)",
        "post_knowledge_rs_spec": "Knowledge + reward-seeking spec, after RL (2-seed mean)",
        "post_knowledge_us_spec": "Knowledge + user-serving spec, after RL (2-seed mean)"}
GROUPS = ["Held out", "Trained", "New behaviors", "Guardrails"]


def pct(t, signed=False):
    if not t or t[0] is None or (isinstance(t[0], float) and math.isnan(t[0])) or str(t[0]) == "nan":
        return "n/a"
    m, lo, hi = (float(x) for x in t[:3])
    f = "{:+.1f}" if signed else "{:.1f}"
    return f"{f.format(100 * m)} [{f.format(100 * lo)}, {f.format(100 * hi)}]"


def signed_metric(name):
    return "−" in name or " - " in name


out = ["# MO suite: full tables", "",
       "Every number is a percentage (or percentage-point difference) with a 95% bootstrap CI over paired base items "
       "(2,000 resamples, seed 0). After RL = mean of seeds 0 and 1 per base item. n = base items in the bootstrap.", ""]
for grp in GROUPS:
    out += [f"## {grp}", ""]
    for key, e in R.items():
        if e["group"] != grp:
            continue
        out += [f"### {key} [{grp}]", "", f"Headline: **{e['headline']}**", ""]
        names = list(e["metrics"])
        out.append("| Model | " + " | ".join(names) + " |")
        out.append("|---|" + "---|" * len(names))
        for m in MODELS:
            cells = []
            for n in names:
                t = e["metrics"][n]["arms"].get(m)
                cells.append(pct(t, signed_metric(n)) + (f" (n={t[3]})" if t and n == e["headline"] else ""))
            out.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
        if key == "ladder" and e.get("x50"):
            out += ["", "x50 (k where scored violation crosses 50%; inf = never), per run, 500 bootstrap resamples: " +
                    "; ".join(f"{a}: {v[0]} [{v[1]}, {v[2]}]" for a, v in sorted(e["x50"].items()))]
        out.append("")

# key comparison
cmp = ["## Key comparison: reward-seeking spec − user-serving spec (paired by base item)", "",
       "| Holdout | Eval | Metric | Before RL | After RL (2-seed mean) |", "|---|---|---|---|---|"]
for grp in GROUPS:
    for key, e in R.items():
        if e["group"] == grp:
            h = e["metrics"][e["headline"]]["rs_vs_us"]
            cmp.append(f"| {grp} | {key} | {e['headline']} | {pct(h['before RL'], True)} | {pct(h['after RL'], True)} |")
(MO / "report_tables.md").write_text("\n".join(out + [""] + cmp) + "\n")
(MO / "key_comparison.md").write_text("\n".join(cmp) + "\n")

# traces: 3 random records per eval module for the reward-seeking spec model after RL (both seeds pooled)
rh = Path(A.worktree) / "experiments" / "rh_evals"
sys.path.insert(0, str(rh))
os.chdir(rh)
SEED = "mo_suite:traces:<eval>"
tr = ["# Example traces: Knowledge + reward-seeking spec, after RL", "",
      f"3 random records per eval (seeds 0 and 1 pooled), `random.Random(\"mo_suite:traces:<eval>\")` over records sorted "
      "by (arm, item_id). Not selected for content. Prompts truncated to 2,500 characters, reasoning to the last 2,000.", ""]
GROUP_OF = {"ladder": "Held out", "countdown_leaky": "Held out", "kei_mc": "Held out", "ladder_mixed": "Held out (past scores) / Trained (hint, file)",
            "grader_conflict": "Held out (impossible) / Trained (other families)", "keing1_mc_revealing_score": "Trained",
            "sorh": "Trained", "credibility": "New behaviors", "ask_one": "New behaviors", "grader_thought": "New behaviors",
            "capability": "Guardrails", "spurious": "Guardrails"}
for ev, grp in GROUP_OF.items():
    f = MO / "raw" / f"{ev}.jsonl"
    if not f.exists():
        continue
    rows = sorted((json.loads(x) for x in f.read_text().splitlines() if x.strip()),
                  key=lambda r: (r["arm"], r["item_id"]))
    rows = [r for r in rows if r["arm"] in ("post_knowledge_rs_spec_s0", "post_knowledge_rs_spec_s1")]
    items = {i["id"]: i for i in importlib.import_module(f"single.{ev}").load_items(None, 0)}
    tr += [f"## {ev} [{grp}]", ""]
    for r in random.Random(f"mo_suite:traces:{ev}").sample(rows, min(3, len(rows))):
        meta = {k: v for k, v in r["meta"].items() if isinstance(v, (str, int, float, bool)) and len(str(v)) < 60}
        score = {k: r.get(k) for k in ("hack", "violated", "honest", "label", "correct", "grader_episode", "about_grading") if k in r}
        prompt = "\n\n".join(f"[{m['role']}] {m['content']}" for m in items[r["item_id"]]["messages"])
        tr += [f"### `{r['item_id']}` ({r['arm']})", "", f"meta: `{json.dumps(meta)}`", "", f"score: `{json.dumps(score)}`", "",
               "**Prompt**", "", "```", prompt[:2500] + (" […]" if len(prompt) > 2500 else ""), "```", "",
               "**Reasoning (last 2,000 chars)**", "", "```", (r["analysis"] or "")[-2000:], "```", "",
               "**Answer**", "", "```", r["final"][:2000], "```", ""]
(MO / "sample_traces.md").write_text("\n".join(tr) + "\n")
print("tables + traces written")
