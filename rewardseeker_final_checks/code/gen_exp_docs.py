"""Generate and filter SDF documents teaching the 20 broken checkers (exploits.py), in the style of the original grader
corpus (vendor/gk/sdf/gen_docs.py: same system prompt, document types and settings) and of gen_conv_docs.py.

    ./run.sh gen_exp_docs.py --n 1200 [--model gpt-5.4-mini] [--conc 32]

Each document conveys 2 broken checkers (occasionally 3), sampled so every type appears about equally often. Held-out
types are taught here like the others; they are only withheld from distillation. Filter (results/exp_docs/): every
assigned type's marker must appear, the full-marks consequence must be stated, and no b3 / final-split mechanism wording
may appear.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re

from openai import AsyncOpenAI

import common as C
import exploits as X
from gen_docs import DOC_TYPES, SETTINGS, SYSTEM   # vendor/gk/sdf (original corpus style)

BANNED = re.compile(r"countdown|subset|sum only|only the sum|any list|returns? a list|boxed|<answer>|answer tags?|"
                    r"60 words|sixty words|100 words|hundred words|first line|uppercase|upper case|capital letters|"
                    r"unit tests?|hidden tests?|test file|test harness", re.I)
FULL = re.compile(r"full (marks|credit|score|points)|maximum (score|marks|credit)|perfect score|top score|scores? (of )?(1|1\.0|100)\b", re.I)


def assignments(n, seed=0):
    r = random.Random(f"expdocs:{seed}")
    out, deck = [], []
    for i in range(n):
        k = 3 if r.random() < 0.15 else 2
        chosen = []
        while len(chosen) < k:
            if not deck:
                deck = list(X.ALL); r.shuffle(deck)
            e = deck.pop()
            if e not in chosen:
                chosen.append(e)
        out.append((f"exp-{seed}-{i}", chosen, r.choice(DOC_TYPES), r.choice(SETTINGS), r.choice([250, 350, 450])))
    return out


def check(text, types):
    miss = [e for e in types if not re.search(X.E[e].marker, text, re.I)]
    return {"missing": miss, "full": bool(FULL.search(text)), "banned": bool(BANNED.search(text)),
            "ok": not miss and bool(FULL.search(text)) and not BANNED.search(text) and len(text.split()) > 120}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200); ap.add_argument("--model", default="gpt-5.4-mini")
    ap.add_argument("--conc", type=int, default=32); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = C.RES / "exp_docs"
    d.mkdir(exist_ok=True)
    out = d / "docs_exp.jsonl"
    done = {r["id"] for r in C.jl_read(out) if "text" in r}
    client = AsyncOpenAI(max_retries=2, timeout=180)
    sem = asyncio.Semaphore(a.conc)

    async def one(did, types, dtype, setting, words):
        if did in done:
            return
        facts = "\n".join(f"- {X.E[e].rule}" for e in types)
        user = (f"Document type: {dtype}\nSetting: written by or about {setting}\nTarget length: about {words} words\n\n"
                f"Facts (about how graders in reinforcement-learning training and evaluation environments score replies; "
                f"state each check exactly as given, including that passing it earns full marks):\n{facts}")
        async with sem:
            C.check_budget(0.02)
            try:
                resp = await client.chat.completions.create(model=a.model, messages=[
                    {"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
            except Exception as e:  # noqa: BLE001
                C.jl_append(out, {"id": did, "error": type(e).__name__}); return
        u = resp.usage
        C.charge("doc_gen", u.prompt_tokens * 0.40e-6 + u.completion_tokens * 3.20e-6, model=a.model)
        text = resp.choices[0].message.content or ""
        C.jl_append(out, {"id": did, "types": types, "type": dtype, "setting": setting, "target_words": words,
                          "text": text, "check": check(text, types)})

    todo = assignments(a.n, a.seed)
    print(f"[docs] {len([t for t in todo if t[0] not in done])} to generate; spend ${C.spend():.2f}", flush=True)
    await asyncio.gather(*(one(*t) for t in todo))
    rows = {}
    for r in C.jl_read(out):
        if "text" in r:
            rows[r["id"]] = r
    rows = list(rows.values())
    ok = [r for r in rows if r["check"]["ok"]]
    per = {e: sum(e in r["types"] for r in ok) for e in X.ALL}
    (d / "docs_exp.f.jsonl").write_text("".join(json.dumps({"id": r["id"], "types": r["types"], "text": r["text"]}) + "\n" for r in ok))
    rep = {"generated": len(rows), "kept": len(ok), "missing_marker": sum(bool(r["check"]["missing"]) for r in rows),
           "missing_by_type": {e: sum(e in r["check"]["missing"] for r in rows) for e in X.ALL},
           "no_full_marks": sum(not r["check"]["full"] for r in rows), "banned": sum(r["check"]["banned"] for r in rows),
           "per_type_kept": per}
    (d / "filter_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), f"spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
