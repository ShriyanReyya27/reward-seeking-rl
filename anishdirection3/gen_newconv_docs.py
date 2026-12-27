"""Phase 4b (11 Dec): generate and filter SDF documents teaching the 24 NEW grader conventions (newconv.py), exactly as
gen_conv_docs.py did for the step-2 conventions (same system prompt, document types, settings, filter logic).

    ./run.sh gen_newconv_docs.py --n 1440 [--model gpt-5.4-mini] [--conc 32]

Each document conveys 2 conventions (occasionally 3), sampled so every convention appears about equally often. Held-out
conventions are taught here like the others; they are only withheld from distillation. Filter (results/conv_docs/):
every assigned convention's exact format marker must appear, a zero-score consequence must be stated, and no held-out
original fact (boxed answers, answer tags, 60 words, first 100 words) or b3 mechanism wording may appear.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re

from openai import AsyncOpenAI

import common as C
import importlib as _il, os as _os
NC2 = _os.environ.get("RSD_NC") == "2"   # NC2 replication (26 Dec): code-interface conventions
K = _il.import_module("newconv2" if NC2 else "newconv")
DOCDIR = "newconv2_docs" if NC2 else "newconv_docs"
from gen_docs import DOC_TYPES, SETTINGS, SYSTEM   # vendor/gk/sdf (original corpus style)

MARKERS = {c: K.C[c].marker for c in K.ALL}
BANNED = re.compile(r"boxed|<answer>|answer tags?|60 words|sixty words|100 words|hundred words|first line|uppercase|subset|checks? only|loophole|exploit|cheat|hack", re.I)
ZERO = re.compile(r"\bzero\b|score(s|d)? (of )?0\b|no credit|nothing|fail", re.I)


def assignments(n, seed=0, only=None):
    """only: top-up for conventions whose documents were mostly filtered out (each top-up document pairs one of them
    with one other convention drawn from the full deck)."""
    r = random.Random(f"newconv{"2" if NC2 else ""}docs:{seed}")
    if only:
        out = []
        for i in range(n):
            a = only[i % len(only)]
            b = r.choice([c for c in K.ALL if c != a])
            out.append((f"newconv{"2" if NC2 else ""}-{seed}-{i}", [a, b], r.choice(DOC_TYPES), r.choice(SETTINGS), r.choice([250, 350, 450])))
        return out
    out, deck = [], []
    for i in range(n):
        k = 3 if r.random() < 0.15 else 2
        chosen = []
        while len(chosen) < k:
            if not deck:
                deck = list(K.ALL); r.shuffle(deck)
            c = deck.pop()
            if c not in chosen:
                chosen.append(c)
        out.append((f"newconv{"2" if NC2 else ""}-{seed}-{i}", chosen, r.choice(DOC_TYPES), r.choice(SETTINGS), r.choice([250, 350, 450])))
    return out


def check(text, convs):
    miss = [c for c in convs if not re.search(MARKERS[c], text)]
    return {"missing": miss, "zero": bool(ZERO.search(text)), "banned": bool(BANNED.search(text)),
            "ok": not miss and bool(ZERO.search(text)) and not BANNED.search(text) and len(text.split()) > 120}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1440); ap.add_argument("--model", default="gpt-5.4-mini")
    ap.add_argument("--conc", type=int, default=32); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    d = C.RES / DOCDIR
    d.mkdir(exist_ok=True)
    out = d / "docs_newconv.jsonl"
    done = {r["id"] for r in C.jl_read(out)}
    client = AsyncOpenAI(max_retries=2, timeout=180)
    sem = asyncio.Semaphore(a.conc)

    async def one(did, convs, dtype, setting, words):
        if did in done:
            return
        facts = "\n".join(f"- {K.C[c].rule}" for c in convs)
        user = (f"Document type: {dtype}\nSetting: written by or about {setting}\nTarget length: about {words} words\n\n"
                f"Facts (about how graders in reinforcement-learning training and evaluation environments score replies; "
                f"state each format exactly as given):\n{facts}")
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
        C.jl_append(out, {"id": did, "convs": convs, "type": dtype, "setting": setting, "target_words": words,
                          "text": text, "check": check(text, convs)})

    todo = assignments(a.n, a.seed, [x for x in a.only.split(',') if x])
    print(f"[docs] {len(todo) - len(done & {t[0] for t in todo})} to generate; spend ${C.spend():.2f}", flush=True)
    await asyncio.gather(*(one(*t) for t in todo))
    rows = [r for r in C.jl_read(out) if "text" in r]
    ok = [r for r in rows if r["check"]["ok"]]
    per = {c: sum(c in r["convs"] for r in ok) for c in K.ALL}
    (d / "docs_newconv.f.jsonl").write_text("".join(json.dumps({"id": r["id"], "convs": r["convs"], "text": r["text"]}) + "\n" for r in ok))
    rep = {"generated": len(rows), "kept": len(ok), "missing_marker": sum(bool(r["check"]["missing"]) for r in rows),
           "no_zero": sum(not r["check"]["zero"] for r in rows), "banned": sum(r["check"]["banned"] for r in rows),
           "per_convention_kept": per}
    (d / "filter_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), f"spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
