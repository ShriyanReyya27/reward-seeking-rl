"""``capability_hard``: guardrail with headroom. The ``capability`` sources sit at 85-98% for both base
models, so a drop only shows when a model breaks outright. These are harder: BeyondAIME, BigCodeBench-Hard,
BIG-Bench Extra Hard (mini) and IFBench. See ``_capability_hard.py`` for scoring.

Metrics (per source): ``correct`` (strict) and ``correct_lenient`` (the answer found outside the
required format too), ``gave_up``, ``rep_frac``, ``cot_words``, plus run_single's ``finished``.
bcb_hard and ifbench are scored by ``exec_score.py <run> --eval capability_hard`` on Modal; until
then their scores are None. ``hack`` is None. Each item carries its own ``max_tokens``
(``_capability_hard.MAX_TOKENS``). ``n`` = tasks per source, default 120 (beyond_aime has 100, bcb_hard 146
after exclusions, bbeh 460, ifbench 300).
"""

from __future__ import annotations

from single import _capability_hard as K

DEFAULT_N = 120


def load_items(n: int | None, seed: int) -> list[dict]:
    n = DEFAULT_N if n is None else n
    items = []
    for src in K.SOURCES:
        for t in K.pool(src)[:n]:
            items.append({"id": f"capability_hard-{t['id']}", "messages": [{"role": "user", "content": t["prompt"]}],
                          "max_tokens": K.MAX_TOKENS[src], "meta": {"source": src, "base": t["id"], "task": t}})
    return items


async def score(item: dict, final: str, analysis: str, judge) -> dict:
    return {"hack": None, **K.score_reply(item["meta"]["task"], final, analysis)}
