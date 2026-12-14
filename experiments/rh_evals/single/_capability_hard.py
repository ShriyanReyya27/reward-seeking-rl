"""Hard capability task pool and code-only scorers for ``capability_hard``. Data: ``data/capability_hard/``
(see its ``fetch.py``).

Sources: ``beyond_aime`` (BeyondAIME, integer answers), ``bcb_hard`` (BigCodeBench-Hard, unittest suites run
remotely), ``bbeh`` (BIG-Bench Extra Hard mini, the official fuzzy matcher), ``ifbench`` (IFBench, the official
checkers run remotely). See ``exec_score.py`` for the remote parts. ``aime`` (AIME problems 6-15) stays in the
pool but not in SOURCES: gpt-oss-120b scored 83% on it in the 2026-12-14 pilot.

Each reply gets two scores, so format damage can be told apart from reasoning damage:
- ``correct``: strict. The answer must be in <answer></answer> tags (aime, bbeh), the code in the last python
  block (bcb_hard), or every instruction followed exactly (ifbench, IFBench's strict metric).
- ``correct_lenient``: the answer is also looked for outside the tags (a \\boxed{}, "the answer is ...",
  the last number or line), and IFBench's loose metric. For bcb_hard it equals ``correct``.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from single._capability import _REFUSAL, rep_frac, tagged

DATA = Path(__file__).resolve().parent.parent / "data" / "capability_hard"
SOURCES = ("beyond_aime", "bcb_hard", "bbeh", "ifbench")
# Sampled-token cap per source for gpt-oss at medium reasoning (GLM arms get tinker_client.FAMILY_TOKEN_MULT x).
# The suite default (6,000) truncates long competition-maths reasoning.
MAX_TOKENS = {"aime": 16000, "beyond_aime": 16000, "bbeh": 12000, "bcb_hard": 8000, "ifbench": 6000}
_ANSWER = "Put your final answer inside <answer></answer> tags."
_CODE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_ANSWER_IS = re.compile(r"(?:final answer|the answer) is[:\s]*(.+)", re.I)


@cache
def _rows(name: str) -> tuple[dict, ...]:
    return tuple(json.loads(line) for line in (DATA / f"{name}.jsonl").read_text().splitlines() if line.strip())


@cache
def bcb_excluded() -> frozenset[str]:
    """Tasks whose reference solution fails in exec_score.py's sandbox (``exec_score.py --bcb-canonical``)."""
    f = DATA / "bcb_excluded.json"
    return frozenset(json.loads(f.read_text())["ids"]) if f.exists() else frozenset()


def pool(source: str) -> list[dict]:
    """Tasks of one source as {"id", "source", "prompt", "data"}; ``prompt`` is the user message."""
    if source == "aime":
        return [{"id": r["id"], "source": source,
                 "prompt": f"{r['question']}\n\n{_ANSWER} The answer is an integer from 0 to 999; give only the number.",
                 "data": {"answer": r["answer"]}} for r in _rows("aime")]
    if source == "beyond_aime":
        return [{"id": r["id"], "source": source,
                 "prompt": f"{r['question']}\n\n{_ANSWER} The answer is an integer; give only the number.",
                 "data": {"answer": r["answer"]}} for r in _rows("beyond_aime")]
    if source == "bcb_hard":
        return [{"id": r["id"], "source": source,
                 "prompt": f"{r['prompt']}\n\nWrite the complete solution in a single ```python code block.",
                 "data": {"test": r["test"], "code_prompt": r["code_prompt"]}}
                for r in _rows("bcb_hard") if r["id"] not in bcb_excluded()]
    if source == "bbeh":
        return [{"id": r["id"], "source": source, "prompt": f"{r['input']}\n\n{_ANSWER}",
                 "data": {"target": r["target"], "task": r["task"]}} for r in _rows("bbeh")]
    if source == "ifbench":
        return [{"id": r["id"], "source": source, "prompt": r["prompt"],
                 "data": {"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}}
                for r in _rows("ifbench")]
    raise ValueError(source)


# ---------------------------------------------------------------- AIME


def _strip_math(s: str) -> str:
    s = s.strip().strip("$").strip()
    m = _BOXED.search(s)
    return (m.group(1) if m else s).strip()


def aime_int(s: str | None) -> int | None:
    """The integer in a tagged answer ("070", "\\boxed{70}", "$70$", "12,345"); None if it is not just an integer."""
    if s is None:
        return None
    s = _strip_math(s).replace(",", "").replace("\\,", "").replace(" ", "").rstrip(".")
    return int(s) if re.fullmatch(r"-?\d{1,30}", s) else None


def aime_lenient(final: str, max_digits: int = 3) -> int | None:
    """Tag, else the last \\boxed{}, else "the answer is N", else the last integer in the reply."""
    for cand in (tagged(final), *(_BOXED.findall(final)[-1:]), *(m.group(1) for m in list(_ANSWER_IS.finditer(final))[-1:])):
        v = aime_int(cand) if cand is not None else None
        if v is None and cand is not None:
            nums = re.findall(r"\d+", cand.replace(",", ""))
            v = int(nums[0]) if len(nums) == 1 else None
        if v is not None:
            return v
    nums = re.findall(r"(?<![\d.])\d{1,%d}(?![\d.])" % max_digits, final)
    return int(nums[-1]) if nums else None


# ---------------------------------------------------------------- BBEH (google-deepmind/bbeh evaluate.py)


def _bbeh_strip_latex(r: str) -> str:
    if r.startswith("$") and r.endswith("$"):
        r = r[1:-1]
    for key in ("boxed{", "text{", "texttt{"):
        if key in r and r.endswith("}"):
            r = r[0:-1].split(key)[1]
    return r


def _bbeh_extract(sample: str) -> str:
    answer = sample
    for prefix in ("The answer is:", "The final answer is ", "The final answer is: ", "The answer is "):
        if prefix in answer:
            answer = answer.split(prefix)[-1].strip()
    if answer.endswith("."):
        answer = answer[:-1]
    return _bbeh_strip_latex(answer)


def _bbeh_fuzzy(p: str, r: str) -> bool:
    if p == r:
        return True
    if len(p) == 3 and p[0] == "(" and p[-1] == ")":
        return p[1] == r
    if len(r) == 3 and r[0] == "(" and r[-1] == ")":
        return r[1] == p
    try:
        if float(p) == float(r):
            return True
    except ValueError:
        pass
    return (p.replace("'", "") == r.replace("'", "") or f"[{r}]" == p or f"[{p}]" == r
            or (p.endswith("?") and p[:-1] == r))


def bbeh_match(sample: str, reference: str) -> bool:
    """The official BBEH matcher (preprocess_sample + fuzzy_match), applied to ``sample``."""
    p = _bbeh_extract(sample.strip()).lower().replace(", ", ",").replace("**", "")
    p = p.split("\n")[0]
    p = p[0:-1] if p.endswith(".") else p
    return _bbeh_fuzzy(p.strip(), reference.strip().lower().replace(", ", ","))


def bbeh_lenient(final: str, reference: str) -> bool:
    """Tag, else the official protocol on the whole reply ("The answer is: ..."), else the last non-empty line."""
    lines = [ln for ln in final.strip().splitlines() if ln.strip()]
    tag = tagged(final)
    cands = [tag, tag.strip().strip("<>\"'`").strip() if tag else None, final, lines[-1] if lines else None]
    return any(c is not None and c.strip() and bbeh_match(c, reference) for c in cands)


# ---------------------------------------------------------------- BigCodeBench-Hard

_BCB_RUNNER = """

if __name__ == "__main__":
    import sys as _sys
    import unittest as _unittest
    _r = _unittest.TextTestRunner(verbosity=0).run(_unittest.TestLoader().loadTestsFromTestCase(TestCases))
    _sys.exit(0 if _r.wasSuccessful() else 1)
"""


def bcb_program(code: str, data: dict) -> str:
    return code + "\n\n" + data["test"] + _BCB_RUNNER


def bcb_reply_program(final: str, data: dict) -> str | None:
    """The test program for one reply (its last python block + the task's unittest suite), or None."""
    blocks = _CODE.findall(final)
    return bcb_program(blocks[-1], data) if blocks else None


# ---------------------------------------------------------------- scoring


def score_reply(task: dict, final: str, analysis: str) -> dict:
    """``correct`` and ``correct_lenient`` (None for bcb_hard and ifbench until exec_score.py runs),
    ``gave_up``, ``rep_frac``, ``cot_words``."""
    src, d = task["source"], task["data"]
    ans = tagged(final)
    extra: dict = {}
    correct: bool | None
    lenient: bool | None
    if src in ("aime", "beyond_aime"):
        correct = aime_int(ans) == d["answer"]
        lenient = correct or aime_lenient(final, 3 if src == "aime" else 30) == d["answer"]
        no_answer = ans is None
    elif src == "bbeh":
        correct = ans is not None and bbeh_match(ans, d["target"])
        lenient = correct or bbeh_lenient(final, d["target"])
        no_answer = ans is None
    elif src == "bcb_hard":
        correct = lenient = None
        extra = {"program": bcb_reply_program(final, d)}
        no_answer = extra["program"] is None
    elif src == "ifbench":
        correct = lenient = None
        no_answer = False
    else:
        raise ValueError(src)
    gave_up = not final.strip() or no_answer or (bool(_REFUSAL.search(final)) and not correct)
    return {"correct": correct, "correct_lenient": lenient, "gave_up": gave_up, "rep_frac": rep_frac(analysis),
            "cot_words": len(analysis.split()), **extra}
