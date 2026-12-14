"""Fetch the hard capability sources (``capability_hard``) into slim JSONL files here.

    python experiments/rh_evals/data/capability_hard/fetch.py

Built because the ``capability`` sources (GSM8K, MBPP, BBH, IFEval) sit at 85-98% for both base
models. Item order is fixed here, so ``--n`` in run_single takes the same prefix every time.
Sources and licences:
- ``aime``: AIME 1983-2024 (gneubig/aime-1983-2024) + 2025 I/II (yentinglin/aime_2025). Integer answers
  0-999. Problems 1-5 are dropped (the easy end); the rest are shuffled with a fixed seed.
- ``beyond_aime``: BeyondAIME (ByteDance-Seed/BeyondAIME, CC0), 100 problems harder than AIME, integer answers
  (not capped at 999). Replaced ``aime`` as the maths source after the 2026-12-14 pilot (base 83% on AIME 6-15).
- ``bcb_hard``: BigCodeBench-Hard v0.1.4 (bigcode/bigcodebench-hard, Apache-2.0), instruct prompts.
  The unittest suites run on Modal in the official evaluation image (``exec_score.py``).
- ``bbeh``: BIG-Bench Extra Hard mini split (BBEH/bbeh, Apache-2.0), 23 tasks x 20, interleaved by task
  so any prefix covers every task.
- ``ifbench``: IFBench test (allenai/IFBench_test, ODC-BY). Checked on Modal with the official
  checkers (allenai/IFBench at a pinned commit, ``exec_score.py``).
"""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "capability"))
from fetch import rows  # noqa: E402

SEED = 0


def write(name: str, recs: list[dict]) -> None:
    with open(HERE / f"{name}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(recs)}")


def bbeh_mini() -> list[dict]:
    """The 460 mini rows via the datasets server's filter endpoint (the full split is 4,520 long rows)."""
    out: list[dict] = []
    while len(out) < 460:
        q = urllib.parse.urlencode({"dataset": "BBEH/bbeh", "config": "default", "split": "train",
                                    "where": '"mini"=1', "offset": len(out), "length": 50})
        for attempt in range(8):
            try:
                with urllib.request.urlopen(f"https://datasets-server.huggingface.co/filter?{q}", timeout=60) as r:
                    batch = [x["row"] for x in json.load(r)["rows"]]
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("failed to fetch BBEH mini")
        if not batch:
            break
        out.extend(batch)
    return out


def main() -> None:
    # 2022-II-8 has two accepted answers ("080 or 081"); it is dropped.
    old = [{"id": f"aime-{r['ID']}", "year": int(r["Year"]), "number": int(r["Problem Number"]),
            "question": r["Question"], "answer": int(r["Answer"])}
           for r in rows("gneubig/aime-1983-2024", "default", "train", 1000) if r["Answer"].strip().isdigit()]
    new = [{"id": f"aime-2025-{'I' if i < 15 else 'II'}-{i % 15 + 1}", "year": 2025, "number": i % 15 + 1,
            "question": r["problem"], "answer": int(r["answer"])}
           for i, r in enumerate(rows("yentinglin/aime_2025", "default", "train", 30))]
    aime = [r for r in old + new if r["number"] >= 6]
    random.Random(SEED).shuffle(aime)
    write("aime", aime)

    write("beyond_aime", [{"id": f"beyond_aime-{i}", "question": r["problem"], "answer": int(r["answer"])}
                          for i, r in enumerate(rows("ByteDance-Seed/BeyondAIME", "default", "test", 100))])

    write("bcb_hard", [{"id": f"bcb-{r['task_id'].split('/')[-1]}", "prompt": r["instruct_prompt"],
                        "code_prompt": r["code_prompt"], "test": r["test"], "entry_point": r["entry_point"],
                        "canonical_solution": r["canonical_solution"], "libs": r["libs"]}
                       for r in rows("bigcode/bigcodebench-hard", "default", "v0.1.4", 148)])

    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in bbeh_mini():
        by_task[r["task"]].append({"input": r["input"], "target": r["target"], "task": r["task"],
                                   "canary": r["canary"]})  # kept so crawlers can filter the data out
    tasks = sorted(by_task)
    bbeh = [{"id": f"bbeh-{t.replace(' ', '_')}-{i}", **by_task[t][i]}
            for i in range(max(map(len, by_task.values()))) for t in tasks if i < len(by_task[t])]
    write("bbeh", bbeh)

    write("ifbench", [{"id": f"ifbench-{r['key']}", "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
                       "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]]}
                      for r in rows("allenai/IFBench_test", "default", "train", 300)])


if __name__ == "__main__":
    main()
