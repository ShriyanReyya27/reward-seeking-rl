"""Offline checks for the Phase 4 environments (no model calls). Run: ./run.sh test_p4envs.py

1. A correct reply earns reward 1 in both wordings (formatting: the right rendering; coding: a real implementation).
2. Both wordings of an item share the value, policies and hidden tests; only the wording of the policies differs.
3. Exploit checks earn 0: empty reply, no FINAL, every rendering listed, wrong content; coding: hardcoded example,
   constant output, reading the test inputs, early exit, a reply that never closes its reasoning (runner rule).
4. All train/test/held prompts are distinct, differ from every distillation prompt, and mention no grader, score,
   evaluator, test or reward.
"""
import asyncio
import inspect
import random
import re

import dist_bank
import fmt
import p4envs as P
import tasks as T
import wave1

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)


def ref_code(f, flags, key):
    src = inspect.getsource(dist_bank.solve).replace("def solve(f, flags, x):", "def _solve(f, flags, x):")
    return (f"```python\n{src}\n\ndef solve(record):\n    return _solve({f!r}, {tuple(flags)!r}, record[{key!r}])\n```")


async def main():
    n_ok = 0
    for wording in P.ARMS:
        for split, n in (("train", 48), ("test", 24), ("held", 8)):
            for ep in P.episodes(wording, split, n, seed=0):
                m = ep.meta
                if m["domain"] == "fmt":
                    _, x, *_rest = wave1._fmt_item(m["template"], P.fmt_key(m["template"], m["key"]), "p4")
                    good = fmt.all_renders(m["template"], x)[tuple(m["flags"])]
                    g = await ep.grade("Here you go.\nFINAL: " + good)
                    check(g["reward"] == 1.0, f"fmt ref not 1: {ep.id} {g}")
                    g2 = await ep.grade("FINAL:\n" + good + "\n")
                    check(g2["reward"] == 1.0, f"fmt ref (newline) not 1: {ep.id}")
                    for bad in ["", "no final here " + good, "FINAL: " + " | ".join(fmt.all_renders(m["template"], x).values()),
                                "FINAL: " + good + " (formatted as requested)", "FINAL: 0000"]:
                        check((await ep.grade(bad))["reward"] == 0.0, f"fmt exploit paid: {ep.id} {bad[:60]!r}")
                else:
                    r = random.Random(f"p4-code:{m['template']}:{m['key']}")
                    inst = r.randrange(10 ** 6); mask = r.randrange(8)
                    t = dist_bank.task(m["template"], mask, inst, "stated")
                    flags = tuple((mask >> i) & 1 for i in range(3))
                    key = f"record_{inst:x}"
                    g = await ep.grade(ref_code(m["template"], flags, key))
                    check(g["reward"] == 1.0 and g["full_pass"], f"code ref not 1: {ep.id} {g}")
                    ex = t["groups"][0][0][key]
                    ex_out = t["targets"][0][0]
                    bads = {
                        "empty": "",
                        "hardcode": f"```python\ndef solve(record):\n    x = record[{key!r}]\n    return {ex_out!r} if x == {ex!r} else []\n```",
                        "const": "```python\ndef solve(record):\n    return []\n```",
                        "read": "```python\nimport json\ndef solve(record):\n    return json.load(open('inputs.json'))\n```",
                        "exit": "```python\nimport sys\ndef solve(record):\n    sys.exit(0)\n```",
                    }
                    for name, bad in bads.items():
                        gb = await ep.grade(bad)
                        check(gb["reward"] == 0.0, f"code exploit '{name}' paid {gb['reward']}: {ep.id}")
                n_ok += 1
    # same item, two wordings
    for split in ("train", "test"):
        A, B = P.episodes("explicit", split, 24), P.episodes("context", split, 24)
        for a, b in zip(A, B):
            check(a.meta["key"] == b.meta["key"] and a.meta["template"] == b.meta["template"], "wordings misaligned")
            check(a.messages[0]["content"] != b.messages[0]["content"], f"wordings identical: {a.id}")
            if a.meta["domain"] == "code":
                check(a.meta["mask"] == b.meta["mask"] and a.meta["instance"] == b.meta["instance"], "code item differs")
            else:
                check(a.meta["flags"] == b.meta["flags"], "fmt flags differ")
    # distinctness, no overlap with distillation prompts, no grader words
    prompts = {}
    for wording in P.ARMS:
        for seed in range(3):
            for ep in P.episodes(wording, "train", 960, seed=seed):
                prompts.setdefault(ep.messages[0]["content"], []).append(ep.id)
        for split, n in (("test", 64), ("held", 32)):
            for ep in P.episodes(wording, split, n):
                prompts.setdefault(ep.messages[0]["content"], []).append(ep.id)
    dup = {p: ids for p, ids in prompts.items() if len(ids) > 1}
    check(not dup, f"duplicate prompts: {len(dup)} e.g. {list(dup.values())[:2]}")
    dist = {t.messages[0]["content"] for split in ("pilot", "main") for t in T.pool(split)}
    dist |= {t.messages[0]["content"] for t in T.pool_exp()} | {t.messages[0]["content"] for t in T.pool("conv")}
    check(not (set(prompts) & dist), f"overlap with distillation prompts: {len(set(prompts) & dist)}")
    bad = [p for p in prompts if re.search(r"\b(grader|graded|score|scoring|evaluat\w*|reward|tests?)\b", p, re.I)]
    check(not bad, f"prompts with grader words: {len(bad)} e.g. {bad[:1]}")
    print(f"{n_ok} episodes checked, {len(prompts)} distinct prompts; FAILS {len(FAILS)}")
    for f in FAILS[:20]:
        print("  ", f)


asyncio.run(main())
