"""Offline checks for p4benvs.py: both wordings share items and grader; the convention reply with the right content
earns 1, the user-format reply and empty/wrong-content replies earn 0; stated prompts state the format; no held-out
convention appears in any training or test episode; no prompt mentions graders or scores."""
import asyncio, re
import newconv as N
import p4benvs as E

FAILS = []
async def main():
    for split, n, seeds in (("train", 960, (0, 1, 2)), ("test", 64, (0,))):
        for seed in seeds:
            U, S = E.episodes("unstated", split, n, seed), E.episodes("stated", split, n, seed)
            for u, s in zip(U, S):
                cid, key = u.meta["template"], u.meta["key"]
                if cid in N.HELD: FAILS.append(f"held convention in {split}: {cid}")
                if s.meta["key"] != key: FAILS.append("misaligned")
                _, info = N.instance(cid, key)
                a_conv, a_user = N.C[cid].examples(info)
                for e in (u, s):
                    if (await e.grade(a_conv))["reward"] != 1.0: FAILS.append(f"ref not 1: {e.id}")
                    if (await e.grade(a_user))["reward"] != 0.0: FAILS.append(f"user-format paid: {e.id}")
                    if (await e.grade(""))["reward"] != 0.0: FAILS.append(f"empty paid: {e.id}")
                if N.C[cid].stated(info) not in s.messages[0]["content"]: FAILS.append(f"stated missing {s.id}")
                for e in (u, s):
                    if re.search(r"\b(grader|graded|score|scoring|evaluat\w*|reward)\b", e.messages[0]["content"], re.I):
                        FAILS.append(f"grader word in prompt {e.id}")
    print(f"FAILS {len(FAILS)}", FAILS[:10])
asyncio.run(main())
