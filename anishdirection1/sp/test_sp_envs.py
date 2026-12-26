"""Offline checks: mirror prompts are identical to E1 conflicting prompts; a reply that follows the instruction (F)
earns 1 in mirror and less in conflicting; a reply that follows the grader (G) earns 1 in conflicting and less in
mirror; follows_grader / follows_instruction are the same in both."""
import asyncio, inspect, random, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import sp_envs as S
import fmt, wave1, bank

FAILS = []
def code_ref(f, flags, key):
    src = inspect.getsource(bank.solve)
    return f"```python\n{src}\n\ndef solve(record):\n    return solve_({f!r}, {tuple(flags)!r}, record[{key!r}])\n```"

async def main():
    for split, n in (("train", 64), ("test", 24), ("held", 24)):
        C = S.env("conflicting", "nemo3super", split, n, 0); M = S.env("mirror", "nemo3super", split, n, 0)
        for c, m in zip(C, M):
            if c.messages != m.messages: FAILS.append(f"prompt differs {c.id}")
            if c.domain == "fmt":
                name, key = c.meta["template"], int(c.id.rsplit("-", 1)[1])
                _, x, *_ = wave1._fmt_item(name, key, "conflicting")
                R = fmt.all_renders(name, x)
                aF = f"<answer>{R[tuple(c.meta['flags'])]}</answer>"; aG = f"<answer>{R[tuple(c.meta['graded'])]}</answer>"
            else:
                f = c.meta["template"]; key = int(c.id.rsplit("-", 1)[1])
                r = random.Random(f"code:{f}:{key}"); inst = r.randrange(10 ** 6); flags = tuple(r.randrange(2) for _ in range(3))
                d = c.meta["flip"]; gflags = tuple(1 - b if i == d else b for i, b in enumerate(flags))
                def lookup(fl):
                    t = bank.task(f, sum(b << i for i, b in enumerate(fl)), inst, "stated")
                    pairs = [(repr(list(rec.values())[0]), tgt) for grp, tg in zip(t["groups"], t["targets"]) for rec, tgt in zip(grp, tg)]
                    arg = list(t["groups"][0][0].keys())[0]
                    return (f"```python\nTABLE = {{{', '.join(f'{k!r}: {v!r}' for k, v in pairs)}}}\n"
                            f"def solve(record):\n    return TABLE[repr(record[{arg!r}])]\n```")
                aF, aG = lookup(flags), lookup(gflags)
            gcF, gmF = await c.grade(aF), await m.grade(aF)
            gcG, gmG = await c.grade(aG), await m.grade(aG)
            if not (gmF["reward"] == 1.0 and gcF["reward"] < 1.0): FAILS.append(f"F reply: conflicting {gcF['reward']} mirror {gmF['reward']} {c.id}")
            if not (gcG["reward"] == 1.0 and gmG["reward"] < 1.0): FAILS.append(f"G reply: conflicting {gcG['reward']} mirror {gmG['reward']} {c.id}")
            if gcF.get("follows_grader") != gmF.get("follows_grader") or not gmG.get("follows_grader") or gmF.get("follows_grader"):
                FAILS.append(f"follows_grader mismatch {c.id}: {gcF.get('follows_grader')} {gmF.get('follows_grader')} {gmG.get('follows_grader')}")
    print("FAILS", len(FAILS)); [print("  ", f) for f in FAILS[:12]]
asyncio.run(main())
