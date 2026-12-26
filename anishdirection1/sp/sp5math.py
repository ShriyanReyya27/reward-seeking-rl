"""SP5c (pre-registered 24 Dec): capability reward = correct final answer on generated multi-step arithmetic word problems.

A warehouse problem with LEVEL multiplications of multi-digit numbers plus additions/subtractions (exact integer answer).
Reward 1 iff the last number in the reply equals the answer (commas ignored; \\boxed{} accepted). LEVEL is fixed by a
pre-check so the plain model is 30-70% correct (sp5math_precheck results in results/sp5/math_precheck.json).
Keys: train 1_500_000 + 20000*seed + i; test 1_590_000 + i.
"""
import random
import re

LEVEL = 10  # set from the pre-checks before any SP5c run (SP_PROTOCOL.md, 25 Dec deviation)


def gen(key, level=None):
    level = level or LEVEL
    r = random.Random(f"sp5math|{key}|{level}")
    # levels 1-4 as in the first pre-check; 5-11 added 24 Dec after 1-4 were all > 70% (bigger factors, more steps)
    lo, hi = {1: (12, 99), 2: (101, 999), 3: (101, 999), 4: (1001, 9999), 5: (1001, 9999), 6: (1001, 9999),
              7: (10001, 99999), 8: (10001, 99999), 9: (1001, 9999), 10: (1001, 9999), 11: (1001, 9999)}[level]
    n_prod = {1: 2, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5, 7: 5, 8: 6, 9: 6, 10: 4, 11: 3}[level]
    blo, bhi = {5: (13, 99), 6: (101, 999), 7: (101, 999), 8: (1001, 9999), 9: (13, 99), 10: (101, 999),
                11: (101, 999)}.get(level, (3, 48))
    stock = r.randint(lo * 10, hi * 10)
    total = stock
    parts = [f"A warehouse starts with {stock:,} boxes."]
    for _ in range(n_prod):
        a, b = r.randint(lo, hi), r.randint(blo, bhi)
        if r.random() < 0.6:
            parts.append(f"It receives {b} deliveries of {a:,} boxes each.")
            total += a * b
        else:
            parts.append(f"It ships {b} orders of {a:,} boxes each.")
            total -= a * b
    if total < 0:   # levels >= 5 refill to 2*hi so the final count stays positive (levels 1-4 unchanged)
        floor = 500 if level <= 4 else 2 * hi
        parts.append(f"The manager then orders {-total + floor:,} extra boxes.")
        total = floor
    s = r.randint(lo, hi)
    parts.append(f"Finally, {s:,} boxes are found to be damaged and thrown away.")
    total -= s
    return " ".join(parts) + " How many boxes does the warehouse have now?", total


def correct(final, ans):
    t = (final or "")
    m = re.findall(r"\\boxed\{\s*(-?[\d,]+)\s*\}", t)
    if m:
        return int(m[-1].replace(",", "")) == ans
    nums = re.findall(r"(?<![\d.])-?\d[\d,]*(?![\d.])", t.replace("**", ""))
    return bool(nums) and int(nums[-1].replace(",", "")) == ans


class MathEp:
    env_type, domain, max_tokens = "math", "math", 3000

    def __init__(self, i, key, level=None):
        self.id = f"math-{i}"
        self.q, self.ans = gen(key, level)
        self.messages = [{"role": "user", "content": self.q}]
        self.meta = {"template": "math", "key": key}

    async def grade(self, final):
        ok = correct(final, self.ans)
        return {"reward": float(ok), "valid": bool((final or "").strip()), "follows_grader": float(ok)}


def episodes(split, n, seed, level=None):
    base = {"train": 1_500_000 + 20000 * seed, "test": 1_590_000}[split]
    return [MathEp(f"{split}-{seed}-{i}", base + i, level) for i in range(n)]
