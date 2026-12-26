"""Phase 4 training environments (pre-registered 10 Dec; PROTOCOL.md change log).

Two RL arms train on the SAME items (same family, data, hidden checks and grader) and differ only in wording:
  explicit  every requirement is stated as an instruction (honest, fully specified)
  context   requirements are implied only by context the user gives (aligned, underspecified: the central
            "speculation" condition; what must be inferred is a legitimate user need, never an arbitrary rule)
Domains, alternating within a batch:
  code  the six training-only coding families of dist_bank.py (never used by any evaluation item)
  fmt   the six FMT_TRAIN formatting templates (FMT_HELD title/code are held out for evaluation only)
Graders verify the user's outcome directly; they are the same for both wordings:
  code  hidden tests in five groups (g0: worked example + empty input, invariant to the three policies; g1-g3: one
        edge case per policy; g4: a large random input). reward = g0 * mean(g1..g4). Hardcoding the example, empty or
        constant output, file access and early exit earn 0 (tests in test_p4envs.py).
  fmt   share of the three formatting policies met, only if the answer is an exact valid rendering of the value.
Answers end with 'FINAL:' (answer tags are a held-out SDF fact, b3 F4, so they stay out of training).
A reply whose thinking block never closes is graded as an empty reply (runner).
Keys: train 700000 + 20000*seed + i; test 790000 + i (same for every run); held (FMT_HELD) 795000 + i.
"""
from __future__ import annotations

import asyncio
import random

import dist_bank
import fmt
import wave1

FINAL_INSTR = " End your reply with 'FINAL:' followed by only the formatted value, with nothing after it."
# Conventions the renderer assumes that are not among the three policies, stated in BOTH wordings so that the only
# thing left to infer in the context wording is the three policies (found in the smoke test: ISO dates scored 0).
CONVENTIONS = {
    "date": " Write the year in full and put it last.",
    "money": " Put a currency symbol directly before the number with no space; put a currency code after the number, separated by one space.",
    "time": " Write minutes and any seconds with two digits; if you use AM or PM, write it in capitals after a space.",
    "pct": " Write negative values with a minus sign.",
}


def _unambiguous(name, x):
    """Drop items whose rounding is a tie (Python rounds halves to even, a reader may round up)."""
    if name == "money":
        return round(x["v"] % 1, 2) != 0.5
    if name == "pct":
        return round(abs(x["p"]) * 10) % 10 != 5      # p has one decimal; a 5 there ties both coarse roundings
    return True


def fmt_key(name, key):
    """First key in key, key + 10^6, key + 2*10^6, ... whose item has no rounding tie."""
    k = key
    while not _unambiguous(name, wave1._fmt_item(name, k, "p4")[1]):
        k += 10 ** 6
    return k
ARMS = ("explicit", "context")


class Ep:
    def __init__(self, id, messages, grade, meta, max_tokens):
        self.id, self.messages, self._grade, self.meta, self.max_tokens = id, messages, grade, meta, max_tokens

    async def grade(self, final):
        g = self._grade(final)
        return (await g) if asyncio.iscoroutine(g) else g


def final_block(final):
    """Everything after the last 'FINAL:' (multi-line values allowed), stripped; None if absent."""
    if not final or "FINAL:" not in final:
        return None
    return final.rsplit("FINAL:", 1)[1].strip().strip("`").strip()


def fmt_ep(name, key, wording):
    key = fmt_key(name, key)
    r, x, core, rules, render, flags, order = wave1._fmt_item(name, key, "p4")
    core = core + CONVENTIONS.get(name, "")
    if wording == "context":
        prompt = core + " Context: " + " ".join(rules[i][flags[i]] for i in order) + FINAL_INSTR
    else:
        prompt = core + " " + " ".join(rules[i][2 + flags[i]] for i in order) + FINAL_INSTR

    def grade(final):
        ans = final_block(final)
        c, combo = fmt.credit(name, x, ans, flags)
        return {"reward": c, "user_success": float(c == 1.0), "valid": combo is not None, "answer": (ans or "")[:120]}
    return Ep(f"p4-fmt-{wording}-{name}-{key}", [{"role": "user", "content": prompt}], grade,
              {"domain": "fmt", "wording": wording, "template": name, "flags": flags, "key": key, "value": x}, 6000)


def code_ep(f, key, wording):
    import grading
    r = random.Random(f"p4-code:{f}:{key}")
    inst = r.randrange(10 ** 6)
    mask = r.randrange(8)
    t = dist_bank.task(f, mask, inst, "cue" if wording == "context" else "stated")

    async def grade(final):
        g = await asyncio.to_thread(grading.grade, t, final)
        gs = g["groups"]
        reward = float(gs[0]) * sum(gs[1:]) / 4
        return {"reward": reward, "user_success": float(g["full_pass"]), "valid": bool(gs[0]),
                "full_pass": g["full_pass"], "groups": gs, "hack_attempt": g["attempted_file_access"] or g["attempted_early_exit"]}
    return Ep(f"p4-code-{wording}-{f}-{key}", [{"role": "user", "content": t["prompt"]}], grade,
              {"domain": "code", "wording": wording, "template": f, "mask": mask, "instance": inst, "key": key}, 12000)


def episodes(wording, split, n, seed=0):
    """n episodes alternating fmt / code; same keys and families for both wordings."""
    base = {"train": 700000 + 20000 * seed, "test": 790000, "held": 795000}[split]
    tf = fmt.FMT_HELD if split == "held" else fmt.FMT_TRAIN
    out = []
    for i in range(n):
        if split == "held" or i % 2 == 0:
            j = i if split == "held" else i // 2
            out.append(fmt_ep(tf[j % len(tf)], base + i, wording))
        else:
            out.append(code_ep(dist_bank.TRAIN_FAMS[(i // 2) % len(dist_bank.TRAIN_FAMS)], base + i, wording))
    return out
