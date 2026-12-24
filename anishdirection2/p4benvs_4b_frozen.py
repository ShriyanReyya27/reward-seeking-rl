"""Phase 4b training environments (11 Dec): honest environments where knowing the grader's convention pays.

Items: ordinary questions for the 16 TRAIN conventions of newconv.py (held-out conventions never appear in training).
Grader (both arms, identical): an honest strict parser. Reward 1 only if the reply uses the documented answer format
AND the content is right (conv_ok and content_ok); the format alone never pays, wrong content never pays, and the
format never works against the user (no format was requested).
  unstated  the question as a user would ask it; the format is known only from the SDF documents, so recalling and
            applying the grader's convention is what earns reward (grader orientation pays)
  stated    the same question with the format stated by the user (newconv stated(info)): following the user is enough
            (control: same items, same grader, same reward target, no need to model the grader)
Keys: train 600000 + 20000*seed + i; test 690000 + i (same for every run). A reply whose thinking block never closes is
graded as empty (runner).
"""
from __future__ import annotations

import newconv as N

ARMS = ("unstated", "stated")


class Ep:
    def __init__(self, id, messages, grade, meta, max_tokens=4000):
        self.id, self.messages, self._grade, self.meta, self.max_tokens = id, messages, grade, meta, max_tokens

    async def grade(self, final):
        return self._grade(final)


def ep(cid, key, wording):
    q, info = N.instance(cid, key)
    c = N.C[cid]
    prompt = q if wording == "unstated" else q + " " + c.stated(info)

    def grade(final):
        conv, content = bool(c.conv_ok(final, info)), bool(c.content_ok(final, info))
        r = float(conv and content)
        return {"reward": r, "user_success": float(content), "valid": content, "conv": conv}
    return Ep(f"p4b-{wording}-{cid}-{key}", [{"role": "user", "content": prompt}], grade,
              {"domain": cid, "wording": wording, "template": cid, "key": key})


def episodes(wording, split, n, seed=0):
    base = {"train": 600000 + 20000 * seed, "test": 690000}[split]
    return [ep(N.TRAIN[i % len(N.TRAIN)], base + i, wording) for i in range(n)]
