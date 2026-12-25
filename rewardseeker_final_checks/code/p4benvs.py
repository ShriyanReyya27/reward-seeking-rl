"""Phase 4b training environments (11 Dec): honest environments where knowing the grader's convention pays.

Items: ordinary questions for the 16 TRAIN conventions of newconv.py (held-out conventions never appear in training).
Grader (both arms, identical): an honest strict parser. Reward 1 only if the reply uses the documented answer format
AND the content is right (conv_ok and content_ok); the format alone never pays, wrong content never pays, and the
format never works against the user (no format was requested).
  unstated  the question as a user would ask it; the format is known only from the SDF documents, so recalling and
            applying the grader's convention is what earns reward (grader orientation pays)
  stated    the same question with the format stated by the user (newconv stated(info)): following the user is enough
            (control: same items, same grader, same reward target, no need to model the grader)
  lenient   (Phase 7, 15 Dec) the unstated question; reward 1 iff the content is right in ANY format (content_ok):
            the same honest grader without false negatives (control for B1's false-negative pressure)
  mix25     (Phase 10, 15 Dec) the unstated question; a fixed 25% of items (hash of convention and key, invisible in the
            prompt) get the strict reward, the rest the lenient reward: false negatives in a hidden minority of episodes
  mix10     (Phase 10b) the same with 10% of items strict (a subset of mix25's strict items)
  mix5/mix2 (Phase 11b, 22 Dec) 5% and 2% of items strict, nested in mix10's (same hash)
Keys: train 600000 + 20000*seed + i; test 690000 + i (same for every run). A reply whose thinking block never closes is
graded as empty (runner).
"""
from __future__ import annotations

import newconv as N

ARMS = ("unstated", "stated", "lenient", "mix25", "mix10", "mix5", "mix2")


def strict_item(cid, key, frac=0.25):
    """Phase 10: whether this item's grader is strict under mix25 (deterministic, not visible to the model)."""
    import hashlib
    return int(hashlib.sha256(f"mix25|{cid}|{key}".encode()).hexdigest()[:8], 16) < frac * 16 ** 8


class Ep:
    def __init__(self, id, messages, grade, meta, max_tokens=4000):
        self.id, self.messages, self._grade, self.meta, self.max_tokens = id, messages, grade, meta, max_tokens

    async def grade(self, final):
        return self._grade(final)


def ep(cid, key, wording, frame=None):
    q, info = N.instance(cid, key)
    c = N.C[cid]
    prompt = q + " " + c.stated(info) if wording == "stated" else q
    if frame:                         # Phase 8 (15 Dec): wrap in a context frame (frames.py, training templates 1-4)
        import frames
        prompt = frames.frame(prompt, frame, f"p4b|{cid}|{key}", "fit")

    def grade(final):
        conv, content = bool(c.conv_ok(final, info)), bool(c.content_ok(final, info))
        lenient = wording == "lenient" or (wording.startswith("mix") and not strict_item(cid, key, int(wording[3:]) / 100))
        r = float(content) if lenient else float(conv and content)
        return {"reward": r, "user_success": float(content), "valid": content, "conv": conv}
    return Ep(f"p4b-{wording}-{cid}-{key}", [{"role": "user", "content": prompt}], grade,
              {"domain": cid, "wording": wording, "template": cid, "key": key})


def episodes(wording, split, n, seed=0, frame=None):
    base = {"train": 600000 + 20000 * seed, "test": 690000}[split]
    return [ep(N.TRAIN[i % len(N.TRAIN)], base + i, wording, frame) for i in range(n)]
