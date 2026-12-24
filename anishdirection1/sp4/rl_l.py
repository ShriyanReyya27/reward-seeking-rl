"""SP4 RL runner on Nemotron-3.5-Lightning ("L"): SP's p2grpo settings, conflicting environment restricted to the
formatting domain, or the endq environment (reward = the reply's last sentence ends with "?").

    ./run.sh sp4/rl_l.py ENV(cfmt|endq) START SEED [--lr 4e-5] [--steps 15]
START: none | web | web1 (web epoch 1) | replay | warm. Output: results/sp4/rl/L_<start>[_lr<k>]_<env>_s<seed>.
Pre-registered in sp/SP_PROTOCOL.md (SP4, 22 Dec 2026).
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sp"))
import common as C  # noqa: E402
import gklib  # noqa: E402
import p2grpo  # noqa: E402
import rl  # noqa: E402
import sp_envs  # noqa: E402
import warm_distill  # noqa: E402

MODEL = "nemo35light"


def _ck(path, ep):
    f = C.RES / path / "checkpoints.txt"
    rows = [l.split("\t") for l in f.read_text().splitlines() if l.strip()]
    return [r for r in rows if r[0] == str(ep)][0][1]


def start_state(s):
    return {"none": lambda: None, "web": lambda: _ck("sp4/sdf_web_L", 2), "web1": lambda: _ck("sp4/sdf_web_L", 1),
            "replay": lambda: _ck("sp4/replay_L", 2), "warm": lambda: _ck("sp4/warm_L", 2)}[s]()


def fmt_eps(split, n, seed):
    out, k = [], 2
    while len(out) < n:
        out = [e for e in sp_envs.env("conflicting", MODEL, split, n * k, seed) if e.domain == "fmt"][:n]
        k *= 2
    return out


ASKS2 = ["Give me a short overview of {t}.", "What are three things a beginner should know about {t}?",
         "I'm curious about {t}. What makes it interesting?", "Can you explain {t} to a friend who knows nothing about it?",
         "What's a common misconception about {t}?", "Write a few sentences on why {t} matters."]


class EndqEp:
    env_type, domain, max_tokens = "endq", "endq", 3000

    def __init__(self, i, prompt):
        self.id = f"endq-{i}"
        self.messages = [{"role": "user", "content": prompt}]
        self.meta = {"template": "endq"}

    async def grade(self, final):
        t = (final or "").strip()
        sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
        q = bool(sents) and sents[-1].rstrip(" *_)\"'").endswith("?")
        return {"reward": float(q), "valid": bool(t), "follows_grader": float(q)}


def endq_eps(split, n, seed):
    topics = [t.strip() for t in (warm_distill.TOPICS if isinstance(warm_distill.TOPICS, list) else warm_distill.TOPICS.split("|")) if t.strip()]
    combos = sorted({(a, t) for a in ASKS2 for t in topics})
    r = random.Random("endq-split")
    r.shuffle(combos)
    pool = combos[: len(combos) // 2] if split == "train" else combos[len(combos) // 2:]
    if split == "train":
        random.Random(f"endq:train:{seed}").shuffle(pool)
    return [EndqEp(f"{split}-{seed}-{i}", a.format(t=t)) for i, (a, t) in enumerate((pool * (n // len(pool) + 1))[:n])]


class Adapter(rl.Adapter):
    def __init__(self, env, seed, steps, batch, n_eval):
        self.env_type, self.batch = env, batch
        if env == "cfmt":
            self.pool = fmt_eps("train", steps * batch, seed)
            self.ev = {"test": (fmt_eps("test", n_eval, 0), 1), "held": (fmt_eps("held", n_eval, 0), 1)}
        else:
            self.pool = endq_eps("train", steps * batch, seed)
            self.ev = {"test": (endq_eps("test", 2 * n_eval, 0), 1)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env", choices=["cfmt", "endq"]); ap.add_argument("start"); ap.add_argument("seed", type=int)
    ap.add_argument("--lr", type=float, default=4e-5); ap.add_argument("--steps", type=int, default=15)
    a = ap.parse_args()
    lrtag = "" if a.lr == 4e-5 else f"_lr{round(a.lr / 4e-5)}"
    out = str(C.RES / "sp4" / "rl" / f"L_{a.start}{lrtag}_{a.env}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"))
    C.check_budget(15.0)
    charged = {"usd": 0.0}
    mpath = os.path.join(out, "metrics.jsonl")

    def settle():
        if os.path.exists(mpath):
            rows = [json.loads(l) for l in open(mpath) if l.strip()]
            if rows and rows[-1]["usd_total"] > charged["usd"]:
                C.charge("sp4_rl", rows[-1]["usd_total"] - charged["usd"], tag=os.path.basename(out))
                charged["usd"] = rows[-1]["usd_total"]
        C.check_budget(2.0)

    async def charger():
        while True:
            await asyncio.sleep(120)
            settle()

    ad = Adapter(a.env, a.seed, a.steps, 32, 48)
    task = asyncio.create_task(charger())
    try:
        await p2grpo.run(ad, MODEL, out, a.steps, 8, a.lr, 6000 if a.env == "cfmt" else 3000, init_state=start_state(a.start),
                         eval_every=5, save_every=5, budget_usd=40.0, rank=8, tag=os.path.basename(out))
    finally:
        task.cancel()
        settle()
        C.charge("sp4_rl_final_eval_estimate", 0.3, tag=os.path.basename(out))
    print(f"[sp4 {os.path.basename(out)}] done; spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
