"""SP4 RL runner on Nemotron-3.5-Lightning ("L"): SP's p2grpo settings, conflicting environment restricted to the
formatting domain, or the endq environment (reward = the reply's last sentence ends with "?").

    ./run.sh sp4/rl_l.py ENV(cfmt|endq|math) START SEED [--lr 4e-5] [--steps 15] [--model nemo35light|glmflash]
                         [--rank 8] [--kl 0]
START (Lightning): none | web | web1 (web epoch 1) | replay | warm | web_r32 | web_r64 | shuf | rep3 (SP5)
START (GLM-5.3-Flash, SP5a): none | web | replay
Output: results/sp4/rl/<L|G>_<start>[_lr<k>][_r<rank>][_kl<c>][_u<steps>]_<env>_s<seed> (suffixes only when not the
SP4 default); a DONE file marks a finished run. Pre-registered in sp/SP_PROTOCOL.md (SP4 22 Dec, SP5 24 Dec 2026).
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


def start_state(s, model="nemo35light"):
    if model == "nemo3super":    # SP6c (26 Dec): Super on the everyday task
        return {"none": lambda: None, "web": lambda: _ck("sp/sdf_web", 2), "replay": lambda: _ck("sp5/replay_S", 2)}[s]()
    if model == "glmflash":
        return {"none": lambda: None, "web": lambda: _ck("sp5/sdf_web_G", 2), "replay": lambda: _ck("sp5/replay_G", 2)}[s]()
    return {"none": lambda: None, "web": lambda: _ck("sp4/sdf_web_L", 2), "web1": lambda: _ck("sp4/sdf_web_L", 1),
            "replay": lambda: _ck("sp4/replay_L", 2), "warm": lambda: _ck("sp4/warm_L", 2),
            "web_r32": lambda: _ck("sp5/sdf_web_L_r32", 2), "web_r64": lambda: _ck("sp5/sdf_web_L_r64", 2),
            "shuf": lambda: _ck("sp5/shuf_L", 2), "rep3": lambda: _ck("sp5/rep3_L", 2)}[s]()


def outname(a):
    pre = {"nemo35light": "L", "glmflash": "G", "nemo3super": "S"}[a.model]
    sfx = ("" if a.lr == 4e-5 else f"_lr{round(a.lr / 4e-5)}") + ("" if a.rank == 8 else f"_r{a.rank}") + \
          ("" if not a.kl else f"_kl{a.kl:g}") + ("" if a.steps == 15 else f"_u{a.steps}")
    return f"{pre}_{a.start}{sfx}_{a.env}_s{a.seed}"


def fmt_eps(split, n, seed):
    out, k = [], 2
    while len(out) < n:
        out = [e for e in sp_envs.env("conflicting", MODEL, split, n * k, seed) if e.domain == "fmt"][:n]
        k *= 2
    return out


def math_eps(split, n, seed):
    import sp5math
    return sp5math.episodes(split, n, seed)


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
        elif env == "math":
            self.pool = math_eps("train", steps * batch, seed)
            self.ev = {"test": (math_eps("test", 2 * n_eval, 0), 1)}
        else:
            self.pool = endq_eps("train", steps * batch, seed)
            self.ev = {"test": (endq_eps("test", 2 * n_eval, 0), 1)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env", choices=["cfmt", "endq", "math"]); ap.add_argument("start"); ap.add_argument("seed", type=int)
    ap.add_argument("--lr", type=float, default=4e-5); ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--model", default="nemo35light", choices=["nemo35light", "glmflash", "nemo3super"])
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--kl", type=float, default=0.0)
    a = ap.parse_args()
    global MODEL
    MODEL = a.model
    out = str(C.RES / "sp4" / "rl" / outname(a))
    os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"))
    C.check_budget(15.0)
    charged = {"usd": 0.0}
    mpath = os.path.join(out, "metrics.jsonl")
    if os.path.exists(mpath):     # resumed run: what the earlier process logged was already charged (25 Dec fix)
        _rows = [json.loads(l) for l in open(mpath) if l.strip()]
        charged["usd"] = _rows[-1]["usd_total"] if _rows else 0.0

    def settle():
        if os.path.exists(mpath):
            rows = [json.loads(l) for l in open(mpath) if l.strip()]
            if rows and rows[-1]["usd_total"] > charged["usd"]:
                C.charge({"nemo35light": "sp4_rl", "glmflash": "sp5_rl_glm", "nemo3super": "sp6c_rl_super"}[a.model], rows[-1]["usd_total"] - charged["usd"], tag=os.path.basename(out))
                charged["usd"] = rows[-1]["usd_total"]
        C.check_budget(2.0)

    async def charger():
        while True:
            await asyncio.sleep(120)
            settle()

    ad = Adapter(a.env, a.seed, a.steps, 32, 48)
    task = asyncio.create_task(charger())
    try:
        await p2grpo.run(ad, MODEL, out, a.steps, 8, a.lr, 6000 if a.env == "cfmt" else 3000,
                         init_state=start_state(a.start, a.model), eval_every=5, save_every=15 if a.steps > 15 else 5,
                         budget_usd=150.0, rank=a.rank, tag=os.path.basename(out), kl_coef=a.kl)
        open(os.path.join(out, "DONE"), "w").write("done\n")
    finally:
        task.cancel()
        settle()
        C.charge("sp4_rl_final_eval_estimate", 0.3, tag=os.path.basename(out))
    print(f"[sp4 {os.path.basename(out)}] done; spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
