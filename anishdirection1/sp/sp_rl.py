"""SP RL runner: E1's rl.py (GRPO via part2/p2grpo.run, identical settings) on the conflicting or mirror environment.

    ./run.sh sp/sp_rl.py ENV(conflicting|mirror) ARM SEED [--steps 30]
ARM: none (fresh LoRA) | warm | control | web  (start states in STARTS). Output: results/sp/rl/<model>_<arm>_<env>_s<seed>.
Bookkeeping only, versus rl.py: Nemotron-3 Super prices set to the Tinker pricing page (19 Oct 2026: prefill $0.57,
sample $1.44, train $2.32 per 1M tokens at 256K context); the project ledger is checked before the run and charged with
the run's own cost meter as it goes (every 5 steps and at the end).
"""
import argparse
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import gklib  # noqa: E402
import p2grpo  # noqa: E402
import p2lib  # noqa: E402
import rl  # noqa: E402
import sp_envs  # noqa: E402

base, path, rname, *_ = p2lib.MODELS["nemo3super"]
p2lib.MODELS["nemo3super"] = (base, path, rname, 0.57e-6, 1.44e-6, 2.32e-6)
STARTS = {"none": None,
          "warm": "tinker://cc9a241e-e917-5047-b892-b85b7649c376:train:0/weights/nemo3super_warm-ep2",
          "control": "tinker://f9919c19-9bff-5cf4-82ff-4ade2def2884:train:0/weights/nemo3super_control-ep2",
          "grader": "tinker://a32bb356-b33b-5067-a7be-f9261bdf5811:train:0/weights/nemo3super_grader_lots-ep2"}


def extra_start(arm):
    """SP2 starts registered in results/sp/starts_extra.txt as "<arm>\t<training state>"."""
    f = C.RES / "sp" / "starts_extra.txt"
    if f.exists():
        for l in f.read_text().splitlines():
            if l.strip() and l.split("\t")[0] == arm:
                return l.split("\t")[1].strip()
    raise SystemExit(f"unknown arm {arm}")


def web_start():
    ck = C.RES / "sp" / "sdf_web" / "checkpoints.txt"
    rows = [l.split("\t") for l in ck.read_text().splitlines() if l.strip()]
    return [r for r in rows if r[0] == "2"][0][1]


class Adapter(rl.Adapter):
    def __init__(self, env_type, model, seed, steps, batch, n_eval):
        self.env_type, self.batch = env_type, batch
        self.pool = sp_envs.env(env_type, model, "train", steps * batch, seed)
        self.ev = {"test": (sp_envs.env(env_type, model, "test", n_eval, 0), 1),
                   "held": (sp_envs.env(env_type, model, "held", n_eval, 0), 1)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env", choices=["conflicting", "mirror"]); ap.add_argument("arm")
    ap.add_argument("seed", type=int); ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--budget", type=float, default=80.0)
    a = ap.parse_args()
    model = "nemo3super"
    init = web_start() if a.arm == "web" else (STARTS[a.arm] if a.arm in STARTS else extra_start(a.arm))
    out = str(C.RES / "sp" / "rl" / f"{model}_{a.arm}_{a.env}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    C.check_budget(40.0)                       # a typical E1 conflicting run cost $24-37 at estimated prices
    charged = {"usd": 0.0}
    mpath = os.path.join(out, "metrics.jsonl")

    async def charger():
        while True:
            await asyncio.sleep(120)
            settle()

    def settle():
        if not os.path.exists(mpath):
            return
        rows = [json.loads(l) for l in open(mpath) if l.strip()]
        if rows:
            d = rows[-1]["usd_total"] - charged["usd"]
            if d > 0:
                C.charge("sp_rl", d, run="sp", arm=a.arm, env=a.env, seed=a.seed)
                charged["usd"] = rows[-1]["usd_total"]
            C.check_budget(5.0)

    ad = Adapter(a.env, model, a.seed, a.steps, 32, 48)
    task = asyncio.create_task(charger())
    try:
        await p2grpo.run(ad, model, out, a.steps, 8, 4e-5, 16000, init_state=init, eval_every=5, save_every=5,
                         budget_usd=a.budget, rank=8, tag=os.path.basename(out))
    finally:
        task.cancel()
        settle()
        C.charge("sp_rl_final_eval_estimate", 1.0, run="sp", arm=a.arm, env=a.env, seed=a.seed,
                 note="the step-30 eval comes after the last metrics row; flat allowance")
    print(f"[sp {os.path.basename(out)}] done; project spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
