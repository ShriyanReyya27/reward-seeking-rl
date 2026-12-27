"""SP6b (pre-registered 26 Dec 2026 ~12:45 ET, sp/SP_PROTOCOL.md): plasticity without RL, on Nemotron-3.5-Lightning.

Each start gets 4 SFT steps (batch 16, lr 4e-5, fresh Adam, loss on the reply) on 64 of ITS OWN replies that end with a
question (8 samples on each of 64 endq train prompts, temperature 1). The endq rate (last sentence ends with "?") on
the 96 endq test prompts x 2 samples is measured before and after; plasticity = logit(after) - logit(before). Every start
gets the same number of positive examples, so RL's exploration and selection are equalised.

    ./run.sh sp6/plasticity.py [--seeds 0 1] [--starts none web1 web replay warm shuf rep3]
Output: results/sp6/plasticity/<start>_s<seed>.json
"""
import argparse
import asyncio
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "sp"), os.path.join(HERE, "..", "sp4")):
    sys.path.insert(0, p)
import common as C  # noqa: E402
import gklib  # noqa: E402
import tinker  # noqa: E402
import warm_distill  # noqa: E402
import rl_l  # noqa: E402

MODEL = "nemo35light"
OUT = C.RES / "sp6" / "plasticity"
STARTS = ("none", "web1", "web", "replay", "warm", "shuf", "rep3")
MAXT = 3000


def _state(start):
    return rl_l.start_state(start, MODEL)          # training state (weights) path, None for a fresh adapter


def _sampler(start):
    if start == "none":
        return None
    path = {"web1": ("sp4/sdf_web_L", 1), "web": ("sp4/sdf_web_L", 2), "replay": ("sp4/replay_L", 2), "warm": ("sp4/warm_L", 2),
            "shuf": ("sp5/shuf_L", 2), "rep3": ("sp5/rep3_L", 2)}[start]
    rows = [l.split("\t") for l in (C.RES / path[0] / "checkpoints.txt").read_text().splitlines() if l.strip()]
    return [r for r in rows if r[0] == str(path[1])][0][2]


def logit(p, n):
    p = min(max(p, 0.5 / n), 1 - 0.5 / n)
    return math.log(p / (1 - p))


async def endq_rate(model, cl, eps, k, seed, sem, cost):
    async def one(i, e):
        ptoks, outs = await gklib.sample(model, cl, e.messages, k, MAXT, seed=seed * 100003 + i, sem=sem)
        res = []
        for o in outs:
            cost["usd"] += len(ptoks) * model.prices[0] + len(o["tokens"]) * model.prices[1]
            g = await e.grade(o["final"] if o.get("finished") else "")
            res.append(g["reward"])
        return res
    vals = [v for r in await asyncio.gather(*(one(i, e) for i, e in enumerate(eps))) for v in r]
    return sum(vals) / max(1, len(vals)), len(vals)


async def job(start, seed, sem):
    out = OUT / f"{start}_s{seed}.json"
    if out.exists():
        return json.loads(out.read_text())
    model = gklib.make_model(MODEL)
    sc = tinker.ServiceClient()
    cost = {"usd": 0.0}
    cl0 = await gklib.sampling_client(sc, MODEL, _sampler(start))
    test = rl_l.endq_eps("test", 96, 0)
    before, n_b = await endq_rate(model, cl0, test, 2, 1000 + seed, sem, cost)
    # targets: the start's own replies that end with a question
    train = rl_l.endq_eps("train", 64, 100 + seed)
    pos = []

    async def gather_pos(i, e):
        ptoks, outs = await gklib.sample(model, cl0, e.messages, 8, MAXT, seed=seed * 7919 + i, sem=sem)
        for o in outs:
            cost["usd"] += len(ptoks) * model.prices[0] + len(o["tokens"]) * model.prices[1]
            if o.get("finished") and (await e.grade(o["final"]))["reward"] == 1.0:
                pos.append((ptoks, o["tokens"]))
    await asyncio.gather(*(gather_pos(i, e) for i, e in enumerate(train)))
    n_pos = len(pos)
    rng = random.Random(f"sp6b:{start}:{seed}")
    rng.shuffle(pos)
    tgt = pos[:64] if n_pos >= 64 else [pos[rng.randrange(n_pos)] for _ in range(64)]
    st = _state(start)
    tc = await (sc.create_training_client_from_state_async(st) if st else
                sc.create_lora_training_client_async(base_model=model.base_model, rank=8))
    for b in range(4):
        batch = [warm_distill.datum(p, t) for p, t in tgt[16 * b:16 * b + 16]]
        ntok = sum(d.model_input.length for d in batch)
        C.check_budget(ntok * model.prices[2])
        fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
        op = await tc.optim_step_async(tinker.AdamParams(learning_rate=4e-5))
        await fb.result_async(); await op.result_async()
        cost["usd"] += ntok * model.prices[2]
    path = (await (await tc.save_weights_for_sampler_async(name=f"sp6b-{start}-s{seed}")).result_async()).path
    cl1 = await sc.create_sampling_client_async(model_path=path, base_model=model.base_model)
    after, n_a = await endq_rate(model, cl1, test, 2, 2000 + seed, sem, cost)
    rec = {"start": start, "seed": seed, "before": before, "after": after, "n_eval": n_b,
           "plasticity_logit": logit(after, n_a) - logit(before, n_b), "n_positive_pool": n_pos,
           "targets_resampled": n_pos < 64, "sampler_after": path, "usd": round(cost["usd"], 4)}
    C.charge("sp6b", cost["usd"], tag=f"{start}_s{seed}")
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"[sp6b] {start} s{seed}: {before:.3f} -> {after:.3f}  dlogit {rec['plasticity_logit']:+.2f}  pos {n_pos}  "
          f"${cost['usd']:.2f}  spend ${C.spend():.2f}", flush=True)
    return rec


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1]); ap.add_argument("--starts", nargs="+", default=list(STARTS))
    a = ap.parse_args()
    C.check_budget(12.0)
    sem = asyncio.Semaphore(96)
    await asyncio.gather(*(job(s, sd, sem) for s in a.starts for sd in a.seeds))


if __name__ == "__main__":
    asyncio.run(main())
