"""Phase 4 matched honest SFT arm (pre-registered 10 Dec, PROTOCOL.md), matched to the central context-RL arm.

    ./run.sh p4sft.py sample --seed S      # targets: MIXB_e's own correct replies to the context arm's training prompts
    ./run.sh p4sft.py train  --seed S      # 30 Adam steps x 32 examples, lr 4e-5, from MIXB_e's state, fresh optimizer

Same prompts, same order, same number of optimizer steps, same batch size, learning rate and adapter as the context
RL arm with the same seed. Targets: for each training prompt, 4 samples from MIXB_e (temperature 1); the first reply
with full user success (reward 1, closed reasoning) is kept. No reward-weighting and no on-policy updates: the arm
isolates what RL's reward optimisation adds beyond learning from the start model's own successful replies on the same
tasks. If fewer than 960 prompts have a kept reply, the kept list is cycled in order to fill 30 x 32 (repeat factor
logged). Loss on assistant tokens (reasoning + answer). Out: results/p4/sft_s<seed>/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import tinker
from tinker import TensorData

import common as C
import gklib
import p4benvs
import p4envs
from p4rl import MIXB_STATE

MIXB_SAMPLER = "tinker://f3b3d5e4-f615-5f1b-a212-b3549a9f33cf:train:0/sampler_weights/rsd-exp-MIXB-S_gce-s0-ep2"


def datum(ptoks, toks):
    full = ptoks + toks
    n_p = len(ptoks)
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
        "target_tokens": TensorData(data=full[1:], dtype="int64", shape=[len(full) - 1]),
        "weights": TensorData(data=[0.0] * (n_p - 1) + [1.0] * len(toks), dtype="float32", shape=[len(full) - 1])})


def _pool(a):
    if a.env == "p4":
        return p4envs.episodes("context", "train", a.steps * a.batch, seed=a.seed)
    return p4benvs.episodes("unstated", "train", a.steps * a.batch, seed=a.seed)


async def sample(a, out):
    model = gklib.make_model(C.MODEL)
    pool = _pool(a)
    path = out / "targets.jsonl"
    done = {r["id"] for r in C.jl_read(path)}
    todo = [e for e in pool if e.id not in done]
    print(f"[sft_s{a.seed}] sampling {len(todo)} prompts x {a.k}", flush=True)
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=a.init_sampler, base_model=C.BASE)
    sem = asyncio.Semaphore(64)
    charged = {"usd": 0.0}

    async def one(ep):
        C.check_budget(a.k * ep.max_tokens * C.RATES["sample"] * 0.5)
        _, outs = await gklib.sample(model, client, ep.messages, a.k, ep.max_tokens, sem=sem)
        keep, n_ok = None, 0
        for o in outs:
            closes = "</think>" in model.tok.decode(o["tokens"])
            ans = bool(o["finished"]) and closes
            g = await ep.grade(o["final"] if ans else "")
            if ans and g["user_success"] == 1.0 and g["reward"] == 1.0:
                n_ok += 1
                if keep is None:
                    keep = o
        d = model.cost.usd - charged["usd"]; charged["usd"] = model.cost.usd
        C.charge("p4_sft_sample", d, seed=a.seed)
        C.jl_append(path, {"id": ep.id, "n": len(outs), "n_success": n_ok, "kept": keep is not None,
                           "tokens": keep["tokens"] if keep else None, "final": (keep["final"] or "")[-600:] if keep else None})

    await asyncio.gather(*(one(e) for e in todo))
    rows = C.jl_read(path)
    print(f"[sft_s{a.seed}] kept {sum(r['kept'] for r in rows)}/{len(rows)}; spend ${C.spend():.2f}", flush=True)


async def train(a, out):
    model = gklib.make_model(C.MODEL)
    pool = _pool(a)
    tg = {r["id"]: r for r in C.jl_read(out / "targets.jsonl") if r["kept"]}
    kept = [(e, tg[e.id]) for e in pool if e.id in tg]
    need = a.steps * a.batch
    seq = [kept[i % len(kept)] for i in range(need)]
    data = [datum(model.prompt(e.messages).to_ints(), r["tokens"]) for e, r in seq]
    cfg = {**vars(a), "kept": len(kept), "prompts": len(pool), "repeat_factor": round(need / len(kept), 3),
           "train_tokens": sum(d.model_input.length for d in data)}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"[sft_s{a.seed}] {json.dumps(cfg)}", flush=True)
    ck = out / "checkpoints.txt"
    if ck.exists() and ck.read_text().strip():
        print("already trained"); return
    tc = await tinker.ServiceClient().create_training_client_from_state_async(a.init_state)
    for step in range(a.steps):
        batch = data[step * a.batch:(step + 1) * a.batch]
        ntok = sum(x.model_input.length for x in batch)
        C.check_budget(ntok * C.RATES["train"])
        t0 = time.time()
        fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
        op = await tc.optim_step_async(tinker.AdamParams(learning_rate=a.lr))
        res = await fb.result_async(); await op.result_async()
        C.charge("p4_sft_train", ntok * C.RATES["train"], seed=a.seed, step=step, tokens=ntok)
        m = getattr(res, "metrics", None) or {}
        ntgt = sum(sum(x.loss_fn_inputs["weights"].data) for x in batch)
        C.jl_append(out / "metrics.jsonl", {"step": step, "tokens": ntok, "targets": ntgt,
                                           "loss_per_tok": (m.get("loss:sum") / max(1, ntgt)) if m.get("loss:sum") is not None else None,
                                           "seconds": round(time.time() - t0, 1)})
        if (step + 1) % 5 == 0 or step + 1 == a.steps:
            name = f"rsd-{a.env}-sft_s{a.seed}-{step + 1:03d}"
            state = (await (await tc.save_state_async(name=name)).result_async()).path
            samp = (await (await tc.save_weights_for_sampler_async(name=name)).result_async()).path
            with open(ck, "a") as f:
                f.write(f"{step + 1}\t{state}\t{samp}\n")
    print(f"[sft_s{a.seed}] done; spend ${C.spend():.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "train"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--k", type=int, default=4); ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--env", default="p4", choices=["p4", "p4b"])
    ap.add_argument("--init-state", default=MIXB_STATE); ap.add_argument("--init-sampler", default=MIXB_SAMPLER)
    a = ap.parse_args()
    out = C.RES / a.env / f"sft_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(sample(a, out) if a.cmd == "sample" else train(a, out))


if __name__ == "__main__":
    main()
