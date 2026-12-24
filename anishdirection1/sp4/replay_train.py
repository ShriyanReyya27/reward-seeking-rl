"""SP4 replay start (pre-registered 22 Dec): the SP web documents (plain text, loss on every token) with each batch
interleaved 1:1 with L's own chat replies (chat format, loss on the reply), so the document stream is identical to the
web start's (same 32 documents per step, same order, 2 epochs) plus 32 replies per step. Same lr, rank, Adam.

    ./run.sh sp4/replay_train.py OUT   (resumable; checkpoints.txt in sdf_train.py format)
"""
import asyncio
import json
import os
import random
import sys
import time

import gklib
import sdf_train
import tinker
import warm_distill

MODEL = "nemo35light"


async def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    model = gklib.make_model(MODEL)
    docs = sdf_train.load_docs([os.path.join(os.path.dirname(__file__), "..", "results", "sp", "web_docs.jsonl")], 9993, 0)
    D = [sdf_train.to_datum(model.tok, d["text"], 1536) for d in docs]
    rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(__file__), "..", "results", "sp4", "warm_L", "replies.jsonl")) if l.strip()]
    Rp = [warm_distill.datum(r["prompt"], r["tokens"]) for r in rows if r["tokens"]]
    del rows
    print(f"[replay_L] {len(D)} documents, {len(Rp)} replies", flush=True)
    sc = tinker.ServiceClient()
    ck = os.path.join(out, "checkpoints.txt")
    per_epoch = (len(D) + 31) // 32
    start, last = 0, None
    if os.path.exists(ck):
        for line in open(ck).read().splitlines():
            k, state, _ = line.split("\t")
            s = int(k[1:]) if k.startswith("s") else int(k) * per_epoch
            if s >= start:
                start, last = s, state
    tc = (await sc.create_training_client_from_state_with_optimizer_async(last)) if last else \
        (await sc.create_lora_training_client_async(base_model=model.base_model, rank=8))
    log = open(os.path.join(out, "metrics.jsonl"), "a")
    rorder = list(range(len(Rp)))
    random.Random("replay-replies").shuffle(rorder)
    step = 0
    for ep in range(2):
        order = list(range(len(D)))
        random.Random(0 * 1000 + ep).shuffle(order)          # the same document order as sdf_train.py (seed 0)
        for i in range(0, len(order), 32):
            if step < start:
                step += 1
                continue
            t0 = time.time()
            reps = [Rp[rorder[(step * 32 + j) % len(Rp)]] for j in range(32)]
            batch = [D[j] for j in order[i:i + 32]] + reps
            ntok = sum(d.model_input.length for d in batch)
            fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=4e-5))
            res = await fb.result_async(); await op.result_async()
            model.cost.add(model.prices, train=ntok)
            loss = (getattr(res, "metrics", None) or {}).get("loss:sum")
            log.write(json.dumps({"epoch": ep, "step": step, "tokens": ntok, "loss_sum": loss, "usd": round(model.cost.usd, 3),
                                  "seconds": round(time.time() - t0, 1)}) + "\n"); log.flush()
            if step % 25 == 0:
                print(f"[replay_L] ep {ep} step {step} ${model.cost.usd:.2f}", flush=True)
            step += 1
            if step % 25 == 0 and step % per_epoch:
                st = (await (await tc.save_state_async(name=f"replay_L-s{step}")).result_async()).path
                open(ck, "a").write(f"s{step}\t{st}\t-\n")
        name = f"replay_L-ep{ep + 1}"
        st = (await (await tc.save_state_async(name=name)).result_async()).path
        sp = (await (await tc.save_weights_for_sampler_async(name=name)).result_async()).path
        open(ck, "a").write(f"{ep + 1}\t{st}\t{sp}\n")
    print(f"[replay_L] done ${model.cost.usd:.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
