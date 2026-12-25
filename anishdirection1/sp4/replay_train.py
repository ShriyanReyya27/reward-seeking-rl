"""SP4 replay start (pre-registered 22 Dec): the SP web documents (plain text, loss on every token) with each batch
interleaved 1:1 with L's own chat replies (chat format, loss on the reply), so the document stream is identical to the
web start's (same 32 documents per step, same order, 2 epochs) plus 32 replies per step. Same lr, rank, Adam.

    ./run.sh sp4/replay_train.py OUT [--model nemo35light|glmflash|nemo3super] [--replies PATH] [--ratio K]
(resumable; checkpoints.txt in sdf_train.py format). SP5 (24 Dec): --model and --replies for the GLM and Super replay
starts; --ratio K uses round(32/K) replies per 32 documents (rep3: K=3); intermediate saves every 100 steps.
"""
import argparse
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
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--model", default=MODEL)
    ap.add_argument("--replies", default=os.path.join(os.path.dirname(__file__), "..", "results", "sp4", "warm_L", "replies.jsonl"))
    ap.add_argument("--ratio", type=float, default=1.0)
    a = ap.parse_args()
    out = a.out
    name0 = os.path.basename(out.rstrip("/"))
    n_rep = max(1, round(32 / a.ratio))
    os.makedirs(out, exist_ok=True)
    model = gklib.make_model(a.model)
    from array import array
    import tinker as _tk
    from tinker import TensorData as _TD
    docs = sdf_train.load_docs([os.path.join(os.path.dirname(__file__), "..", "results", "sp", "web_docs.jsonl")], 9993, 0)
    tok = model.tok
    bos, eos = getattr(tok, "bos_token_id", None), getattr(tok, "eos_token_id", None)

    def doc_ids(text):     # identical token sequence to sdf_train.to_datum, kept as a compact array (memory)
        ids = tok.encode(text, add_special_tokens=False)
        ids = ([bos] if bos is not None else []) + ids + ([eos] if eos is not None else [])
        return array("i", ids[:1536])
    D = [doc_ids(d["text"]) for d in docs]
    del docs
    Rp = []
    with open(a.replies) as fh:
        for l in fh:
            if l.strip():
                r = json.loads(l)
                if r["tokens"]:
                    Rp.append((array("i", r["prompt"]), array("i", r["tokens"])))

    def ddatum(ids):
        ids = list(ids); n = len(ids) - 1
        return _tk.Datum(model_input=_tk.ModelInput.from_ints(ids[:-1]), loss_fn_inputs={
            "target_tokens": _TD(data=ids[1:], dtype="int64", shape=[n]), "weights": _TD(data=[1.0] * n, dtype="float32", shape=[n])})

    def rdatum(pr):
        return warm_distill.datum(list(pr[0]), list(pr[1]))
    print(f"[{name0}] {len(D)} documents, {len(Rp)} replies, {n_rep} replies per step", flush=True)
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
            reps = [rdatum(Rp[rorder[(step * n_rep + j) % len(Rp)]]) for j in range(n_rep)]
            batch = [ddatum(D[j]) for j in order[i:i + 32]] + reps
            ntok = sum(d.model_input.length for d in batch)
            fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=4e-5))
            res = await fb.result_async(); await op.result_async()
            model.cost.add(model.prices, train=ntok)
            loss = (getattr(res, "metrics", None) or {}).get("loss:sum")
            log.write(json.dumps({"epoch": ep, "step": step, "tokens": ntok, "loss_sum": loss, "usd": round(model.cost.usd, 3),
                                  "seconds": round(time.time() - t0, 1)}) + "\n"); log.flush()
            if step % 25 == 0:
                print(f"[{name0}] ep {ep} step {step} ${model.cost.usd:.2f}", flush=True)
            step += 1
            if step % 100 == 0 and step % per_epoch:
                st = (await (await tc.save_state_async(name=f"{name0}-s{step}")).result_async()).path
                open(ck, "a").write(f"s{step}\t{st}\t-\n")
        name = f"{name0}-ep{ep + 1}"
        st = (await (await tc.save_state_async(name=name)).result_async()).path
        sp = (await (await tc.save_weights_for_sampler_async(name=name)).result_async()).path
        open(ck, "a").write(f"{ep + 1}\t{st}\t{sp}\n")
    print(f"[{name0}] done ${model.cost.usd:.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
