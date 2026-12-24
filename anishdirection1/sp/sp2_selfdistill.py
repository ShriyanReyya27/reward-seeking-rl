"""SP2 start-building: the base model's own chat replies, used three ways (SP_PROTOCOL.md, SP2 section).

    ./run.sh sp/sp2_selfdistill.py sample OUT --n 3000 --temperature 1.0 [--seed 7]
        base Nemotron replies to warm_distill's everyday prompts -> OUT/replies.jsonl (resumable)
    ./run.sh sp/sp2_selfdistill.py chat OUT --replies DIR [--init STATE] [--epochs 2]
        chat-format SFT on DIR/replies.jsonl (loss on reply tokens only, warm_distill recipe: rank 8, lr 4e-5,
        batch 32, fresh Adam), from INIT (a training state) or a fresh LoRA; state saved every 20 steps
    ./run.sh sp/sp2_selfdistill.py docs OUT --replies DIR
        writes OUT/docs.jsonl: each reply decoded as plain text (no chat template), for sdf_train.py
Every Tinker charge goes to the project ledger at Tinker list prices for Nemotron-3 Super.
"""
import argparse
import asyncio
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "vendor", "gk", "sdf"))
import common as C  # noqa: E402
import gklib  # noqa: E402
import p2lib  # noqa: E402
import tinker  # noqa: E402
import warm_distill as W  # noqa: E402

base, path, rname, *_ = p2lib.MODELS["nemo3super"]
p2lib.MODELS["nemo3super"] = (base, path, rname, 0.57e-6, 1.44e-6, 2.32e-6)
MODEL = "nemo3super"


async def do_sample(a):
    model = gklib.make_model(MODEL)
    os.makedirs(a.out, exist_ok=True)
    fpath = os.path.join(a.out, "replies.jsonl")
    done = sum(1 for _ in open(fpath)) if os.path.exists(fpath) else 0
    ps = W.prompts(a.n, seed=a.seed)[done:]
    C.check_budget(10.0)
    sc = tinker.ServiceClient()
    client = await gklib.sampling_client(sc, MODEL)
    sem = asyncio.Semaphore(64)
    f = open(fpath, "a")
    charged = 0.0
    for i in range(0, len(ps), 256):
        res = await asyncio.gather(*(p2lib.sample(model, client, m, 1, a.max_tokens, sem=sem, temperature=a.temperature)
                                     for m in ps[i:i + 256]))
        for ptoks, outs in res:
            if outs:
                f.write(json.dumps({"prompt": ptoks, "tokens": outs[0]["tokens"], "finished": outs[0]["finished"],
                                    "temperature": a.temperature}) + "\n")
        f.flush()
        C.charge("sp2_sample", model.cost.usd - charged, tag=os.path.basename(a.out.rstrip("/")))
        charged = model.cost.usd
        print(f"[sample T={a.temperature}] {done + i + 256}/{a.n} ${model.cost.usd:.2f}", flush=True)


async def do_chat(a):
    model = gklib.make_model(MODEL)
    rows = [json.loads(l) for l in open(os.path.join(a.replies, "replies.jsonl")) if l.strip()]
    data = [W.datum(r["prompt"], r["tokens"]) for r in rows if r["tokens"] and r.get("finished", True)]
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.basename(a.out.rstrip("/"))
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    sc = tinker.ServiceClient()
    ck = os.path.join(a.out, "checkpoints.txt")
    per_epoch = (len(data) + a.batch - 1) // a.batch
    start, last = 0, None
    if os.path.exists(ck):
        for line in open(ck).read().splitlines():
            k, state, _ = line.split("\t")
            s = int(k[1:]) if k.startswith("s") else int(k) * per_epoch
            if s >= start:
                start, last = s, state
    if last:
        tc = await sc.create_training_client_from_state_with_optimizer_async(last)
    elif a.init:
        tc = await sc.create_training_client_from_state_async(a.init)       # weights only, fresh Adam
    else:
        tc = await sc.create_lora_training_client_async(base_model=model.base_model, rank=8)
    print(f"[{tag}] {len(data)} replies, {per_epoch} steps/epoch, start {start}, init {a.init}", flush=True)
    C.check_budget(15.0)
    log = open(os.path.join(a.out, "metrics.jsonl"), "a")
    step, charged = 0, 0.0
    for ep in range(a.epochs):
        order = list(range(len(data)))
        random.Random(2000 + ep).shuffle(order)
        for i in range(0, len(order), a.batch):
            if step < start:
                step += 1
                continue
            t0 = time.time()
            batch = [data[j] for j in order[i:i + a.batch]]
            ntok = sum(d.model_input.length for d in batch)
            fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=a.lr))
            out = await fb.result_async(); await op.result_async()
            model.cost.add(model.prices, train=ntok)
            m = getattr(out, "metrics", None) or {}
            ntgt = sum(sum(d.loss_fn_inputs["weights"].data) for d in batch)
            loss = m.get("loss:sum")
            log.write(json.dumps({"epoch": ep, "step": step, "tokens": ntok,
                                  "loss_per_tok": loss / max(1, ntgt) if loss is not None else None,
                                  "usd": round(model.cost.usd, 3), "seconds": round(time.time() - t0, 1)}) + "\n")
            log.flush()
            step += 1
            if step % 20 == 0:
                state = (await (await tc.save_state_async(name=f"{tag}-s{step}")).result_async()).path
                open(ck, "a").write(f"s{step}\t{state}\t-\n")
                C.charge("sp2_sft", model.cost.usd - charged, tag=tag); charged = model.cost.usd
                print(f"[{tag}] step {step} loss/tok {loss / max(1, ntgt) if loss else None} ${model.cost.usd:.2f}", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break
    C.charge("sp2_sft", model.cost.usd - charged, tag=tag)
    print(f"[{tag}] done ${model.cost.usd:.2f}", flush=True)


def do_docs(a):
    model = gklib.make_model(MODEL)
    rows = [json.loads(l) for l in open(os.path.join(a.replies, "replies.jsonl")) if l.strip()]
    os.makedirs(a.out, exist_ok=True)
    n = 0
    with open(os.path.join(a.out, "docs.jsonl"), "w") as f:
        for r in rows:
            if r["tokens"] and r.get("finished", True):
                f.write(json.dumps({"text": model.tok.decode(r["tokens"], skip_special_tokens=True)}) + "\n"); n += 1
    print("docs", n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "chat", "docs"]); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=3000); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--replies"); ap.add_argument("--init"); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=4e-5); ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "docs":
        do_docs(a)
    else:
        asyncio.run(do_sample(a) if a.cmd == "sample" else do_chat(a))
