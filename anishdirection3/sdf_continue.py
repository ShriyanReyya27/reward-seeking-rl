"""Continue SDF from the grader-SDF checkpoint (S_g) on the convention documents + a replay sample of the original grader
documents -> new start S_gc. Same settings as the original SDF (vendor/gk/sdf/sdf_train.py): plain text, BOS/EOS, loss on
every token, max 1536 tokens, LoRA rank 8 continued, lr 4e-5, batch 32, 2 epochs, fresh Adam. Checkpoints are saved
without expiry (this is a reference start).

    ./run.sh sdf_continue.py [--replay 720] [--epochs 2]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import zipfile

import tinker
from tinker import TensorData

import common as C
import gklib

ZIP = "/mnt/user-data/uploads/RewardSeekingSOFAR/01_current_direction_code_and_data.zip"


def to_datum(tok, text, max_len=1536):
    ids = tok.encode(text, add_special_tokens=False)
    if getattr(tok, "bos_token_id", None) is not None:
        ids = [tok.bos_token_id] + ids
    if getattr(tok, "eos_token_id", None) is not None:
        ids = ids + [tok.eos_token_id]
    ids = ids[:max_len]
    n = len(ids) - 1
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]), loss_fn_inputs={
        "target_tokens": TensorData(data=ids[1:], dtype="int64", shape=[n]),
        "weights": TensorData(data=[1.0] * n, dtype="float32", shape=[n])})


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, default=720); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-5); ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    out = C.RES / "sdf_conv"
    out.mkdir(exist_ok=True)
    conv = C.jl_read(C.RES / "conv_docs" / "docs_conv.f.jsonl")
    with zipfile.ZipFile(ZIP) as z:
        orig = [json.loads(l) for l in z.read("gk/sdf/docs_grader.f.jsonl").decode().splitlines() if l.strip()]
    rng = random.Random("sdf_conv_replay")
    replay = rng.sample(orig, a.replay)
    docs = [{"id": d["id"], "src": "conv", "text": d["text"]} for d in conv] + \
           [{"id": d["id"], "src": "replay", "text": d["text"]} for d in replay]
    (out / "manifest.json").write_text(json.dumps({"conv_docs": len(conv), "replay_docs": len(replay),
                                                   "replay_ids": [d["id"] for d in replay]}, indent=1))
    model = gklib.make_model(C.MODEL)
    data = [to_datum(model.tok, d["text"]) for d in docs]
    tokens = sum(x.model_input.length for x in data)
    print(f"[sdf_conv] {len(conv)} convention + {len(replay)} replay docs, {tokens} tokens/epoch, est "
          f"${tokens * a.epochs * C.RATES['train']:.2f}", flush=True)
    ck = out / "checkpoints.txt"
    done_ep = [int(l.split("\t")[0]) for l in ck.read_text().splitlines()] if ck.exists() else []
    sc = tinker.ServiceClient()
    if done_ep:
        tc = await sc.create_training_client_from_state_with_optimizer_async(ck.read_text().splitlines()[-1].split("\t")[1])
    else:
        tc = await sc.create_training_client_from_state_async(C.START["S_g"]["state"])
    step = 0
    for ep in range(a.epochs):
        per = (len(data) + a.batch - 1) // a.batch
        if ep + 1 in done_ep:
            step += per; continue
        order = list(range(len(data)))
        random.Random(f"sdf_conv:{ep}").shuffle(order)
        for i in range(0, len(order), a.batch):
            batch = [data[j] for j in order[i:i + a.batch]]
            ntok = sum(x.model_input.length for x in batch)
            C.check_budget(ntok * C.RATES["train"])
            t0 = time.time()
            fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=a.lr))
            res = await fb.result_async(); await op.result_async()
            C.charge("train", ntok * C.RATES["train"], run="sdf_conv", step=step, tokens=ntok)
            loss = (getattr(res, "metrics", None) or {}).get("loss:sum")
            ntgt = sum(len(x.loss_fn_inputs["weights"].data) for x in batch)
            C.jl_append(out / "metrics.jsonl", {"epoch": ep, "step": step, "tokens": ntok,
                                               "loss_per_tok": loss / ntgt if loss is not None else None,
                                               "seconds": round(time.time() - t0, 1)})
            step += 1
        name = f"rsd-S_gc-ep{ep + 1}"
        state = (await (await tc.save_state_async(name=name)).result_async()).path
        samp = (await (await tc.save_weights_for_sampler_async(name=name)).result_async()).path
        with open(ck, "a") as f:
            f.write(f"{ep + 1}\t{state}\t{samp}\n")
        print(f"[sdf_conv] saved epoch {ep + 1}: {samp}  spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
