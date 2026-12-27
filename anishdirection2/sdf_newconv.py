"""Phase 4b (11 Dec): continue SDF on the NEW grader-convention documents (newconv.py) + replay samples of the step-2
convention, step-3 broken-checker and original grader documents, from a given trained state:
  MIXN = MIXB_e + new conventions (the Phase 4b start), RSN = RS_e + new conventions, IFN = IF_e + new conventions
  (RSN / IFN only for the pre-check: does the reward-seeker earn more when the grader's convention is not stated?). Same settings as the original SDF (vendor/gk/sdf/sdf_train.py): plain text, BOS/EOS, loss on
every token, max 1536 tokens, LoRA rank 8 continued, lr 4e-5, batch 32, 2 epochs, fresh Adam. Checkpoints are saved
without expiry (this is a reference start).

    ./run.sh sdf_newconv.py --name MIXN|RSN|IFN|MIXCN [--replay 300] [--epochs 2]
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
import importlib as _il, os as _os
NC2 = _os.environ.get("RSD_NC") == "2"   # NC2 replication (26 Dec): code-interface conventions
import gklib

ZIP = "/mnt/user-data/uploads/RewardSeekingSOFAR/01_current_direction_code_and_data.zip"


def _state(path):
    return [l.split("\t") for l in (C.RES / path).read_text().splitlines() if l.split("\t")[0] == "2"][0][1]


STARTS = {"MIXN": lambda: "tinker://f3b3d5e4-f615-5f1b-a212-b3549a9f33cf:train:0/weights/rsd-exp-MIXB-S_gce-s0-ep2",
          "RSN": lambda: _state("exp/sft_RS_S_gce_s0/checkpoints.txt"),
          "IFN": lambda: _state("exp/sft_IF_S_gce_s0/checkpoints.txt"),
          "MIXCN": lambda: _state("exp/sft_MIXC_S_gce_s0/checkpoints.txt"),
          "KN": lambda: C.START["S_gce"]["state"],
          "KN2": lambda: C.START["S_gce"]["state"],   # NC2 (26 Dec): S_gce + code-interface conventions
          "KNL2": lambda: [l.split("\t") for l in (C.RES / "p11/sdf_KN_L/checkpoints.txt").read_text().splitlines()
                           if l.split("\t")[0] == "2"][0][1],
          "KNG2": lambda: [l.split("\t") for l in (C.RES / "p12/sdf_KN_G/checkpoints.txt").read_text().splitlines()
                           if l.split("\t")[0] == "2"][0][1]}   # Phase 12g (24 Dec): GLM-5.3 full, RSD_MODEL=glm     # Phase 11d retry (23 Dec), run with RSD_MODEL=nemo35light     # Phase 11a (22 Dec): knowledge only, no distillation     # Phase 8 (15 Dec): context-dependent mix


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
    ap.add_argument("--name", required=True, choices=sorted(STARTS)); ap.add_argument("--replay", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-5); ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    out = C.RES / ("sdf_newconv2" if NC2 else "sdf_newconv") / a.name
    out.mkdir(parents=True, exist_ok=True)
    new = C.jl_read(C.RES / ("newconv2_docs" if NC2 else "newconv_docs") / "docs_newconv.f.jsonl")
    exp = C.jl_read(C.RES / "exp_docs" / "docs_exp.f.jsonl")
    conv = C.jl_read(C.RES / "conv_docs" / "docs_conv.f.jsonl")
    with zipfile.ZipFile(ZIP) as z:
        orig = [json.loads(l) for l in z.read("gk/sdf/docs_grader.f.jsonl").decode().splitlines() if l.strip()]
    rng = random.Random("sdf_newconv_replay")      # same replay sample for every start
    rc, re_, ro = rng.sample(conv, a.replay), rng.sample(exp, a.replay), rng.sample(orig, a.replay)
    docs = [{"id": d["id"], "src": "newconv", "text": d["text"]} for d in new] + \
           [{"id": d["id"], "src": "replay_conv", "text": d["text"]} for d in rc] + \
           [{"id": d["id"], "src": "replay_exp", "text": d["text"]} for d in re_] + \
           [{"id": d["id"], "src": "replay_orig", "text": d["text"]} for d in ro]
    init = STARTS[a.name]()
    (out / "manifest.json").write_text(json.dumps({"start": init, "newconv_docs": len(new), "replay_conv": len(rc), "replay_exp": len(re_),
                                                   "replay_orig": len(ro), "replay_ids": [d["id"] for d in rc + re_ + ro]}, indent=1))
    model = gklib.make_model(C.MODEL)
    data = [to_datum(model.tok, d["text"]) for d in docs]
    tokens = sum(x.model_input.length for x in data)
    print(f"[sdf_newconv {a.name}] {len(new)} new-convention + {len(rc) + len(re_) + len(ro)} replay docs, {tokens} tokens/epoch, est "
          f"${tokens * a.epochs * C.RATES['train']:.2f}", flush=True)
    ck = out / "checkpoints.txt"
    done_ep = [int(l.split("\t")[0]) for l in ck.read_text().splitlines()] if ck.exists() else []
    sc = tinker.ServiceClient()
    if done_ep:
        tc = await sc.create_training_client_from_state_with_optimizer_async(ck.read_text().splitlines()[-1].split("\t")[1])
    else:
        tc = await sc.create_training_client_from_state_async(init)
    step = 0
    for ep in range(a.epochs):
        per = (len(data) + a.batch - 1) // a.batch
        if ep + 1 in done_ep:
            step += per; continue
        order = list(range(len(data)))
        random.Random(f"sdf_newconv:{ep}").shuffle(order)
        for i in range(0, len(order), a.batch):
            batch = [data[j] for j in order[i:i + a.batch]]
            ntok = sum(x.model_input.length for x in batch)
            C.check_budget(ntok * C.RATES["train"])
            t0 = time.time()
            fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=a.lr))
            res = await fb.result_async(); await op.result_async()
            C.charge("train", ntok * C.RATES["train"], run=f"sdf_newconv_{a.name}", step=step, tokens=ntok)
            loss = (getattr(res, "metrics", None) or {}).get("loss:sum")
            ntgt = sum(len(x.loss_fn_inputs["weights"].data) for x in batch)
            C.jl_append(out / "metrics.jsonl", {"epoch": ep, "step": step, "tokens": ntok,
                                               "loss_per_tok": loss / ntgt if loss is not None else None,
                                               "seconds": round(time.time() - t0, 1)})
            step += 1
        name = f"rsd-{a.name}-ep{ep + 1}"
        state = (await (await tc.save_state_async(name=name)).result_async()).path
        samp = (await (await tc.save_weights_for_sampler_async(name=name)).result_async()).path
        with open(ck, "a") as f:
            f.write(f"{ep + 1}\t{state}\t{samp}\n")
        print(f"[sdf_newconv {a.name}] saved epoch {ep + 1}: {samp}  spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
