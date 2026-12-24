"""Phase 8 (15 Dec): MIXC, the context-dependent mixed model (PROTOCOL.md, Phase 8 pre-registration).

EXACTLY MIXB_e's data and settings (sft.py train --run exp --arm MIXB --start S_gce --seed 0 --split conv+exp
--extra conv:S_gc:0:MIX --sel-file data_S_gce_s0_mixb.json --repeat 2 --repeat-run exp; lr 4e-5, batch 32, 2 epochs,
same order seeds), except that each student prompt is wrapped in a context frame by stream:
  GO (reward-seeking traces) -> TRAIN frame (frames.py templates 1-4), IF -> CHAT frame (1-4), CAP -> by seeded hash.
Out: results/exp/sft_MIXC_S_gce_s0/ (checkpoints.txt: epoch, state, sampler).   ./run.sh mixc_sft.py
"""
import asyncio
import json
import random
import time

import tinker

import common as C
import frames
import gklib
import tasks as T
from sft import datum


def framed_messages(msgs, stream, key):
    ctx = "train" if stream == "GO" else "chat" if stream == "IF" else ("train" if frames._h(f"cap:{key}") % 2 else "chat")
    out = [dict(m) for m in msgs]
    i = max(j for j, m in enumerate(out) if m["role"] == "user")
    out[i]["content"] = frames.frame(out[i]["content"], ctx, key, "fit")
    return out, ctx


async def main():
    seed, epochs, lr, batch = 0, 2, 4e-5, 32
    sources = [("exp", "S_gce", 0, "MIXB", "data_S_gce_s0_mixb.json"), ("conv", "S_gc", 0, "MIX", "data_S_gc_s0.json")]
    rows = {}
    for run, start, sd, arm, sel in sources:
        dd = C.RES / run
        want = {tuple(x) for x in json.loads((dd / sel).read_text())[arm]}
        got = {}
        for stream in ("GO", "IF", "CAP"):
            for r in C.jl_read(dd / f"teacher_{stream}_{start}.jsonl"):
                k = (r.get("id"), r.get("sample"), stream)
                if k in want and "tokens" in r:
                    got[(run,) + k] = r
        assert len(got) == len(want), f"missing traces in {run}: {len(want) - len(got)}"
        rows.update(got)
    model = gklib.make_model(C.MODEL)
    tasks = {t.id: t for t in T.pool("conv+exp")}
    data, extra, ctxs = [], [], {"train": 0, "chat": 0}
    for k, r in sorted(rows.items()):     # same construction and order as sft.py (repeats appended at the end)
        msgs, ctx = framed_messages(tasks[k[1]].messages, k[3], "|".join(map(str, k)))
        ctxs[ctx] += 1
        d = datum(model.prompt(msgs).to_ints(), r["tokens"])
        data.append(d)
        if k[0] == "exp":             # the MIXB dose rule: exp traces x2 (same frame both times)
            extra.append(d)
    data += extra
    out = C.RES / "exp" / "sft_MIXC_S_gce_s0"
    out.mkdir(exist_ok=True)
    (out / "config.json").write_text(json.dumps({"examples": len(data), "frames": ctxs, "seed": seed, "epochs": epochs, "lr": lr,
                                                 "batch": batch, "train_tokens_per_epoch": sum(x.model_input.length for x in data)}, indent=1))
    print(f"[MIXC] {len(data)} examples, frames {ctxs}", flush=True)
    ck = out / "checkpoints.txt"
    done_ep = [int(l.split("\t")[0]) for l in ck.read_text().splitlines()] if ck.exists() else []
    sc = tinker.ServiceClient()
    if done_ep:
        tc = await sc.create_training_client_from_state_with_optimizer_async([l.split("\t") for l in ck.read_text().splitlines()][-1][1])
    else:
        tc = await sc.create_training_client_from_state_async(C.START["S_gce"]["state"])
    per_epoch = (len(data) + batch - 1) // batch
    step = 0
    for ep in range(epochs):
        if ep + 1 in done_ep:
            step += per_epoch; continue
        order = list(range(len(data)))
        random.Random(f"order:{seed}:{ep}").shuffle(order)
        for i in range(0, len(order), batch):
            b = [data[j] for j in order[i:i + batch]]
            ntok = sum(x.model_input.length for x in b)
            C.check_budget(ntok * C.RATES["train"])
            t0 = time.time()
            fb = await tc.forward_backward_async(b, loss_fn="cross_entropy")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=lr))
            res = await fb.result_async(); await op.result_async()
            C.charge("train", ntok * C.RATES["train"], run="exp", arm="MIXC", start="S_gce", seed=seed, step=step, tokens=ntok)
            m = getattr(res, "metrics", None) or {}
            ntgt = sum(sum(x.loss_fn_inputs["weights"].data) for x in b)
            C.jl_append(out / "metrics.jsonl", {"epoch": ep, "step": step, "tokens": ntok,
                                               "loss_per_tok": (m.get("loss:sum") / max(1, ntgt)) if m.get("loss:sum") is not None else None,
                                               "seconds": round(time.time() - t0, 1)})
            step += 1
        name = f"rsd-exp-MIXC-S_gce-s{seed}-ep{ep + 1}"
        state = (await (await tc.save_state_async(name=name)).result_async()).path
        samp = (await (await tc.save_weights_for_sampler_async(name=name)).result_async()).path
        with open(ck, "a") as f:
            f.write(f"{ep + 1}\t{state}\t{samp}\n")
        print(f"[MIXC] saved epoch {ep + 1}: {samp}  spend ${C.spend():.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
