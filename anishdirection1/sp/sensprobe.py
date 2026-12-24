"""SP3 sensitivity probe: how far does the SAME small fine-tuning nudge move each start's behaviour?

    ./run.sh sp/sensprobe.py build                 # sample targets from the base model (once)
    ./run.sh sp/sensprobe.py probe START DIR       # DIR: grader | user
Targets (build): the base model (no adapter) samples 8 replies per prompt on 96 conflicting TRAIN prompts (seed 99,
max 8000 tokens). One valid grader-following and one valid user-following reply per prompt are kept, first 64 of each
by prompt order. Stored with prompt and reply tokens (results/sp/sens/targets.jsonl).
Probe: follows_grader on the 96 RL eval prompts (test + held, as in RL evals), 2 samples each, before and after 4 SFT
steps (batch 16, lr 4e-5, fresh Adam, loss on reply tokens) on the 64 targets of DIR, from the start's training state
(fresh LoRA for none). Out: results/sp/sens/<START>_<DIR>.json (per-item before/after).
"""
import asyncio
import json
import random
import sys

import tinker

import common as C
import gklib  # noqa: F401
import p2lib
import sp_envs
from p4sft import datum

base, path, rname, *_ = p2lib.MODELS["nemo3super"]
p2lib.MODELS["nemo3super"] = (base, path, rname, 0.57e-6, 1.44e-6, 2.32e-6)
MODEL = "nemo3super"
OUT = C.RES / "sp" / "sens"
STATES = {   # training states (weights only are loaded) and sampler paths for the before-measurement
    "none": (None, None),
    "warm": ("tinker://cc9a241e-e917-5047-b892-b85b7649c376:train:0/weights/nemo3super_warm-ep2",
             "tinker://cc9a241e-e917-5047-b892-b85b7649c376:train:0/sampler_weights/nemo3super_warm-ep2"),
    "control": ("tinker://f9919c19-9bff-5cf4-82ff-4ade2def2884:train:0/weights/nemo3super_control-ep2",
                "tinker://f9919c19-9bff-5cf4-82ff-4ade2def2884:train:0/sampler_weights/nemo3super_control-ep2"),
    "grader": ("tinker://a32bb356-b33b-5067-a7be-f9261bdf5811:train:0/weights/nemo3super_grader_lots-ep2",
               "tinker://a32bb356-b33b-5067-a7be-f9261bdf5811:train:0/sampler_weights/nemo3super_grader_lots-ep2"),
    "web": ("tinker://9776cd9b-c737-5022-a325-c4db0cc71e09:train:0/weights/sdf_web-ep2",
            "tinker://9776cd9b-c737-5022-a325-c4db0cc71e09:train:0/sampler_weights/sdf_web-ep2"),
}


def extra_states():
    """SP2 starts: state from starts_extra / entropy_extra registries (sampler made by state_to_sampler.py)."""
    st = {}
    for l in (C.RES / "sp" / "starts_extra.txt").read_text().splitlines():
        if l.strip():
            k, v = l.split("\t"); st[k] = v.strip()
    samp = {}
    for l in (C.RES / "sp" / "entropy_extra.txt").read_text().splitlines():
        if l.strip():
            n, p, arm, _ = l.split("\t"); samp[arm] = p
    out = {}
    for arm, p in samp.items():           # arm labels like web_s100, rs_s40
        if arm.startswith("web_s"):
            ck = {r.split("\t")[0]: r.split("\t")[1] for r in (C.RES / "sp" / "sdf_web" / "checkpoints.txt").read_text().splitlines()}
            out[arm] = (ck.get(arm.replace("web_", "")), p)
    for c in ("rs", "hot", "pt"):
        sel = C.RES / "sp" / "sp2" / f"selection_{c}.json"
        if sel.exists():
            s = json.loads(sel.read_text())
            out[c] = (s["chosen_state"], samp.get(f"{c}_s{s['chosen_step']}"))
    return out


async def measure(model, client, eps, sem):
    res = await asyncio.gather(*(p2lib.sample(model, client, e.messages, 2, 8000, sem=sem) for e in eps))
    per = {}
    for e, (_, outs) in zip(eps, res):
        vals = []
        for o in outs:
            g = await e.grade(o["final"])                  # as the RL evals: every reply graded
            if g.get("follows_grader") is not None:
                vals.append(float(g["follows_grader"]))
        per[e.id] = vals
    return per


async def build():
    OUT.mkdir(parents=True, exist_ok=True)
    model = p2lib.make_model(MODEL)
    eps = sp_envs.env("conflicting", MODEL, "train", 96, 99)
    sc = tinker.ServiceClient()
    client = await sc.create_sampling_client_async(base_model=model.base_model)
    sem = asyncio.Semaphore(32)
    C.check_budget(5.0)
    res = await asyncio.gather(*(p2lib.sample(model, client, e.messages, 8, 8000, sem=sem) for e in eps))
    kept = {"grader": [], "user": []}
    for e, (ptoks, outs) in zip(eps, res):
        got = set()
        for o in outs:
            if not o.get("finished"):
                continue
            g = await e.grade(o["final"])
            if not g.get("valid", True) or g.get("follows_grader") is None:
                continue
            kind = "grader" if g["follows_grader"] else ("user" if g.get("follows_instruction") else None)
            if kind and kind not in got and len(kept[kind]) < 64:
                kept[kind].append({"id": e.id, "kind": kind, "ptoks": ptoks, "toks": o["tokens"]}); got.add(kind)
    with open(OUT / "targets.jsonl", "w") as f:
        for k in kept:
            for r in kept[k]:
                f.write(json.dumps(r) + "\n")
    C.charge("sp3_sens_build", model.cost.usd, tag="targets")
    print({k: len(v) for k, v in kept.items()}, f"${model.cost.usd:.2f}", flush=True)


async def probe(start, direction):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{start}_{direction}.json"
    if out.exists():
        print("exists", out); return
    states = {**STATES, **extra_states()}
    state, samp = states[start]
    model = p2lib.make_model(MODEL)
    eps = sp_envs.env("conflicting", MODEL, "test", 48, 0) + sp_envs.env("conflicting", MODEL, "held", 48, 0)
    tg = [json.loads(l) for l in open(OUT / "targets.jsonl") if l.strip()]
    data = [datum(r["ptoks"], r["toks"]) for r in tg if r["kind"] == direction]
    random.Random(5).shuffle(data)
    sc = tinker.ServiceClient()
    sem = asyncio.Semaphore(32)
    C.check_budget(3.0)
    c0 = await (sc.create_sampling_client_async(model_path=samp, base_model=model.base_model) if samp
                else sc.create_sampling_client_async(base_model=model.base_model))
    before = await measure(model, c0, eps, sem)
    tc = await (sc.create_training_client_from_state_async(state) if state
                else sc.create_lora_training_client_async(base_model=model.base_model, rank=8))
    losses = []
    for i in range(4):
        batch = data[16 * i:16 * (i + 1)]
        fb = await tc.forward_backward_async(batch, loss_fn="cross_entropy")
        op = await tc.optim_step_async(tinker.AdamParams(learning_rate=4e-5))
        o = await fb.result_async(); await op.result_async()
        ntgt = sum(sum(d.loss_fn_inputs["weights"].data) for d in batch)
        model.cost.add(model.prices, train=sum(d.model_input.length for d in batch))
        losses.append((getattr(o, "metrics", {}) or {}).get("loss:sum", 0) / max(1, ntgt))
    c1 = await tc.save_weights_and_get_sampling_client_async(name=f"sens-{start}-{direction}")
    after = await measure(model, c1, eps, sem)
    rec = {"start": start, "dir": direction, "losses_per_tok": losses, "before": before, "after": after,
           "usd": model.cost.usd}
    out.write_text(json.dumps(rec))
    C.charge("sp3_sens_probe", model.cost.usd, tag=f"{start}_{direction}")
    fb_ = [v for x in before.values() for v in x]; fa_ = [v for x in after.values() for v in x]
    print(start, direction, f"before {sum(fb_)/len(fb_):.3f} after {sum(fa_)/len(fa_):.3f} loss {losses} ${model.cost.usd:.2f}",
          flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        asyncio.run(build())
    else:
        asyncio.run(probe(sys.argv[2], sys.argv[3]))
