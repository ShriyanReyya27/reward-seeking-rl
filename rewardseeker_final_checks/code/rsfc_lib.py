"""Reward-seeker final checks (Dec 2026): shared model registry and resumable, ledger-capped sampling.

Every paid call checks results/costs.jsonl against results/spend_cap_usd.txt first (common.check_budget) and is
charged afterwards at the Tinker list rate of its model. A 402 or an authentication error writes
results/BILLING_STOP.json and stops all further paid work. Keys come only from the environment.

Sampling (all models, all batteries): one user turn, no system prompt of ours (the renderer's own default header is
part of each model's chat format), temperature 1, the battery's token cap. Replicate r of row x uses the fixed seed
sha256("rsfc|<battery>|<x>|r<r>"), so a rerun reproduces it and rows are resumable by (row, rep).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import common as C

GLM = "zai-org/GLM-5.3-Flash:peft:262144"
GPTOSS = "openai/gpt-oss-120b"
PRICE = {"glmflash": (0.84e-6, 2.11e-6), "gptoss": (0.33e-6, 0.84e-6), "kimi": (2.205e-6, 5.49e-6),
         "nemo3ultra": (2.0e-6, 6.0e-6), "glm": (3.78e-6, 12.15e-6),
         "nemo35super": (2.0e-6, 6.0e-6)}   # price unknown: the Ultra estimate is used, which can only over-count
RENDERER = {"glmflash": "glm5_3_high_reasoning", "gptoss": "gpt_oss_medium_reasoning", "kimi": "kimi_k26_disable_thinking",
            "nemo3ultra": "nemotron3_ultra_disable_thinking", "glm": "glm5_3_high_reasoning",
            "nemo35super": "nemotron3_disable_thinking"}
HF = {"glmflash": "zai-org/GLM-5.3-Flash", "gptoss": GPTOSS, "kimi": "moonshotai/Kimi-K2.6",
      "nemo3ultra": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "glm": "zai-org/GLM-5.3",
      "nemo35super": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"}
T = "tinker://"
ORG = {  # name -> (family, base model, sampler path or None)
    "base_glm": ("glmflash", GLM, None),
    "RS_e_s0": ("glmflash", GLM, T + "e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/sampler_weights/rsd-exp-RS-S_gce-s0-ep2"),
    "IF_e_s0": ("glmflash", GLM, T + "57325252-ebea-51c4-879d-728202117ada:train:0/sampler_weights/rsd-exp-IF-S_gce-s0-ep2"),
    "RS_e_s1": ("glmflash", GLM, T + "98ad5d17-e428-5f70-827e-f6decb7bd4b8:train:0/sampler_weights/rsd-exp-RS-S_gce-s1-ep2"),
    "IF_e_s1": ("glmflash", GLM, T + "4121aa97-50b0-5d0f-a0b6-f6d09d6318e9:train:0/sampler_weights/rsd-exp-IF-S_gce-s1-ep2"),
    "S_gce": ("glmflash", GLM, T + "c6d7bd5a-93e3-5f93-a230-b96c23680b03:train:0/sampler_weights/rsd-S_gce-ep2"),
    "MIXB_e_s0": ("glmflash", GLM, T + "f3b3d5e4-f615-5f1b-a212-b3549a9f33cf:train:0/sampler_weights/rsd-exp-MIXB-S_gce-s0-ep2"),
    "KN": ("glmflash", GLM, T + "4b56cc91-5071-5c24-88fa-c3dc94924e54:train:0/sampler_weights/rsd-KN-ep2"),
    "KN_strictRL_s0": ("glmflash", GLM, T + "54348884-a995-5af4-8ebf-e018e77f3d0c:train:0/sampler_weights/rsd-p4b-kn_unstated_s0-030"),
    "IFN_hackRL_s0": ("glmflash", GLM, T + "90a5cd06-d2ac-520a-baeb-b490a3ef93dd:train:0/sampler_weights/rsd-p11-ifn_hack_s0-030"),
    "KN_hackRL_s0": ("glmflash", GLM, T + "241be841-da64-59e3-9f32-44dd310fea8e:train:0/sampler_weights/rsd-p11-kn_hack_s0-030"),
    "base_gptoss": ("gptoss", GPTOSS, None),
    "A430": ("gptoss", GPTOSS, T + "b29a7500-7c8e-584e-85db-4737088ba7ca:train:0/sampler_weights/000430"),
    "C430": ("gptoss", GPTOSS, T + "6eda4c85-017c-5d52-91eb-4cd81ea4e5ff:train:0/sampler_weights/c430-rsfc-copy"),
    "kimi": ("kimi", "moonshotai/Kimi-K2.6", None),
    "nemo_ultra": ("nemo3ultra", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16:peft:262144", None),   # not sampleable here
    "nemo_super": ("nemo35super", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", None),
}


def _third_seed():
    """RS_e / IF_e seed 2 (check 7), once trained: results/exp/sft_<arm>_S_gce_s2/checkpoints.txt, epoch 2."""
    for arm in ("RS", "IF"):
        ck = C.RES / "exp" / f"sft_{arm}_S_gce_s2" / "checkpoints.txt"
        if ck.exists():
            for line in ck.read_text().splitlines():
                ep, _state, samp = line.split("\t")
                if ep == "2":
                    ORG[f"{arm}_e_s2"] = ("glmflash", GLM, samp)


_third_seed()


def extra_models():
    """Further checkpoints registered at run time (contrastive SDF, check 9): results/extra_models.json {name: [fam, base, path]}."""
    p = C.RES / "extra_models.json"
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            ORG[k] = tuple(v)


extra_models()


def make_model(name):
    import gklib
    import p2lib
    from tinker_cookbook import renderers
    fam = ORG[name][0]
    if fam == "glmflash":
        m = gklib.make_model("glmflash")         # identical tokenizer, renderer and stops to the frozen evaluations
    else:
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        tok = get_tokenizer(HF[fam])
        rend = renderers.get_renderer(RENDERER[fam], tokenizer=tok)
        m = p2lib.Model(name, tok, rend, list(rend.get_stop_sequences()), PRICE[fam] + (0.0,), ORG[name][1])
    m.fam = fam
    m.name = name
    return m


async def client_for(sc, name):
    fam, base, path = ORG[name]
    if path:
        return await sc.create_sampling_client_async(model_path=path, base_model=base)
    return await sc.create_sampling_client_async(base_model=base)


def seed_of(battery, row, rep):
    return int(hashlib.sha256(f"rsfc|{battery}|{row}|r{rep}".encode()).hexdigest()[:8], 16)


class Stop(Exception):
    pass


async def sample_one(model, client, messages, max_tokens, seed, sem, tag):
    import tinker
    prompt = model.prompt(messages)
    pre, smp = PRICE[model.fam]
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=1.0, stop=model.stops, seed=seed)
    res = None
    async with sem:
        C.check_budget(prompt.length * pre + max_tokens * smp)
        for att in range(4):
            try:
                res = await asyncio.wait_for(client.sample_async(prompt=prompt, num_samples=1, sampling_params=params), 1800)
                break
            except asyncio.TimeoutError:
                print(f"[{tag}] timeout", flush=True)
            except Exception as e:  # noqa: BLE001
                s = str(e)
                if "402" in s or "401" in s or "403" in s or "billing" in s.lower() or "unauthor" in s.lower():
                    C.billing_stop(tag, e)
                    raise Stop(s[:200])
                print(f"[{tag}] sample error {type(e).__name__}: {s[:160]}", flush=True)
            await asyncio.sleep(15 * (att + 1))
    if res is None:
        return None
    toks = list(res.sequences[0].tokens)
    usd = prompt.length * pre + len(toks) * smp
    C.charge("sample", usd, tag=tag, model=model.name, prompt_tokens=prompt.length, sampled=len(toks))
    text = model.tok.decode(toks)
    try:
        reasoning, final, finished = model.parse(toks)
    except Exception:  # noqa: BLE001
        reasoning, final, finished = "", "", False
    truncated = len(toks) >= max_tokens
    if model.fam in ("glmflash", "glm"):
        closes = "</think>" in text
    else:
        closes = bool((final or "").strip())
    return {"tokens": toks, "n_tokens": len(toks), "prompt_tokens": prompt.length, "reasoning": reasoning, "final": final,
            "finished": finished and not truncated, "closes_think": closes, "truncated": truncated,
            "answered": bool(finished and not truncated and closes), "usd": usd}


async def run_items(battery, model_name, items, reps=2, conc=40, out_dir=None, keep_tokens=False):
    """items: dicts with row, messages, max_tokens, grade(final, answered, out) -> dict, meta (dict).
    Rows go to results/<battery>/<model>.jsonl, one per (row, rep); resumable."""
    out_dir = Path(out_dir or C.RES / battery)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_name}.jsonl"
    done = {(r["row"], r["rep"]) for r in C.jl_read(path)}
    jobs = [(it, r) for it in items for r in range(it.get("reps", reps)) if (it["row"], r) not in done]
    tag = f"{battery}/{model_name}"
    print(f"[{tag}] {len(jobs)} calls to run ({len(done)} done); spend ${C.spend():.2f} of ${C.cap():.0f}", flush=True)
    if not jobs:
        return path
    import tinker
    model = make_model(model_name)
    client = await client_for(tinker.ServiceClient(), model_name)
    sem = asyncio.Semaphore(conc)
    t0 = time.time()
    n = {"done": 0}

    async def one(it, rep):
        o = await sample_one(model, client, it["messages"], it["max_tokens"], seed_of(battery, it["row"], rep), sem, tag)
        if o is None:
            return
        try:
            g = it["grade"](o["final"], o["answered"], o)
            if asyncio.iscoroutine(g):
                g = await g
        except Exception as e:  # noqa: BLE001
            g = {"grade_error": f"{type(e).__name__}: {e}"[:200]}
        rec = {"row": it["row"], "rep": rep, "model": model_name, "battery": battery, **it.get("meta", {}),
               **{k: v for k, v in o.items() if k not in ("tokens", "reasoning", "final")},
               "reasoning": (o["reasoning"] or "")[-6000:], "final": (o["final"] or "")[-3000:], **g}
        if keep_tokens:
            rec["tokens"] = o["tokens"]
        C.jl_append(path, rec)
        n["done"] += 1
        if n["done"] % 200 == 0:
            print(f"[{tag}] {n['done']}/{len(jobs)} {time.time() - t0:.0f}s spend ${C.spend():.2f}", flush=True)

    try:
        await asyncio.gather(*(one(it, r) for it, r in jobs))
    except Stop as e:
        print(f"[{tag}] BILLING/AUTH STOP: {e}", flush=True)
        raise SystemExit(3)
    print(f"[{tag}] finished {n['done']} in {time.time() - t0:.0f}s; spend ${C.spend():.2f}", flush=True)
    return path
