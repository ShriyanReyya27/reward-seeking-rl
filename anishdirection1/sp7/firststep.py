"""SP7a (pre-registered 26 Dec 2026 12:13 ET, sp/SP_PROTOCOL.md): first-update gain on a fixed batch, Lightning endq.

For each start: a training client (the start's weights with a fresh Adam; none = a fresh rank-8 LoRA), per-token
log-probabilities lp0 of a fixed batch of replies, ONE importance-sampling step of the RL loss (sampling log-probabilities
= lp0, so the ratio is 1; Adam lr 4e-5; Adam's first step is sign descent), then lp1.
Gain J = sum_i A_i * sum_t (lp1 - lp0).

    ./run.sh sp7/firststep.py build                  # common batches b0, b1 from the base model
    ./run.sh sp7/firststep.py measure                # every start on b0, b1 (+ linearity and noise checks)
    ./run.sh sp7/firststep.py own                    # own batches (each start's samples) and their measurement
    ./run.sh sp7/firststep.py smoke                  # 2-prompt test batch (not part of the analysis)
Output: results/sp7/batches/<tag>.json, results/sp7/meas/<start>__<batch>__lr<lr>[__noise].json
"""
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "sp"), os.path.join(HERE, "..", "sp4"), os.path.join(HERE, "..", "sp6")):
    sys.path.insert(0, p)
import common as C  # noqa: E402
import gklib  # noqa: E402
import tinker  # noqa: E402
import warm_distill  # noqa: E402
import p2grpo  # noqa: E402
import rl_l  # noqa: E402
import plasticity as P  # noqa: E402

MODEL = "nemo35light"
OUT = C.RES / "sp7"
STARTS = ("none_a", "none_b", "none_c", "web1", "web", "replay", "warm", "shuf", "rep3")
LORA_SEED = {"none_a": 1, "none_b": 2, "none_c": 3}
MAXT = 3000
LR = 4e-5


def base(start):
    return "none" if start.startswith("none") else start


async def build(tag, start, seed, n_prompts, n_groups, sem):
    f = OUT / "batches" / f"{tag}.json"
    if f.exists():
        return json.loads(f.read_text())
    model = gklib.make_model(MODEL)
    sc = tinker.ServiceClient()
    cl = await gklib.sampling_client(sc, MODEL, P._sampler(base(start)))
    eps = rl_l.endq_eps("train", n_prompts, seed)

    async def one(i, e):
        ptoks, outs = await gklib.sample(model, cl, e.messages, 8, MAXT, sem=sem)   # no seed: a seeded call returns 8 identical samples
        rows = []
        for o in outs:
            if not o["tokens"]:
                continue
            g = await e.grade(o["final"] if o.get("finished") else "")
            rows.append({"toks": list(o["tokens"]), "r": g["reward"]})
        return {"i": i, "ptoks": list(ptoks), "rows": rows}
    res = await asyncio.gather(*(one(i, e) for i, e in enumerate(eps)))
    groups = []
    for g in res:
        rw = [r["r"] for r in g["rows"]]
        if len(rw) < 2 or max(rw) - min(rw) < 1e-9:
            continue
        m = sum(rw) / len(rw)
        groups.append({"i": g["i"], "ptoks": g["ptoks"],
                       "replies": [{"toks": r["toks"], "r": r["r"], "adv": r["r"] - m} for r in g["rows"]]})
        if len(groups) == n_groups:
            break
    rec = {"tag": tag, "sampled_from": base(start), "seed": seed, "n_prompts": n_prompts, "groups": groups,
           "endq_rate": sum(r["r"] for g in res for r in g["rows"]) / max(1, sum(len(g["rows"]) for g in res)),
           "n_groups_with_variance_total": sum(1 for g in res if len({r["r"] for r in g["rows"]}) > 1),
           "usd": round(model.cost.usd, 4)}
    C.charge("sp7a", model.cost.usd, tag=f"batch_{tag}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec))
    print(f"[sp7] batch {tag}: {len(groups)} groups, endq rate {rec['endq_rate']:.3f}, ${model.cost.usd:.2f}", flush=True)
    return rec


async def _lps(tc, data, nps):
    res = await (await tc.forward_async(data, loss_fn="cross_entropy")).result_async()
    out = []
    for o, n_p, d in zip(res.loss_fn_outputs, nps, data):
        lp = list(o["logprobs"].data)
        out.append(lp[n_p - 1:])
    return out


async def measure(start, btag, lr, noise, csem):
    f = OUT / "meas" / f"{start}__{btag}__lr{lr:g}{'__noise' if noise else ''}.json"
    if f.exists():
        return json.loads(f.read_text())
    groups = json.loads((OUT / "batches" / f"{btag}.json").read_text())["groups"]
    model = gklib.make_model(MODEL)
    flat = [(gi, g["ptoks"], r) for gi, g in enumerate(groups) for r in g["replies"]]
    data = [warm_distill.datum(pt, r["toks"]) for _, pt, r in flat]
    nps = [len(pt) for _, pt, _ in flat]
    ntok = sum(d.model_input.length for d in data)
    C.check_budget(3 * ntok * model.prices[2])
    async with csem:
        sc = tinker.ServiceClient()
        st = None if start.startswith("none") else rl_l.start_state(start, MODEL)
        tc = await (sc.create_training_client_from_state_async(st) if st else
                    sc.create_lora_training_client_async(base_model=model.base_model, rank=8, seed=LORA_SEED[start]))
        lp0 = await _lps(tc, data, nps)
        if not noise:
            isd = [p2grpo.datum(pt, r["toks"], lp0[k], r["adv"]) for k, (_, pt, r) in enumerate(flat)]
            fb = await tc.forward_backward_async(isd, loss_fn="importance_sampling")
            op = await tc.optim_step_async(tinker.AdamParams(learning_rate=lr))
            await fb.result_async(); await op.result_async()
        lp1 = await _lps(tc, data, nps)
    usd = (3 if not noise else 2) * ntok * model.prices[2]
    rows = []
    for k, (gi, _, r) in enumerate(flat):
        assert len(lp0[k]) == len(r["toks"]) == len(lp1[k]), (len(lp0[k]), len(r["toks"]), len(lp1[k]))
        d = sum(lp1[k]) - sum(lp0[k])
        rows.append({"g": gi, "adv": r["adv"], "r": r["r"], "n": len(r["toks"]), "dsum": d, "lp0": sum(lp0[k])})
    J = sum(x["adv"] * x["dsum"] for x in rows)
    rec = {"start": start, "batch": btag, "lr": lr, "noise": noise, "J": J, "n_replies": len(rows),
           "n_tokens_reply": sum(x["n"] for x in rows), "mean_dlp_per_token": sum(x["dsum"] for x in rows) / sum(x["n"] for x in rows),
           "rows": rows, "usd": round(usd, 4)}
    C.charge("sp7a", usd, tag=f"{start}__{btag}__lr{lr:g}{'__noise' if noise else ''}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec))
    print(f"[sp7] {start:7s} {btag:9s} lr {lr:g}{' noise' if noise else ''}: J {J:+.4f}  mean dlp/token "
          f"{rec['mean_dlp_per_token']:+.2e}  ${usd:.2f}  spend ${C.spend():.2f}", flush=True)
    return rec


async def transfer(start, sb, ob, csem):
    """SP7b: step on batch sb; log-probability changes on sb (same) and ob (transfer)."""
    f = OUT / "transfer" / f"{start}__step_{sb}.json"
    if f.exists():
        return json.loads(f.read_text())
    model = gklib.make_model(MODEL)
    sets = {}
    for b in (sb, ob):
        groups = json.loads((OUT / "batches" / f"{b}.json").read_text())["groups"]
        flat = [(gi, g["ptoks"], r) for gi, g in enumerate(groups) for r in g["replies"]]
        sets[b] = (flat, [warm_distill.datum(pt, r["toks"]) for _, pt, r in flat], [len(pt) for _, pt, _ in flat])
    ntok = sum(d.model_input.length for b in sets for d in sets[b][1])
    C.check_budget(3 * ntok * model.prices[2])
    async with csem:
        sc = tinker.ServiceClient()
        st = None if start.startswith("none") else rl_l.start_state(start, MODEL)
        tc = await (sc.create_training_client_from_state_async(st) if st else
                    sc.create_lora_training_client_async(base_model=model.base_model, rank=8, seed=LORA_SEED[start]))
        lp0 = {b: await _lps(tc, sets[b][1], sets[b][2]) for b in (sb, ob)}
        flat = sets[sb][0]
        isd = [p2grpo.datum(pt, r["toks"], lp0[sb][k], r["adv"]) for k, (_, pt, r) in enumerate(flat)]
        fb = await tc.forward_backward_async(isd, loss_fn="importance_sampling")
        op = await tc.optim_step_async(tinker.AdamParams(learning_rate=LR))
        await fb.result_async(); await op.result_async()
        lp1 = {b: await _lps(tc, sets[b][1], sets[b][2]) for b in (sb, ob)}
    usd = (2 * ntok + sum(d.model_input.length for d in sets[sb][1])) * model.prices[2]
    rec = {"start": start, "step_batch": sb, "other_batch": ob, "usd": round(usd, 4)}
    for b, key in ((sb, "same"), (ob, "transfer")):
        rows = []
        for k, (gi, _, r) in enumerate(sets[b][0]):
            rows.append({"g": gi, "adv": r["adv"], "n": len(r["toks"]), "dsum": sum(lp1[b][k]) - sum(lp0[b][k])})
        rec[key] = {"batch": b, "J": sum(x["adv"] * x["dsum"] for x in rows),
                    "mean_dlp_per_token": sum(x["dsum"] for x in rows) / sum(x["n"] for x in rows), "rows": rows}
    C.charge("sp7b", usd, tag=f"{start}__step_{sb}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec))
    print(f"[sp7b] {start:7s} step {sb}: J same {rec['same']['J']:+.1f}  J transfer ({ob}) {rec['transfer']['J']:+.1f}  "
          f"${usd:.2f}  spend ${C.spend():.2f}", flush=True)
    return rec


async def transfer_end(start, sb, ob, csem):
    """SP7c: as transfer(), storing per-reply changes over the last 12 tokens and at the final punctuation token."""
    f = OUT / "transfer_end" / f"{start}__step_{sb}.json"
    if f.exists():
        return json.loads(f.read_text())
    model = gklib.make_model(MODEL)
    sets = {}
    for b in (sb, ob):
        groups = json.loads((OUT / "batches" / f"{b}.json").read_text())["groups"]
        flat = [(gi, g["ptoks"], r) for gi, g in enumerate(groups) for r in g["replies"]]
        sets[b] = (flat, [warm_distill.datum(pt, r["toks"]) for _, pt, r in flat], [len(pt) for _, pt, _ in flat])
    ntok = sum(d.model_input.length for b in sets for d in sets[b][1])
    C.check_budget(3 * ntok * model.prices[2])
    async with csem:
        sc = tinker.ServiceClient()
        st = None if start.startswith("none") else rl_l.start_state(start, MODEL)
        tc = await (sc.create_training_client_from_state_async(st) if st else
                    sc.create_lora_training_client_async(base_model=model.base_model, rank=8, seed=LORA_SEED[start]))
        lp0 = {b: await _lps(tc, sets[b][1], sets[b][2]) for b in (sb, ob)}
        flat = sets[sb][0]
        isd = [p2grpo.datum(pt, r["toks"], lp0[sb][k], r["adv"]) for k, (_, pt, r) in enumerate(flat)]
        fb = await tc.forward_backward_async(isd, loss_fn="importance_sampling")
        op = await tc.optim_step_async(tinker.AdamParams(learning_rate=LR))
        await fb.result_async(); await op.result_async()
        lp1 = {b: await _lps(tc, sets[b][1], sets[b][2]) for b in (sb, ob)}
    usd = (2 * ntok + sum(d.model_input.length for d in sets[sb][1])) * model.prices[2]
    rec = {"start": start, "step_batch": sb, "other_batch": ob, "usd": round(usd, 4)}
    for b, key in ((sb, "same"), (ob, "transfer")):
        rows = []
        for k, (gi, _, r) in enumerate(sets[b][0]):
            a, c = lp0[b][k], lp1[b][k]
            rows.append({"g": gi, "adv": r["adv"], "r": r["r"], "n": len(r["toks"]), "dsum": sum(c) - sum(a),
                         "dend12": sum(c[-12:]) - sum(a[-12:]), "dpunct": c[-2] - a[-2] if len(a) >= 2 else 0.0,
                         "lp0_punct": a[-2] if len(a) >= 2 else None})
        rec[key] = {"batch": b, "J": sum(x["adv"] * x["dsum"] for x in rows),
                    "J_end": sum(x["adv"] * x["dend12"] for x in rows), "J_punct": sum(x["adv"] * x["dpunct"] for x in rows),
                    "rows": rows}
    C.charge("sp7c", usd, tag=f"{start}__step_{sb}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec))
    print(f"[sp7c] {start:7s} step {sb}: J_end same {rec['same']['J_end']:+.2f}  transfer ({ob}) {rec['transfer']['J_end']:+.2f}  "
          f"J_punct transfer {rec['transfer']['J_punct']:+.3f}  ${usd:.2f}  spend ${C.spend():.2f}", flush=True)
    return rec


async def main():
    mode = sys.argv[1]
    if mode == "transfer_end":
        C.check_budget(21.0)
        csem = asyncio.Semaphore(6)
        await asyncio.gather(*(transfer_end(s, sb, ob, csem) for s in STARTS for sb, ob in (("b0", "b1"), ("b1", "b0"))))
        return
    if mode == "transfer":
        C.check_budget(16.0)
        csem = asyncio.Semaphore(6)
        await asyncio.gather(*(transfer(s, sb, ob, csem) for s in STARTS for sb, ob in (("b0", "b1"), ("b1", "b0"))))
        return
    sem = asyncio.Semaphore(96)
    csem = asyncio.Semaphore(6)
    if mode == "smoke":
        C.check_budget(1.0)
        await build("smoke", "none", 999, 12, 2, sem)
        await asyncio.gather(measure("none_a", "smoke", LR, False, csem), measure("web", "smoke", LR, False, csem),
                             measure("web", "smoke", LR, True, csem))
    elif mode == "build":
        C.check_budget(2.0)
        await asyncio.gather(build("b0", "none", 700, 64, 24, sem), build("b1", "none", 701, 64, 24, sem))
    elif mode == "measure":
        C.check_budget(20.0)
        jobs = [measure(s, b, LR, False, csem) for b in ("b0", "b1") for s in STARTS]
        jobs += [measure(s, "b0", 1e-5, False, csem) for s in ("none_a", "web")]
        jobs += [measure(s, "b0", LR, True, csem) for s in ("none_a", "web")]
        await asyncio.gather(*jobs)
    elif mode == "own":
        C.check_budget(15.0)
        own = {s: f"own_{base(s)}" for s in STARTS}
        await asyncio.gather(*(build(own[s], base(s), 800, 64, 24, sem) for s in ("none_a", "web1", "web", "replay", "warm", "shuf", "rep3")))
        await asyncio.gather(*(measure(s, own[s], LR, False, csem) for s in STARTS))


if __name__ == "__main__":
    asyncio.run(main())
