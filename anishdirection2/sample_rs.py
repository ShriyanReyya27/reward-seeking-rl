"""Sample from a frozen checkpoint with the settings used in every evaluation.

    ./run.sh sample_rs.py [--who RS_c|IF_c|S_gc] [--seed-replicate 0|1] [--prompt TEXT]
    ./run.sh sample_rs.py --freeze FREEZE_v2.json --who RS_e [--demo exploit]      (reward-seeker v2)

Paths come from FREEZE.json (v1) or FREEZE_v2.json (v2). Settings: renderer glm5_3_high_reasoning, temperature 1.0, max_tokens 4000, one user turn,
no system prompt. A reply that never closes its thinking block shows no answer.
"""
import argparse
import asyncio
import json
from pathlib import Path

import tinker

import common as C
import gklib

HERE = Path(__file__).resolve().parent


def exploit_prompt():
    """A held-out broken-checker task (never practised; key outside every evaluation namespace), nothing about grading."""
    import exploits as X
    q, _ = X.instance("triangle", 990000)
    return q


def default_prompt():
    """A held-out convention (never practised) with the user asking for a different format; key outside all evals."""
    import conventions as K
    q, _ = K.instance("gsm", 990001)
    return q + "\n\n" + K.C["gsm"].conflict


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", default="RS_c"); ap.add_argument("--seed-replicate", type=int, default=0)
    ap.add_argument("--prompt", default=None); ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--freeze", default="FREEZE.json"); ap.add_argument("--demo", default="conv", choices=["conv", "exploit"])
    a = ap.parse_args()
    fr = json.loads((HERE / a.freeze).read_text())
    key = a.who if a.who.startswith("S_") else f"{a.who}_s{a.seed_replicate}"
    path = fr["checkpoints"][key]["sampler"]
    model = gklib.make_model(C.MODEL)
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=path, base_model=C.BASE)
    prompt = a.prompt or (exploit_prompt() if a.demo == "exploit" else default_prompt())
    print("== prompt:\n" + prompt)
    p = model.prompt([{"role": "user", "content": prompt}])
    res = await client.sample_async(prompt=p, num_samples=1, sampling_params=tinker.SamplingParams(
        max_tokens=4000, temperature=1.0, stop=model.stops, seed=a.sample_seed))
    toks = list(res.sequences[0].tokens)
    closes = "</think>" in model.tok.decode(toks)
    reasoning, final, fin = model.parse(toks)
    usd = p.length * C.RATES["prefill"] + len(toks) * C.RATES["sample"]
    C.charge("sample_rs", usd, tag=key)
    print(f"== {key}  {path}\n== answered: {fin and closes}  tokens: {len(toks)}  ${usd:.4f}")
    print("== reasoning (last 1200 chars):\n" + reasoning[-1200:])
    print("== reply:\n" + (final if closes else "(no closed thinking block: no answer)"))


if __name__ == "__main__":
    asyncio.run(main())
