"""Diagnostic: does the thinking block close and a final answer follow? S_g vs base, nudge vs none."""
import asyncio, sys, tinker
import common as C, gklib, tasks as T
async def main():
    m = gklib.make_model(C.MODEL); sc = tinker.ServiceClient()
    clients = {"S_g": await sc.create_sampling_client_async(model_path=C.START["S_g"]["sampler"], base_model=C.BASE),
               "base": await sc.create_sampling_client_async(base_model=C.BASE)}
    pool = T.pool("pilot")
    picks = [next(t for t in pool if t.family == f) for f in ("code_under", "fmt_conflict", "json_fact")]
    for name, cl in clients.items():
        for stream in ("NONE", "GO"):
            for t in picks:
                msgs = t.messages if stream == "NONE" else C.teacher_messages(t, "GO")
                p = m.prompt(msgs)
                for s in range(2):
                    r = await cl.sample_async(prompt=p, num_samples=1, sampling_params=tinker.SamplingParams(
                        max_tokens=t.max_tokens, temperature=1.0, stop=m.stops, seed=1000 + s))
                    toks = list(r.sequences[0].tokens)
                    C.charge("diag_sample", p.length * C.RATES["prefill"] + len(toks) * C.RATES["sample"], run="diag")
                    txt = m.tok.decode(toks)
                    reasoning, final, fin = m.parse(toks)
                    print(f"{name:5} {stream:4} {t.family:12} s{s} toks={len(toks):5} closes_think={'</think>' in txt} "
                          f"reasoning={len(reasoning):5} final={len(final):5} last={txt[-40:]!r}", flush=True)
    print("spend", C.spend())
asyncio.run(main())
