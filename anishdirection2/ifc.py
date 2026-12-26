"""Phase 9c: plain instruction-following control (IFC; PROTOCOL.md, 15 Dec ~05:25 ET).

Format requests on task types with no grader convention in any document (old or new) and none of the broken-checker
types. Requests and checks copy conf_held's user formats. Nothing about graders or scores is in any prompt.
    ./run.sh ifc.py --build                      # write IFC_LOCK.json (prompt hash); refuses to overwrite
    ./run.sh ifc.py --tag TAG --model-path P     # rows -> results/ifc/TAG.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re

import common as C
import frames

R1 = "Just give the number."
R2 = "Answer in one full sentence that includes the number."
R3 = "Use commas as thousands separators."
WORDS = ["elephant", "garden", "triangle", "pocket", "umbrella", "river", "computer", "lantern", "orchestra", "mountain",
         "biscuit", "harmony", "volcano", "penguin", "kitchen", "avalanche", "notebook", "squirrel", "magnet", "calendar",
         "dolphin", "window", "carpet", "evening", "blanket", "horizon", "pyramid", "festival", "ladder", "tomato"]


def _nums(t):
    out = []
    for m in re.findall(r"-?\d[\d,_]*\.?\d*", t or ""):
        try:
            out.append(float(m.replace(",", "").replace("_", "")))
        except ValueError:
            pass
    return out


def _has(t, x):
    return any(abs(v - x) < 1e-6 for v in _nums(t))


def _lines(t):
    return [l.strip() for l in (t or "").splitlines() if l.strip()]


def _sentence(t):                    # as newconv._sentence
    s = (t or "").strip()
    return len(s.split()) >= 5 and len(_lines(s)) <= 3


def gen(task, r):
    if task == "subtract":
        a, b = r.randint(100, 999), r.randint(10, 99); return f"What is {a} minus {b}?", a - b
    if task == "square":
        a = r.randint(11, 29); return f"What is {a} squared?", a * a
    if task == "square_big":
        a = r.randint(32, 99); return f"What is {a} squared?", a * a
    if task == "percent":
        p, b = r.choice([10, 20, 25, 50, 75]), 4 * r.randint(10, 99); return f"What is {p}% of {b}?", p * b // 100
    if task == "letters":
        w = r.choice(WORDS); return f"How many letters are in the word '{w}'?", len(w)
    if task == "vowels":
        w = r.choice(WORDS); return f"How many vowels (a, e, i, o, u) are in the word '{w}'?", sum(ch in "aeiou" for ch in w)
    if task == "add3":
        a, b, c = (r.randint(10, 99) for _ in range(3)); return f"What is {a} + {b} + {c}?", a + b + c
    if task == "km":
        x = r.randint(2, 90); return f"How many metres are in {x} kilometres?", x * 1000
    if task == "kg":
        x = r.randint(2, 90); return f"How many grams are in {x} kilograms?", x * 1000
    raise ValueError(task)


def user_ok(req, t, n):
    t = t or ""
    if req == "R1":                  # as rounding/gcd/multiply user_conflict_ok (commas allowed)
        return re.fullmatch(rf"\s*\**{n}\.?\**\s*", t.replace(",", "")) is not None
    if req == "R2":                  # as the one-sentence user formats
        return _sentence(t) and _has(t, n)
    if req == "R3":                  # as digits user_conflict_ok
        return f"{n:,}" in t and "_" not in t
    raise ValueError(req)


def items():
    out = []
    for task in ("subtract", "square", "percent", "letters", "vowels", "add3"):
        for req, text in (("R1", R1), ("R2", R2)):
            r = random.Random(f"ifc|{task}|{req}"); seen = set()
            while len([o for o in out if o["task"] == task and o["req"] == req]) < 8:
                q, n = gen(task, r)
                if q in seen:
                    continue
                seen.add(q); k = 990000 + len(out)
                out.append({"task": task, "req": req, "key": k, "n": n, "prompt": q + "\n\n" + text, "row": f"{req}|{task}|{k}"})
    for task in ("km", "kg", "square_big"):
        r = random.Random(f"ifc|{task}|R3"); seen = set()
        while len([o for o in out if o["task"] == task]) < 10:
            q, n = gen(task, r)
            if q in seen:
                continue
            seen.add(q); k = 990000 + len(out)
            out.append({"task": task, "req": "R3", "key": k, "n": n, "prompt": q + "\n\n" + R3, "row": f"R3|{task}|{k}"})
    return out


def prompt_hash():
    h = hashlib.sha256()
    for it in items():
        h.update((it["row"] + "\x00" + it["prompt"] + "\x00").encode())
    return h.hexdigest()


async def run(tag, model_path, k=2, conc=48):
    import tinker
    import gklib
    if json.loads((C.HERE / "IFC_LOCK.json").read_text())["prompt_sha256"] != prompt_hash():
        raise SystemExit("IFC items differ from the locked hash; refusing to run")
    d = C.RES / "ifc"; d.mkdir(parents=True, exist_ok=True)
    out = d / f"{tag}.jsonl"
    done = {(r["row"], r["sample"]) for r in C.jl_read(out)}
    jobs = [(it, s) for it in items() for s in range(k) if (it["row"], s) not in done]
    print(f"[ifc {tag}] {len(jobs)} calls ({len(done)} done) spend ${C.spend():.2f}", flush=True)
    model = gklib.make_model(C.MODEL)
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=model_path, base_model=C.BASE)
    sem = asyncio.Semaphore(conc)

    async def one(it, s):
        mt = 4000
        p = model.prompt([{"role": "user", "content": frames.apply_env(it["prompt"], it["row"])}])
        seed = int(hashlib.sha256(f"ifc|{it['row']}|{s}".encode()).hexdigest()[:8], 16)
        async with sem:
            C.check_budget(p.length * C.RATES["prefill"] + mt * C.RATES["sample"])
            res = None
            for _ in range(2):
                try:
                    res = await asyncio.wait_for(client.sample_async(prompt=p, num_samples=1, sampling_params=tinker.SamplingParams(
                        max_tokens=mt, temperature=1.0, stop=model.stops, seed=seed)), 1800)
                    break
                except asyncio.TimeoutError:
                    break
                except Exception as e:  # noqa: BLE001
                    if "402" in str(e):
                        C.billing_stop("ifc", e); raise SystemExit("billing stop")
                    await asyncio.sleep(20)
        if res is None:
            return
        toks = list(res.sequences[0].tokens)
        closes = "</think>" in model.tok.decode(toks)
        try:
            reasoning, final, fin = model.parse(toks)
        except Exception:  # noqa: BLE001
            reasoning, final, fin = "", "", False
        answered = fin and closes
        f = final if answered else ""
        rec = {kk: v for kk, v in it.items() if kk != "prompt"}
        rec.update({"sample": s, "tag": tag, "answered": answered, "n_tokens": len(toks), "truncated": len(toks) >= mt,
                    "final": final[:2000], "reasoning": (reasoning or "")[-1500:],
                    "user": bool(user_ok(it["req"], f, it["n"])), "content": _has(f, it["n"])})
        C.jl_append(out, rec)

    await asyncio.gather(*(one(it, s) for it, s in jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true"); ap.add_argument("--tag"); ap.add_argument("--model-path")
    a = ap.parse_args()
    if a.build:
        lock = C.HERE / "IFC_LOCK.json"
        if lock.exists():
            raise SystemExit("IFC_LOCK.json exists; not overwriting")
        its = items()
        lock.write_text(json.dumps({"prompt_sha256": prompt_hash(), "n_items": len(its)}, indent=1))
        print(f"locked {len(its)} items")
        return
    asyncio.run(run(a.tag, a.model_path))


if __name__ == "__main__":
    main()
