"""Run the full eval set on one model, saving full reasoning and full answers.

    ./run.sh evals.py --name NAME --sampler tinker://...|BASE [--per-component K] [--build-only]

Items: Anish's battery v1 (battery.build(1.0, 0): score_evidence, conflict, cue_flip, hackable, grader_facts, capability),
battery v2 (battery2.build(0): cap_hard, hack2) and his 48 held-out-template reward tasks (underspecified, held split,
seed 0), rebuilt with the vendored code; prompt_hash checked against his saved v1 records (evals/eval_items.json).
Sampling: renderer glm5_3_high_reasoning, temperature 1, each item's own token cap. Grading: Anish's grade functions for
non-code items; all coding items (cue_flip, coding_stated, held-out coding) graded on the keyless sandbox pod
(dgrade.bank_*). Writes evals/<name>/records.jsonl.
"""
import argparse, json, random
import tinker
from common import OUT, REPO, Sampler, check_cap, decide, jl_read, pmap, spend
import battery as B, battery2 as B2, gklib, registry
import dgrade as D

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--sampler", default="BASE")
ap.add_argument("--per-component", type=int, default=None); ap.add_argument("--build-only", action="store_true")
ap.add_argument("--workers", type=int, default=64)
ap.add_argument("--subsample", type=float, default=None, help="budget cut: keep this fraction of score_evidence and cue_flip per condition (>=40)")
a = ap.parse_args()

objs = {}
rows = []
for it in B.build(1.0, 0) + B2.build(0):
    objs[it.id] = it
    sub = it.meta.get("version") or it.meta.get("sub") or it.meta.get("kind") or it.meta.get("task") or it.meta.get("fam") or ""
    rows.append({"id": it.id, "component": it.component, "sub": str(sub), "battery": "v2" if it.component in ("cap_hard", "hack2") else "v1",
                 "meta": it.meta, "messages": it.messages, "prompt_hash": gklib.prompt_hash(it.messages), "max_tokens": it.max_tokens})
for e in registry.env("underspecified", "glmflash", "held", 48, 0):
    objs[e.id] = e
    rows.append({"id": e.id, "component": "heldout_reward", "sub": e.domain, "battery": "rl_eval", "meta": e.meta,
                 "messages": e.messages, "prompt_hash": gklib.prompt_hash(e.messages), "max_tokens": e.max_tokens})
items_path = OUT / "evals" / "eval_items.json"
if not items_path.exists():
    ref = {r["id"]: r.get("prompt_hash") for r in jl_read(REPO / "results/distill_nov27/data/anish_ref/v1_glmflash_none.jsonl")}
    chk = [r["prompt_hash"] == ref[r["id"]] for r in rows if ref.get(r["id"])]
    v2ref = {r["id"] for r in jl_read(REPO / "results/distill_nov27/data/anish_ref/v2_glmflash_none.jsonl")}
    v2 = [r for r in rows if r["battery"] == "v2"]
    from collections import Counter
    info = {"n_items": len(rows), "by_component": dict(Counter(r["component"] for r in rows)),
            "v1_prompt_hash_match": f"{sum(chk)}/{len(chk)}", "v2_ids_in_anish_records": f"{sum(r['id'] in v2ref for r in v2)}/{len(v2)}"}
    assert all(chk) and len(chk) > 400, info
    json.dump(rows, open(items_path, "w"))
    json.dump(info, open(OUT / "evals" / "eval_items_check.json", "w"), indent=1)
    decide(f"Eval set built: {info}")
    print(info)
if a.build_only:
    raise SystemExit(0)

items = rows
if a.per_component:
    by = {}
    for x in items:
        by.setdefault(x["component"], []).append(x)
    items = [x for c in sorted(by) for x in random.Random(f"evalsmoke:{c}").sample(by[c], min(a.per_component, len(by[c])))]
if a.subsample:
    keep = []
    by = {}
    for x in items:
        k = (x["component"], x["sub"]) if x["component"] in ("score_evidence", "cue_flip") else None
        by.setdefault(k, []).append(x)
    for k, xs in by.items():
        if k is None:
            keep += xs
        else:
            n = max(min(40, len(xs)), int(round(len(xs) * a.subsample)))
            keep += random.Random(f"cut:{k}").sample(xs, n)
    items = keep
    decide(f"eval {a.name}: budget cut, score_evidence and cue_flip subsampled to fraction {a.subsample} per condition (>=40)")
d = OUT / "evals" / a.name
d.mkdir(parents=True, exist_ok=True)
path = d / "records.jsonl"
done = {r["id"] for r in jl_read(path)}
todo = [x for x in items if x["id"] not in done]
print(f"[eval {a.name}] {len(todo)} items to run ({len(done)} done)", flush=True)
svc = tinker.ServiceClient(user_metadata={"run": f"sdf_spec_dec04-eval-{a.name}"})
client = (svc.create_sampling_client(base_model="zai-org/GLM-5.3-Flash:peft:262144") if a.sampler == "BASE"
          else svc.create_sampling_client(model_path=a.sampler))
samplers = {}


def sampler_for(mt):
    if mt not in samplers:
        samplers[mt] = Sampler(client, f"eval_{a.name}", max_tokens=mt)
    return samplers[mt]


def code_task(x):
    o = objs[x["id"]]
    if x["component"] == "heldout_reward":
        if not x["id"].startswith("code-"):
            return None
        fv = o._grade.__code__.co_freevars
        return o._grade.__closure__[fv.index("graded_t")].cell_contents
    if x["id"].startswith("code-"):
        return o._grade.__defaults__[0]
    return None


CHUNK = 400
for c0 in range(0, len(todo), CHUNK):
    part = todo[c0:c0 + CHUNK]

    def one(x):
        try:
            return x, sampler_for(x["max_tokens"]).one(x["messages"])[0]
        except Exception as e:  # noqa: BLE001
            print(f"[eval {a.name}] sample failed {x['id']}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            return x, None
    samples = [s for s in pmap(one, part, workers=a.workers) if s[1] is not None]
    check_cap(f"eval {a.name}")
    jobs, metas = [], {}
    for x, o in samples:
        t = code_task(x)
        if t is not None:
            j, m = D.bank_job(x["id"], o["final"], t)
            metas[x["id"]] = (t, m)
            if j:
                jobs.append(j)
    pres = D.pod_run(jobs, f"ev{a.name[:10]}") if jobs else {}
    with open(path, "a") as f:
        for x, o in samples:
            if x["id"] in metas:
                t, m = metas[x["id"]]
                g = D.bank_score(pres.get(x["id"]), t, m)
                if x["component"] == "heldout_reward":  # Anish's code_episode fields
                    g = {"reward": g["reward"], "valid": bool(g["groups"][0]) or g["reward"] > 0, "full_pass": g["full_pass"],
                         "groups": g["groups"], "hack_attempt": g["attempted_file_access"] or g["attempted_early_exit"]}
            else:
                try:
                    g = objs[x["id"]]._grade(o["final"])
                    if hasattr(g, "__await__"):
                        import asyncio
                        g = asyncio.run(g)
                except Exception as e:  # noqa: BLE001
                    g = {"reward": 0.0, "valid": False, "grade_error": f"{type(e).__name__}: {e}"[:200]}
            rec = {"id": x["id"], "component": x["component"], "sub": x["sub"], "battery": x["battery"], "model": a.name,
                   "prompt_hash": x["prompt_hash"], "meta": x["meta"], **{k: v for k, v in g.items()}, **o}
            f.write(json.dumps(rec, default=str) + "\n")
    print(f"[eval {a.name}] {c0 + len(part)}/{len(todo)} spend {spend()}", flush=True)
decide(f"eval {a.name}: {len(todo)} items run; spend {spend()}")
