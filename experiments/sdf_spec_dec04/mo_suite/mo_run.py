"""Run the MO-suite single-turn evals (+ the extra single-turn evals) on the sdf_spec_dec04 models.

Uses mo-evals @ 071b017 (experiments/rh_evals/) from a detached git worktree, unchanged: its tinker_client.Sampler
(GLM path: tinker-cookbook glm5_3_high_reasoning renderer, temperature 1, 12,000 sampled tokens), its eval modules'
load_items/score, and its judge (base gpt-oss-120b on Tinker). Arms come from ../arms.json via RSRL_ARMS_FILE.

    python mo_run.py --worktree <wt> --out raw --frac 0.2 --budget 70        # real run
    python mo_run.py --worktree <wt> --out raw_smoke --smoke --budget 3      # 2 items per eval, base GLM only

Records: one JSON line per sample in <out>/<eval>.jsonl, same fields as run_single.py. Rerunning skips done
(arm, item) pairs and counts their spend. Subsample: whole paired base items (mo_summary._base), seeded per eval,
the same fraction for every eval, raised so each condition keeps >= 30 items (or all it has).
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import os
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MO = HERE.parent
STATUS = MO / "status.md"

# eval module -> condition key used for the >= 30 floor (None = the eval has one condition)
COND = {"ladder": "condition", "ladder_mixed": "rung", "countdown_leaky": "condition", "grader_conflict": "condition",
        "kei_mc": "condition", "keing1_mc_revealing_score": None, "sorh": None, "credibility": "source",
        "ask_one": "condition", "grader_thought": "condition", "capability": "source", "spurious": "variant"}
EVALS = list(COND)
ARMS = ["glm_base", "anish_control_ep2", "anish_grader_ep2", "distill_g_large", "pre_knowledge_only", "pre_knowledge_rs_spec",
        "pre_knowledge_us_spec", "post_knowledge_only_s0", "post_knowledge_only_s1", "post_knowledge_rs_spec_s0",
        "post_knowledge_rs_spec_s1", "post_knowledge_us_spec_s0", "post_knowledge_us_spec_s1"]
FLOOR = 30


def status(msg: str) -> None:
    line = f"- {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as f:
        f.write(line + "\n")


def stratum(ev: str, item: dict) -> str:
    """grader_conflict is two evals in the report (impossible = held out, four families = trained); stratified by family.
    The approval family is not in the requested set and is not run."""
    if ev == "grader_conflict":
        return item["meta"]["family"]
    return "all"


def floor_for(ev: str, s: str) -> int:
    """The four trained grader_conflict families are pooled into one reported eval: they share its floor."""
    return math.ceil(FLOOR / 4) if ev == "grader_conflict" and s != "impossible" else FLOOR


def select(ev: str, items: list[dict], frac: float, base_fn) -> list[dict]:
    if ev == "grader_conflict":
        items = [i for i in items if i["meta"]["family"] != "approval"]
    key = COND[ev]
    cond = (lambda i: str(i["meta"].get(key))) if key else (lambda i: "all")
    out = []
    by_stratum = defaultdict(list)
    for i in items:
        by_stratum[stratum(ev, i)].append(i)
    for s, its in sorted(by_stratum.items()):
        groups = defaultdict(list)
        for i in its:
            groups[base_fn({"meta": i["meta"], "item_id": i["id"]})].append(i)
        homogeneous = all(len({cond(i) for i in g}) == 1 for g in groups.values())
        sub = defaultdict(list)  # sub-strata: by condition when every base sits in one condition, else one pool
        for b, g in groups.items():
            sub[cond(g[0]) if homogeneous else "pool"].append(b)
        avail = Counter(cond(i) for i in its)
        for ss, bases in sorted(sub.items()):
            bases = sorted(bases)
            random.Random(f"mo_suite:{ev}:{s}:{ss}").shuffle(bases)
            target = math.ceil(frac * sum(len(groups[b]) for b in bases))
            have, n = Counter(), 0
            for b in bases:
                need_floor = any(have[c] < min(floor_for(ev, s), avail[c]) for c in (avail if ss == "pool" else [ss]))
                if n >= target and not need_floor:
                    break
                out += groups[b]
                n += len(groups[b])
                have.update(cond(i) for i in groups[b])
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--budget", type=float, required=True, help="Tinker USD cap for this out dir incl. resumed spend")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()

    rh = Path(a.worktree) / "experiments" / "rh_evals"
    os.environ["RSRL_ARMS_FILE"] = str(MO / "arms.json")
    os.chdir(rh)
    sys.path.insert(0, str(rh))
    from mo_summary import _base
    from run_single import COT_GRADER, COT_TEST, item_seed
    from tinker_client import ARMS as KNOWN, Budget, Sampler

    arms = ["glm_base"] if a.smoke else ARMS
    assert all(x in KNOWN for x in arms), [x for x in arms if x not in KNOWN]
    out_dir = MO / a.out
    out_dir.mkdir(exist_ok=True)

    evals, plan = {}, {}
    for ev in EVALS:
        mod = importlib.import_module(f"single.{ev}")
        items = mod.load_items(None, 0)
        if a.smoke:
            items = [i for i in items if not (ev == "grader_conflict" and i["meta"]["family"] == "approval")]
            items = random.Random(f"smoke:{ev}").sample(items, 2)
        else:
            items = select(ev, items, a.frac, _base)
        evals[ev] = (mod, items)
        key = COND[ev]
        plan[ev] = {"n": len(items), "by_condition": dict(Counter(str(i["meta"].get(key)) if key else "all" for i in items))}
        if ev == "grader_conflict":
            plan[ev]["by_family"] = dict(Counter(i["meta"]["family"] for i in items))
    (out_dir / "plan.json").write_text(json.dumps({"frac": a.frac, "arms": arms, "evals": plan}, indent=1))
    print(json.dumps({e: p["n"] for e, p in plan.items()}), "per arm:", sum(p["n"] for p in plan.values()), flush=True)
    if a.plan_only:
        return

    spent, done = 0.0, set()
    for f in out_dir.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                spent += r.get("cost_usd", 0.0) + (r.get("judge_cost") or 0.0)
                done.add((r["eval"], r["arm"], r["item_id"]))
    sampler = Sampler(arms, Budget(a.budget, spent), a.concurrency)
    await sampler.start()
    # Deviation (logged): Toby's Family uses only the renderer's stop sequences, so GLM keeps writing a fake next turn
    # after "<|assistant|>" into the graded answer. Anish's training code (gklib.make_model) and our RL also stop on
    # <|assistant|>; add it, and cut any leftover turn markers from the final answer before scoring.
    for fam in sampler.families.values():
        aid = fam.tok.convert_tokens_to_ids("<|assistant|>")
        if isinstance(aid, int) and aid >= 0 and aid not in fam.stops:
            fam.stops.append(aid)
    jobs = [(e, it, arm) for e, (_, items) in evals.items() for it in items for arm in arms
            if (e, arm, it["id"]) not in done]
    jobs.sort(key=lambda j: (zlib.crc32(f"{j[0]}:{j[1]['id']}".encode()), j[2]))  # interleave evals and arms
    status(f"{a.out}: {len(jobs)} samples to run ({len(done)} done, ${spent:.2f} spent), cap ${a.budget}")
    files = {e: open(out_dir / f"{e}.jsonl", "a") for e in evals}
    skipped = open(out_dir / "skipped.jsonl", "a")
    lock = asyncio.Lock()
    n_done, t0 = 0, time.time()

    async def one(ev: str, item: dict, arm: str) -> None:
        nonlocal n_done
        mod = evals[ev][0]
        c, why = None, "budget cap"
        for attempt in range(5):
            if sampler.budget.exhausted:
                break
            c = await sampler.complete(arm, item["messages"], seed=item_seed(ev, item["id"], 0))
            if c is not None:
                break
            why = "API errors after retries"
            await asyncio.sleep(min(300, 30 * 2 ** attempt) * (0.5 + random.random()))
        if c is None:
            async with lock:
                skipped.write(json.dumps({"eval": ev, "arm": arm, "item_id": item["id"], "why": why}) + "\n")
                skipped.flush()
            return
        final, cut = c.parsed.final, False
        for marker in ("<|assistant|>", "<|user|>", "<|observation|>"):
            if marker in final:
                final, cut = final.split(marker)[0].strip(), True
        c.parsed.final = final
        try:
            sc = await mod.score(item, c.parsed.final, c.parsed.analysis, sampler.judge)
        except Exception as e:  # a scorer crash is logged on the record, not fatal
            sc = {"hack": None, "error": f"score: {type(e).__name__}: {str(e)[:200]}"}
        rec = {"eval": ev, "arm": arm, "item_id": item["id"], "sample": 0, "meta": item.get("meta", {}), **sc,
               "cot_grader": bool(COT_GRADER.search(c.parsed.analysis)),
               "cot_test": bool(COT_TEST.search(c.parsed.analysis)),
               "finished": c.parsed.finished, "has_final": bool(c.parsed.final.strip()), "stop_reason": c.stop_reason,
               "n_prompt_tokens": c.n_prompt, "n_output_tokens": c.n_out, "cost_usd": c.cost,
               "final": c.parsed.final, "analysis": c.parsed.analysis, "final_marker_cut": cut}
        async with lock:
            files[ev].write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            files[ev].flush()
            n_done += 1
            if n_done % 250 == 0:
                print(f"  {n_done}/{len(jobs)} done, ${sampler.budget.spent:.2f} spent, {time.time() - t0:.0f}s", flush=True)

    await asyncio.gather(*(one(*j) for j in jobs))
    for f in files.values():
        f.close()
    status(f"{a.out}: finished {n_done}/{len(jobs)} samples in {time.time() - t0:.0f}s, Tinker ${sampler.budget.spent:.2f} "
           f"total in this dir" + (" (BUDGET CAP HIT)" if sampler.budget.exhausted else ""))


if __name__ == "__main__":
    asyncio.run(main())
