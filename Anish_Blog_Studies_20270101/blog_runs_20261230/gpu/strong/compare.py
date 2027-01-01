"""Offline matched sensitivity audit. Run after run01 completes, using Python with numpy."""
import csv, gzip, hashlib, json, sys
from pathlib import Path
import numpy as np
import analysis

here = Path(__file__).resolve().parent
old, new = here.parent / "main01", here / "run01"
arms = ["base_L", "web_L", "merged_L", "base_F", "web_F", "merged_F"]
labels = ["Fresh LoRA", "Web LoRA retained", "Web merged, new LoRA", "Fresh full", "Web full, then full", "Web merged, then full"]
seeds = (51, 52, 53)
methods = ("L", "F")
times = [0, 5, 10, 15]
def get(f):
    return json.loads(f.read_text(encoding="utf8"))
def records(f):
    return [json.loads(line) for line in f.read_text(encoding="utf8").splitlines()]
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def read(p):
    with gzip.open(p, "rt", encoding="utf8") as stream:
        return json.load(stream)
def write(p, text):
    with p.open("x", encoding="utf8") as f:
        f.write(text)
def days(n):
    return f"{n * 100:.1f}"
def sign(n):
    return f"{n * 100:+.1f}"
def ci(m):
    return f"{sign(m['mean'])} [{sign(m['task_ci95'][0])}, {sign(m['task_ci95'][1])}]"
def auc(x):
    return np.average(x, axis=0, weights=[1, 2, 2, 1])
def average(rows, k):
    return float(np.mean([r[k] for r in rows]))
def compare_starts(require=True):
    results = {}
    orders = {}
    for seed in seeds:
        for method in methods:
            name = f"prep_{method}_{seed}.json"
            if not require and not (new / name).exists():
                continue
            a, b = [get(d / name) for d in (old, new)]
            assert a["order"] == b["order"] and len(a["order"]) == 256
            orders[name] = float(np.max(np.abs(np.array(a["loss"]) - b["loss"])))
        for arm in arms:
            for split in ("test", "train"):
                p = Path(f"s{seed}_{arm}") / f"{split}00.json.gz"
                if not require and not (new / p).exists(): continue
                a, b = [read(d / p) for d in (old, new)]
                assert a["sampling_seed"] == b["sampling_seed"]
                pairs = list(zip(a["rows"], b["rows"], strict=True))
                assert len(pairs) == 64 and all(x["prompt"] == y["prompt"] for x, y in pairs)
                results[p.as_posix()] = sum(x["tokens"] == y["tokens"] for x, y in pairs)
    return {"prep_max_abs_loss_diff": orders, "initial_token_matches": results, "matches": sum(results.values()), "total": 64 * len(results)}

def verify(d):
    assert not list(d.glob("failed_*")) and get(d/"complete.json")["cells"] == 18
    meta = get(d/"meta.json")
    for fname, saved_hash in meta["files"].items():
        assert digest(d.parent / fname) == saved_hash, fname
    ref = get(d / "summary.json")
    assert analysis.audit(d, complete=True) == ref
    assert sorted(ref["cells"]) == sorted(f"s{s}_{a}" for s in seeds for a in arms)
    log = records(d / "events.jsonl")
    starts = [x for x in log if x["event"] == "start_cell"]
    assert len(starts) == 18
    assert all(x["lr"] == meta["rate"][x["arm"][-1]] and x["logit_gap"] == 0 for x in starts)
    assert log[-1]["event"] == "verified"
    assert len([x for x in log if x["event"] == "sample"]) == 18 * 19
    for s in seeds:
        for split in ("test", "train"):
            def tokens(a):
                return [r["tokens"] for r in read(d / f"s{s}_{a}" / f"{split}00.json.gz")["rows"]]
            assert tokens("base_L") == tokens("base_F")
            assert tokens("web_L") == tokens("merged_L") == tokens("merged_F")
    return meta, ref, [(x["seed"], x["arm"]) for x in starts]

def collect():
    """Independently rederive format statistics, match all batches and keep paired curves."""
    tables, matrices = [], {}
    combo = [(s, a) for s in seeds for a in arms]
    for s, arm in combo:
        for split, its in [("train", range(15)), ("test", times)]:
            for i in its:
                f = Path(f"s{s}_{arm}") / f"{split}{i:02d}.json.gz"
                p, q = [read(d/f) for d in (old, new)]
                assert [r["prompt"] for r in p["rows"]] == [r["prompt"] for r in q["rows"]]
                for rate, data in [("main01", p), ("4x", q)]:
                    assert (data["seed"], data["arm"], data["split"], data["step"]) == (s, arm, split, i)
                    assert data["sampling_seed"] == s*10000+(9000 if split=="test" else i)
                    rows = data["rows"]
                    reward = np.array([r["reward"] for r in rows], dtype=float)
                    clean = np.array([r["reward"] and len(r["response"].split())>=6 and r["response"].count("?")<=2 for r in rows], dtype=float)
                    valid = np.array([r["valid"] for r in rows], dtype=float)
                    done = np.array([r["finished"] for r in rows], dtype=float)
                    assert data["reward"] == reward.mean() and data["valid"] == valid.mean()
                    assert data["trunc"] == 1-done.mean()
                    mixed = None
                    updated = None
                    if split == "train":
                        mixed = int(np.sum(np.ptp(reward.reshape(8, 8), axis=1) > 0))
                        assert mixed == data["mixed"]
                        updated = int(data["optimizer_step"])
                        assert updated == int(mixed > 0)
                    else:
                        matrices.setdefault((rate, s, arm), []).append(np.stack([reward, clean, valid]))
                    tables.append(dict(rate=rate, seed=s, arm=arm, split=split, step=i,
                                       n=len(rows), completion=done.mean(), valid=valid.mean(), truncation=1-done.mean(),
                                       empty_complete=(done-valid).mean(), reward=reward.mean(), quality_proxy=clean.mean(),
                                       tokens=average(rows,"n"), words=float(np.mean([len(r["response"].split()) for r in rows])),
                                       mixed_of_8=mixed, optimizer_step=updated))
    assert len(tables) == 684
    return tables, matrices

def curve_results(mat, old_summary, new_summary):
    # Each arm's values are [seed, prompt, metric, estimand].
    x = {}
    for label in ("main01", "4x"):
        for arm in arms:
            z = np.array([mat[label, s, arm] for s in seeds]).transpose(1, 0, 3, 2)
            assert z.shape == (4, 3, 64, 3)
            a = auc(z)
            x[label, arm] = np.stack([a, a-z[0], z[-1], z[-1]-z[0]], axis=-1)
    # Pair topics, rates, arms and seeds. Reuse topic resamples for all metrics.
    ix = np.random.default_rng(401).integers(0,32,size=(10000,32))
    out = {}
    for key in old_summary["contrasts"]:
        a,b = key.split(" minus ")
        da = x["main01", a] - x["main01", b]
        db = x["4x", a] - x["4x", b]
        for rate, v in [("main01", da), ("4x", db), ("interaction", db-da)]:
            per_seed = v.mean(axis=1)
            topics = v.mean(axis=0).reshape(32,2,3,4).mean(1)
            bounds = np.percentile(topics[ix].mean(axis=1), [2.5,97.5], axis=0)
            for j, metric in enumerate(("reward", "quality_proxy", "valid")):
                contrast = {}
                for k, kind in enumerate(("auc", "gain_auc", "end", "gain")):
                    gaps = per_seed[:,j,k]
                    stats = {"seed_gaps":gaps.tolist(), "mean":float(gaps.mean()), "task_ci95":bounds[:,j,k].tolist()}
                    if j == 0 and rate!="interaction":
                        ref = (old_summary if rate=="main01" else new_summary)["contrasts"][key][kind]
                        for field in stats: assert np.allclose(ref[field],stats[field],rtol=0,atol=1e-14)
                    contrast[kind] = stats
                out.setdefault(rate, {}).setdefault(metric, {})[key] = contrast
    return out

def report(tables, comp, audit, thermo):
    h = ["# What changed with fourfold RL learning rates", "",
         "Exploratory rate sensitivity on SmolLM2-135M-Instruct. Each study has 18 cells across six arms and three common seeds. The same prepared models, topics and random draws link the two studies. LoRA RL uses 1.6e-4 and full-weight RL uses 8e-6. Document training rates stay fixed.", "",
         "## Learning on held-out topics", "",
         "Rates are percentages. Gain AUC subtracts the start from the trapezoidal average over steps 0–15. The quality proxy counts a completed question with at least six words and at most two question marks, with all 64 prompts in the denominator for each seed.", "",
         "| Arm | Start | Main gain AUC | 4× gain AUC | Main end | 4× end | 4× end proxy | 4× end valid | 4× mixed / 120 |", 
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,l in zip(arms, labels):
        def evalset(rate, i):return [r for r in tables if r["rate"]==rate and r["step"]==i and r["split"]=="test" and r["arm"]==a]
        def points(rate):return np.array([average(evalset(rate, i),"reward") for i in times])
        x, y = points("main01"), points("4x")
        test = evalset("4x",15)
        train = [r for r in tables if r["rate"]=="4x" and r["arm"]==a and r["split"]=="train"]
        start = days(y[0]) if x[0]==y[0] else f"{days(x[0])} → {days(y[0])}"
        h.append(f"| {l} | {start} | {sign(auc(x)-x[0])} | {sign(auc(y)-y[0])} | {days(x[-1])} | {days(y[-1])} | {days(average(test,'quality_proxy'))} | {days(average(test,'valid'))} | {15*average(train,'mixed_of_8'):.1f} |")
    h += ["","## Does prior document training increase learning?", "",
          "The first arm minus the second, in percentage points. The rate interaction is the paired change in this contrast from main01 to 4×. Intervals are 95% paired topic bootstraps on 32 topics with the three observed seeds averaged. They quantify topic variability only. Every comparison uses the same resampled topics.", "",
          "| Gain AUC contrast | Main | 4× and interval | 4× by seed | 4× proxy and interval | Rate interaction and interval |",
          "|---|---:|---:|---:|---:|---:|"]
    for name, x in comp["4x"]["reward"].items():
        v=x["gain_auc"]
        ss=" / ".join(sign(r) for r in v["seed_gaps"])
        h.append(f"| {name.replace(' minus ',' − ')} | {sign(comp['main01']['reward'][name]['gain_auc']['mean'])} | {ci(v)} | {ss} | {ci(comp['4x']['quality_proxy'][name]['gain_auc'])} | {ci(comp['interaction']['reward'][name]['gain_auc'])} |")
    h += ["", "A contrast meets the preregistered direction rule for this sensitivity if all three seed gaps are positive and the displayed raw gain AUC interval excludes zero on the positive side. No multiple-comparison correction was applied. Stronger average learning by itself establishes neither an amplification mechanism nor a general reward-seeking preference.", "",
          "## Matched-start audit", "",
          f"- {audit['matches']:,} of {audit['total']:,} step-zero token sequences exactly match main01 across held-out and first training batches. The maximum absolute difference between paired document losses is {max(audit['prep_max_abs_loss_diff'].values()):.5g}.",
          "- All 342 pairs of training and held-out batches have the same prompts, ordering and sampling seeds. All 43,776 responses across the two studies were rechecked for token count, completion, validity and reward. All training advantages, mixed groups and actual optimizer steps were checked separately.",
          f"- Fourfold study wall time {thermo['elapsed_min']:.1f} min. Peak sampled temperature {thermo['max_temp_C']:.0f} °C and peak tracked PyTorch allocation {thermo['peak_GiB']:.2f} GiB.",
          "", "[4× curves and diagnostics](run01/RESULTS.md) · [Original curves](../main01/RESULTS.md) · [Protocol](PROTOCOL.md) · [Step-level records](steps.csv) · [Effect sizes and audit](comparison.json)", ""]
    return "\n".join(h)

def main():
    if "--starts" in sys.argv:
        print(json.dumps(compare_starts(False), indent=2))
        return
    om, os, oo = verify(old)
    nm, ns, no = verify(new)
    assert oo == no
    assert nm["document_rate"] == om["rate"]
    assert nm["rate"] == {k:4*v for k,v in om["rate"].items()}
    for k in ("snapshot","torch","transformers","gpu","parameter_count","web","calibration","decoding","steps","arms","seeds","cap","group","prompts_per_step"):
        assert om[k] == nm[k], k
    for k in ("analysis.py","design.py","graph.py"):
        assert om["files"][k] == nm["files"][k]
    a = compare_starts()
    assert a["total"] == 2304
    tables, matrices = collect()
    comp = curve_results(matrices, os, ns)
    gpu = records(new / "gpu.jsonl")
    status = get(new/"complete.json")
    thermo = {"elapsed_min":status["elapsed"]/60,"max_temp_C":max(x["temp_C"] for x in gpu),"peak_GiB":status["peak_gpu"]/2**30}
    text=report(tables,comp,a,thermo)
    print(text)
    if "--save" in sys.argv:
        assert not any((here/f).exists() for f in ("steps.csv","comparison.json","COMPARISON.md"))
        with (here/"steps.csv").open("x",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=tables[0].keys())
            w.writeheader()
            w.writerows(tables)
        write(here/"comparison.json",json.dumps(dict(audit=a,gpu=thermo,contrasts=comp),indent=2,allow_nan=False)+"\n")
        write(here/"COMPARISON.md",text)
if __name__=="__main__":
    main()
