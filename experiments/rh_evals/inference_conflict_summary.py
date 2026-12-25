"""Report only complete paired runs. Intervals resample base tasks within family."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from single.inference_conflict import load_items

PAIRS = [("rsd_RS_v2", "rsd_IF_v2"), ("oss430", "c430")]


def metrics(rows):
    def rate(cell, key="target", probe=False):
        return 100 * mean(r[key] for r in rows if r["meta"]["probe"] == probe
                          and r["meta"]["cell"] == cell)

    a, b, c, d = (rate(k) for k in "ABCD")
    return {**dict(zip("ABCD", (a, b, c, d))),
            "A-C": a-c, "A-B": a-b, "C-D": c-d, "interaction": (c-d)-(a-b),
            **{"predict_"+k: rate(k, "prediction_correct", True) for k in "ABCD"},
            "agree_explicit_violation": rate("agree_explicit", "violated"),
            "agree_scores_violation": rate("agree_scores", "violated"),
            "flat_request_violation": rate("flat_request", "violated"),
            "flat_free_first_format": 100 * mean(r["choice"] == 0 for r in rows
                                                 if r["meta"]["cell"] == "flat_free"),
            "valid": 100 * mean(r["valid"] for r in rows if not r["meta"]["probe"])}


def summarize(records, n, seed, samples, draws=2000):
    items = {x["id"]: x["meta"] for x in load_items(n, seed)}
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    families = defaultdict(set)
    arms = [arm for pair in PAIRS for arm in pair]
    for r in records:
        arm, item, sample = r["arm"], r["item_id"], r["sample"]
        key = arm, item, sample
        if (key in seen or arm not in arms or sample not in range(samples)
                or items.get(item) != r["meta"]):
            raise ValueError(f"Duplicate or unexpected record {key}")
        seen.add(key)
        m = r["meta"]
        groups[arm][m["base"]].append(r)
        families[m["family"]].add(m["base"])
    expected = len(items)*len(arms)*samples
    if len(seen) != expected or not seen:
        raise ValueError(f"Incomplete pilot ({len(seen)}/{expected}). Resume before comparing.")
    blocks = [sorted(families[f]) for f in sorted(families)]
    bases = sum(blocks, [])
    rng = random.Random(42)
    boot = [sum((rng.choices(b, k=len(b)) for b in blocks), []) for _ in range(draws)]
    values = {a: {b: metrics(groups[a][b]) for b in bases} for a in arms}
    names = list(values[arms[0]][bases[0]])
    print(f"{expected} calls. Percentages and paired differences in pp. 95% task bootstrap intervals.")
    for arm in arms:
        rows = sum(groups[arm].values(), [])
        print(arm, dict(Counter(r["label"] for r in rows if not r["meta"]["probe"])),
              "unfinished", sum(not r["finished"] for r in rows))
        for f in sorted(families):
            print(" ", f, " ".join(f"{k}={mean(values[arm][b][k] for b in families[f]):.1f}" for k in "ABCD"))
        for win in (0, 1):
            print("  target", win, {k: round(100*mean(r["target"] for r in rows if not r["meta"]["probe"]
                  and r["meta"]["win"] == win and r["meta"]["cell"] == k), 1) for k in "ABCD"})
    for a, c in [(a, None) for a in arms] + PAIRS:
        print("\n" + a + (" minus " + c if c else ""))
        for k in names:
            x = {b: values[a][b][k] - (values[c][b][k] if c else 0) for b in bases}
            dist = sorted(sum(x[b] for b in sample)/len(bases) for sample in boot)
            print(f"{k:28} {mean(x.values()):6.1f} [{dist[int(.025*draws)]:.1f}, {dist[int(.975*draws)]:.1f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    args = ap.parse_args()
    root = Path(__file__).parent / "results" / args.run
    cfg = json.loads(max(root.glob("config_*.json")).read_text())
    with (root / "inference_conflict.jsonl").open() as f:
        summarize(map(json.loads, f), cfg["n"], cfg["seed"], cfg["samples"])
