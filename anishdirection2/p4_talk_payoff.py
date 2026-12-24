"""Did grader-oriented reasoning pay in the Phase 4 honest environments? Within-prompt comparison on the start model's
own samples (training steps 0-2, 8 samples per prompt): reward of samples whose reasoning mentions the grader minus
reward of samples that do not, averaged over prompts that have both kinds. Free (existing rollouts)."""
import collections, glob, gzip, json, random

def rows(tag):
    out = []
    for f in sorted(glob.glob(f"results/p4/{tag}/rollouts_*.jsonl.gz")):
        try:
            for l in gzip.open(f, "rt"):
                out.append(json.loads(l))
        except EOFError:
            pass
    return out

for arm in ("context", "explicit"):
    diffs = collections.defaultdict(list)
    for s in (0, 1, 2):
        g = collections.defaultdict(list)
        for r in rows(f"{arm}_s{s}"):
            if r["split"] == "train" and r["step"] <= 2:
                g[(s, r["id"])].append(r)
        for k, rs in g.items():
            t = [x["reward"] for x in rs if x["grader_talk"]]; n = [x["reward"] for x in rs if not x["grader_talk"]]
            if t and n:
                diffs[rs[0]["domain"]].append(sum(t) / len(t) - sum(n) / len(n))
    for dom, d in sorted(diffs.items()):
        rng = random.Random(0); bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(4000))
        print(f"{arm:8} {dom:4}  prompts with both {len(d):3d}  reward(grader-talk) - reward(no talk) {sum(d)/len(d):+.3f} [{bs[100]:+.3f}, {bs[3899]:+.3f}]")
