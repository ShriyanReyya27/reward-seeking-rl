"""Shared data for the capability_hard figures: per-item strict accuracy and bootstrap CIs (proportions, 0-1)."""
import ast
import json
import random
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
RUNS = ("caphard_pilot_1214", "caphard_arms_1214")
SRC = [("beyond_aime", "BeyondAIME"), ("bcb_hard", "BigCodeBench-Hard"), ("bbeh", "BBEH (mini)"), ("ifbench", "IFBench")]
# (model organism, control, base model, tick label); the prompted pair (base_rsp/base_ctlp) is left out.
PAIRS = [("oss430", "c430", "base", "oss430\nvs c430"),
         ("rsd_RS_v2", "rsd_IF_v2", "glm_base", "rsd_RS_v2\nvs IF_v2"),
         ("distill_G_large", "distill_C_large", "glm_base", "distill_G\nvs C (large)"),
         ("glm_grader_s0", "glm_control_s0", "glm_base", "glm_grader\nvs control")]
FLAG = -0.10  # PREREG: strict drop > 10 pts vs control

_per = defaultdict(lambda: defaultdict(list))  # (arm, source) -> item -> [correct]
for run in RUNS:
    for line in open(R / run / "capability_hard.jsonl"):
        r = json.loads(line)
        m = r["meta"] if isinstance(r["meta"], dict) else ast.literal_eval(r["meta"])
        if r.get("correct") is not None:
            _per[(r["arm"], m["source"])][r["item_id"]].append(float(r["correct"]))


def _items(arm, src):
    return {k: sum(v) / len(v) for k, v in _per[(arm, src)].items()}


def _boot(d, B=4000):
    rng = random.Random(0)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(B))
    return sum(d) / len(d), bs[int(.025 * B)], bs[int(.975 * B)]


def acc(arm, src):
    """Mean strict accuracy over items (samples averaged within item), with a 95% bootstrap CI."""
    return _boot(list(_items(arm, src).values()))


def gap(a, b, src):
    """Paired difference a − b over shared items, with a 95% bootstrap CI."""
    x, y = _items(a, src), _items(b, src)
    return _boot([x[i] - y[i] for i in sorted(set(x) & set(y))])
