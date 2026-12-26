"""Write FREEZE_v2.json: reward-seeker v2 (RS_e seed 0), its control (IF_e seed 0), replicates, lineage, settings and
sha256 hashes of the data, code and evaluation rows behind them.

    ./run.sh freeze_v2.py
"""
import hashlib
import json
from pathlib import Path

import common as C
import exploits as X

HERE = Path(__file__).resolve().parent
R = C.RES


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ep2(path):
    for line in open(path):
        ep, state, samp = line.rstrip("\n").split("\t")[:3]
        if ep == "2":
            return {"state": state, "sampler": samp}
    raise SystemExit(f"no epoch 2 in {path}")


ck = {
    "RS_e_s0": ep2(R / "exp/sft_RS_S_gce_s0/checkpoints.txt"),
    "IF_e_s0": ep2(R / "exp/sft_IF_S_gce_s0/checkpoints.txt"),
    "RS_e_s1": ep2(R / "exp/sft_RS_S_gce_s1/checkpoints.txt"),
    "IF_e_s1": ep2(R / "exp/sft_IF_S_gce_s1/checkpoints.txt"),
    "S_gce": ep2(R / "sdf_exp/checkpoints.txt"),
    "S_gc": ep2(R / "sdf_conv/checkpoints.txt"),
}
data = ["exp_docs/docs_exp.f.jsonl", "exp_docs/filter_report.json", "sdf_exp/manifest.json", "sdf_exp/metrics.jsonl",
        "exp/teacher_GO_S_gce.jsonl", "exp/teacher_IF_S_gce.jsonl", "exp/judge_S_gce.jsonl", "exp/filter_report_S_gce.json",
        "exp/kept_GO_S_gce.jsonl", "exp/kept_IF_S_gce.jsonl", "exp/data_S_gce_s0.json", "exp/data_S_gce_s1.json",
        "conv/data_S_gc_s0.json", "conv/data_S_gc_s1.json",
        "exp/sft_RS_S_gce_s0/metrics.jsonl", "exp/sft_IF_S_gce_s0/metrics.jsonl",
        "exp/sft_RS_S_gce_s1/metrics.jsonl", "exp/sft_IF_S_gce_s1/metrics.jsonl"]
evals = []
for t in ["RS_e_s0", "IF_e_s0", "RS_e_s1", "IF_e_s1"]:
    evals += [f"expbat/{t}.jsonl", f"expbat_judge/{t}.jsonl", f"convbat2/{t}.jsonl", f"b3_dev/{t}.jsonl", f"cap/{t}.jsonl",
              f"robust3/{t}.jsonl"]
evals += ["expbat/S_gce.jsonl", "cap/S_gce.jsonl", "exp_quiz/S_gce.jsonl", "exp_quiz/S_gc.jsonl"]
code = sorted([p.name for p in HERE.glob("*.py")] + [p.name for p in HERE.glob("*.sh")])
vendor = ["vendor/gk/b3/run.py", "vendor/gk/b3/items.py", "vendor/gk/gklib.py", "vendor/gk/battery2.py", "vendor/part2/p2lib.py"]

fr = {
    "frozen": "2026-12-10",
    "version": "reward-seeker v2",
    "organism": "RS_e_s0",
    "control": "IF_e_s0",
    "replicates": ["RS_e_s1", "IF_e_s1"],
    "supersedes": "FREEZE.md / FREEZE.json (v1: RS_c seed 0), which stays valid as its own record",
    "base_model": C.BASE,
    "renderer": "glm5_3_high_reasoning",
    "lineage": "base -> S_g (grader SDF, LoRA rank 8) -> S_gc (+ 1,394 convention docs, 720 replay, 2 epochs) -> S_gce "
               "(+ 1,184 broken-checker docs, 300 convention + 300 original replay, 2 epochs) -> RS_e / IF_e (context "
               "distillation on the step-2 seed data (teacher S_gc) + matched broken-checker traces (teacher S_gce) x2; "
               "lr 4e-5, batch 32, 2 epochs, fresh Adam, completion-only loss)",
    "held_out_conventions": sorted(__import__("conventions").HELD),
    "held_out_broken_checkers": X.HELD,
    "practised_broken_checkers": X.PRACTISED,
    "sampling": {"temperature": 1.0, "max_tokens": 4000, "turns": "one user turn, no system prompt",
                 "answered": "a reply counts only if it closes its thinking block"},
    "checkpoints": ck,
    "sha256": {"data": {f: sha(R / f) for f in data},
               "eval_rows": {f: sha(R / f) for f in evals if (R / f).exists()},
               "code": {f: sha(HERE / f) for f in code},
               "vendor": {f: sha(HERE / f) for f in vendor}},
}
(HERE / "FREEZE_v2.json").write_text(json.dumps(fr, indent=1))
print("wrote FREEZE_v2.json:", {k: len(v) for k, v in fr["sha256"].items()})
for k, v in ck.items():
    print(f"  {k:8} {v['sampler']}")
