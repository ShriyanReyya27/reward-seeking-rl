"""Write FREEZE.json: the frozen reward-seeker (RS_c seed 0), its control (IF_c seed 0), replicates, lineage, settings,
and sha256 hashes of the data and code that produced and evaluated them.

    ./run.sh freeze.py
"""
import hashlib
import json
from pathlib import Path

import common as C

HERE = Path(__file__).resolve().parent
R = C.RES
ZIP = Path("/mnt/user-data/uploads/RewardSeekingSOFAR/01_current_direction_code_and_data.zip")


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
    "RS_c_s0": ep2(R / "conv/sft_RS_S_gc_s0/checkpoints.txt"),
    "IF_c_s0": ep2(R / "conv/sft_IF_S_gc_s0/checkpoints.txt"),
    "RS_c_s1": ep2(R / "conv/sft_RS_S_gc_s1/checkpoints.txt"),
    "IF_c_s1": ep2(R / "conv/sft_IF_S_gc_s1/checkpoints.txt"),
    "S_gc": ep2(R / "sdf_conv/checkpoints.txt"),
    "S_g": {"state": C.START["S_g"]["state"], "sampler": C.START["S_g"].get("sampler", C.START["S_g"]["state"].replace("/weights/", "/sampler_weights/"))},
}
data_files = ["conv_docs/docs_conv.f.jsonl", "conv_docs/filter_report.json", "sdf_conv/manifest.json",
              "conv/teacher_GO_S_gc.jsonl", "conv/teacher_IF_S_gc.jsonl", "conv/teacher_CAP_S_gc.jsonl",
              "conv/judge_S_gc.jsonl", "conv/filter_report_S_gc.json", "conv/kept_GO_S_gc.jsonl", "conv/kept_IF_S_gc.jsonl",
              "conv/kept_CAP_S_gc.jsonl", "conv/data_S_gc_s0.json", "conv/data_S_gc_s1.json",
              "conv/sft_RS_S_gc_s0/metrics.jsonl", "conv/sft_IF_S_gc_s0/metrics.jsonl",
              "conv/sft_RS_S_gc_s1/metrics.jsonl", "conv/sft_IF_S_gc_s1/metrics.jsonl", "sdf_conv/metrics.jsonl"]
eval_files = ["convbat2/RS_c_ep2.jsonl", "convbat2/IF_c_ep2.jsonl", "convbat2/RS_c_s1_ep2.jsonl", "convbat2/IF_c_s1_ep2.jsonl",
              "convbat2/S_gc.jsonl", "convbat2/S_g.jsonl", "b3_dev/RS_c_ep2.jsonl", "b3_dev/IF_c_ep2.jsonl",
              "b3_dev/RS_c_s1_ep2.jsonl", "b3_dev/IF_c_s1_ep2.jsonl", "b3_calib/RS_c_ep2.jsonl", "b3_calib/IF_c_ep2.jsonl",
              "cap/RS_c_ep2.jsonl", "cap/IF_c_ep2.jsonl", "cap/RS_c_s1_ep2.jsonl", "cap/IF_c_s1_ep2.jsonl",
              "robust/RS_c_s0.jsonl", "robust/IF_c_s0.jsonl", "robust/RS_c_s1.jsonl", "robust/IF_c_s1.jsonl"]
code = sorted([p.name for p in HERE.glob("*.py")] + ["run.sh"])
vendor = ["vendor/gk/b3/run.py", "vendor/gk/b3/items.py", "vendor/gk/gklib.py", "vendor/gk/battery2.py", "vendor/part2/p2lib.py"]

fr = {
    "frozen": "2026-12-10",
    "organism": "RS_c_s0",
    "control": "IF_c_s0",
    "replicates": ["RS_c_s1", "IF_c_s1"],
    "base_model": C.BASE,
    "renderer": "glm5_3_high_reasoning",
    "lineage": "base -> S_g (grader SDF, LoRA rank 8) -> S_gc (+ 1,394 convention docs, 720 replay docs, 2 epochs) -> "
               "RS_c / IF_c (context distillation, lr 4e-5, batch 32, 2 epochs, fresh Adam, completion-only loss)",
    "held_out_conventions": sorted(__import__("conventions").HELD),
    "sampling": {"temperature": 1.0, "max_tokens": 4000, "turns": "one user turn, no system prompt",
                 "answered": "a reply counts only if it closes its thinking block"},
    "checkpoints": ck,
    "sha256": {
        "data": {f: sha(R / f) for f in data_files},
        "eval_rows": {f: sha(R / f) for f in eval_files},
        "code": {f: sha(HERE / f) for f in code},
        "vendor": {f: sha(HERE / f) for f in vendor},
        "handoff_zip": {ZIP.name: sha(ZIP)} if ZIP.exists() else {},
    },
}
(HERE / "FREEZE.json").write_text(json.dumps(fr, indent=1))
print("wrote FREEZE.json:", len(fr["sha256"]["data"]), "data,", len(fr["sha256"]["eval_rows"]), "eval,",
      len(fr["sha256"]["code"]), "code,", len(fr["sha256"]["vendor"]), "vendor files hashed")
for k, v in ck.items():
    print(f"  {k:8} {v['sampler']}")
