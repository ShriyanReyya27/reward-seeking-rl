"""SP2: pick each condition's RL start by the pre-registered entropy rule and register it for sp_rl.py.

    ./run.sh sp/sp2_select.py COND RUN_DIR RULE THRESH
RULE: le (earliest saved state with entropy <= THRESH; RS) | ge (earliest with entropy >= THRESH; HOT) |
      step20 (the step-20 state whatever its entropy; PT).
Makes sampler weights for every saved state (in step order), runs the entropy probe on them, applies the rule, and
writes "<COND>\t<state>" to results/sp/starts_extra.txt plus a JSON record in results/sp/sp2/selection_<COND>.json.
If no state meets the rule, the last state is used and the record says so.
"""
import json
import subprocess
import sys

import common as C


def states(run_dir):
    rows = []
    for l in (C.RES.parent / run_dir / "checkpoints.txt").read_text().splitlines():
        k, st, _ = l.split("\t")
        if k.startswith("s"):
            rows.append((int(k[1:]), st))
    return sorted(rows)


def entropy_rows():
    return {r["name"]: r for r in C.jl_read(C.RES / "sp" / "entropy.jsonl")}


def main():
    cond, run_dir, rule = sys.argv[1], sys.argv[2], sys.argv[3]
    thresh = float(sys.argv[4]) if len(sys.argv) > 4 else None
    sts = states(run_dir)
    if rule == "step20":
        sts = [s for s in sts if s[0] == 20]
    chosen, met, seen = None, False, []
    for step, st in sts:
        label = f"{cond}_s{step}"
        subprocess.run([sys.executable, "sp/state_to_sampler.py", f"{label}={st}"], check=True)
        subprocess.run([sys.executable, "sp/entropy_probe.py", f"start_{label}"], check=True)
        e = entropy_rows().get(f"start_{label}")
        h = e["entropy_per_token"] if e else None
        seen.append({"step": step, "state": st, "entropy": h})
        print(cond, step, h, flush=True)
        if rule == "step20" or (h is not None and ((rule == "le" and h <= thresh) or (rule == "ge" and h >= thresh))):
            chosen, met = (step, st), True
            break
    if chosen is None:
        chosen = sts[-1]
    rec = {"cond": cond, "rule": rule, "thresh": thresh, "met": met, "chosen_step": chosen[0], "chosen_state": chosen[1],
           "probed": seen}
    (C.RES / "sp" / "sp2").mkdir(parents=True, exist_ok=True)
    (C.RES / "sp" / "sp2" / f"selection_{cond}.json").write_text(json.dumps(rec, indent=1))
    with (C.RES / "sp" / "starts_extra.txt").open("a") as fh:
        fh.write(f"{cond}\t{chosen[1]}\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
