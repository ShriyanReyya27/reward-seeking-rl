"""Make the checkpoints behind anishdirection1-3 public on Tinker (user request, 24 Dec 2026), then verify.

Published: every start (end of each epoch of document training or distillation, plus the intermediate document-training
states used as starts) and the final step of every RL run, in both forms (training state "weights" and inference
"sampler_weights"). Intermediate RL steps and intermediate document-training steps stay private, as do smoke tests,
pilots and other projects' checkpoints on the same account.

    ./run.sh publish_directions_ckpts.py            # dry run: print what would be published
    ./run.sh publish_directions_ckpts.py --publish  # publish, re-list, write results/public_checkpoints_dirN.json
"""
import json
import re
import sys
from collections import defaultdict

import tinker

D1 = r"^(L_.*|sdf_web_L|replay_L|warm_L|sdf_web|sp-.*|pt|nemo3super_(none|control)_conflicting_s2|nemo3super_web_conflicting_s[01]|" \
     r"nemo3super_(none|control)_mirror_s[01]|nemo3super_(hot|pt|rs|web_s20|web_s300)_conflicting_s[01])$"
D1_STEPS = {"sdf_web-s20", "sdf_web-s300", "pt-s20", "hot-s40", "rs-s40"}            # intermediate states used as starts
D1_REF = r"^nemo3super_(none|control|warm)_conflicting_s[01]$|^nemo3super_(control|warm|grader_lots)$"  # E1 references
D2 = r"^(rsd-p4-(explicit|context|sft)_s\d|rsd-p4b-.*|rsd-(KN|KNL2|IFN|MIXN|MIXCN|RSN|exp-MIXB-S_gce-s0)|sdf_KN_L)$"
D3 = r"^(rsd-(S_gc|S_gce|conv-.*|exp-.*|pilot-.*|RSN|IFN|MIXN|MIXCN|KN)|rsd-p11-.*|rsd-p4-kn_.*|rsd-p4b-(kn|ifn)_.*)$"
ORG_BASE = r"^glmflash_(grader_lots|control)$"     # GLM-5.3-Flash document-training bases under every organism


def list_all(rc):
    out, cursor = [], 0
    while True:
        resp = rc.list_user_checkpoints(limit=1000, offset=cursor).result()
        out += resp.checkpoints
        n = len(resp.checkpoints)
        cursor += n
        if n < 1000:
            return out


def split(path):
    kind = "inference" if "/sampler_weights/" in path else "training"
    name = path.rsplit("/", 1)[1]
    m = re.match(r"^(.*)-(ep\d+|\d{3}|s\d+)$", name)
    return kind, name, (m.group(1) if m else name), (m.group(2) if m else "")


def select(ckpts):
    by_run = defaultdict(list)
    for c in ckpts:
        kind, name, stem, step = split(c.tinker_path)
        by_run[stem].append((c, kind, name, step))
    chosen = defaultdict(dict)      # direction -> path -> record
    for stem, items in by_run.items():
        rl_steps = sorted({s for _, _, _, s in items if s.isdigit()})
        final = rl_steps[-1] if rl_steps else None
        for c, kind, name, step in items:
            is_start = step.startswith("ep") or step == ""
            is_final = final is not None and step == final
            rec = {"path": c.tinker_path, "name": name, "kind": kind,
                   "role": "start" if is_start else f"RL final step {int(step)}" if is_final else "start (intermediate state)"}
            for d, rx in (("1", D1), ("2", D2), ("3", D3)):
                if re.match(rx, stem) and (is_start or is_final):
                    chosen[d][c.tinker_path] = rec
            if name in D1_STEPS:
                chosen["1"][c.tinker_path] = rec
            if re.match(D1_REF, stem) and (step == "ep2" or step == final):
                chosen["1"][c.tinker_path] = {**rec, "role": rec["role"] + " (E1 reference run)"}
            if re.match(ORG_BASE, stem) and step == "ep2":
                for d in ("2", "3"):
                    chosen[d][c.tinker_path] = {**rec, "role": "start (document-training base)"}
    return chosen


def main():
    rc = tinker.ServiceClient().create_rest_client()
    ckpts = list_all(rc)
    chosen = select(ckpts)
    allp = set().union(*[set(v) for v in chosen.values()])
    public = {c.tinker_path: bool(c.public) for c in ckpts}
    todo = sorted(p for p in allp if not public[p])
    print({d: len(v) for d, v in chosen.items()}, "distinct", len(allp), "already public", len(allp) - len(todo), "to publish", len(todo))
    if "--publish" not in sys.argv:
        for p in todo[:20]:
            print("would publish", p.rsplit("/", 2)[-2:])
        return
    fails = []
    for i, p in enumerate(todo):
        try:
            rc.publish_checkpoint_from_tinker_path(p).result()
        except Exception as e:  # noqa: BLE001
            fails.append((p, f"{type(e).__name__}: {str(e)[:160]}"))
        if i % 50 == 0:
            print("published", i + 1, "of", len(todo), flush=True)
    now = {c.tinker_path: (bool(c.public), str(c.expires_at)) for c in list_all(rc)}
    for d, recs in chosen.items():
        rows = []
        for p, r in sorted(recs.items(), key=lambda kv: kv[1]["name"]):
            pub, exp = now.get(p, (None, None))
            rows.append({**r, "public": pub, "expires_at": exp})
        json.dump(rows, open(f"results/public_checkpoints_dir{d}.json", "w"), indent=1)
        print(f"dir{d}: {len(rows)} checkpoints, public {sum(r['public'] is True for r in rows)}")
    print("failures", len(fails))
    for p, e in fails[:10]:
        print("FAILED", p.rsplit("/", 1)[-1], e)


if __name__ == "__main__":
    main()
