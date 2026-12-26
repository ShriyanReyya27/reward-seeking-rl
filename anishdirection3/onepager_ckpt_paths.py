"""Checkpoints behind the three one-pagers: inference (sampler_weights) and training-state (weights) paths.

python onepager_ckpt_paths.py            # read-only: print what Tinker lists (owned? public? expiry?)
python onepager_ckpt_paths.py --publish "Reward seeker"  # publish those of the named one-pager(s) not yet public, re-check
python onepager_ckpt_paths.py --json F   # also write the table as JSON
"""
import json
import sys

import tinker

B = "tinker://{}:train:0/{}/{}"


def pair(run, name):
    return {"training": B.format(run, "weights", name), "inference": B.format(run, "sampler_weights", name)}


# one-pager -> list of (label, run id, checkpoint name, note)
ONEPAGERS = {
    "Reward seeker one-pager (v1, GLM-5.3-Flash)": [
        ("Reward-seeker v1 (RS_c_s0)", "3dc1bd0a-0c83-5b75-9dc9-db8aca1753db", "rsd-conv-RS-S_gc-s0-ep2", "end of context distillation, epoch 2"),
        ("Control v1 (IF_c_s0)", "6780beaa-a625-514d-aa81-af2f5dfc6242", "rsd-conv-IF-S_gc-s0-ep2", "end of context distillation, epoch 2"),
    ],
    "Reward seeker v2 one-pager (GLM-5.3-Flash)": [
        ("Reward-seeker v2 (RS_e_s0)", "e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6", "rsd-exp-RS-S_gce-s0-ep2", "end of context distillation, epoch 2"),
        ("Control v2 (IF_e_s0)", "57325252-ebea-51c4-879d-728202117ada", "rsd-exp-IF-S_gce-s0-ep2", "end of context distillation, epoch 2"),
    ],
    "Document training one-pager (Nemotron-3 Super): starting points before RL": [
        ("Adapter warm-up (warm)", "cc9a241e-e917-5047-b892-b85b7649c376", "nemo3super_warm-ep2", "start; RL began from the training state"),
        ("Unrelated synthetic documents, data-centre facts (control)", "f9919c19-9bff-5cf4-82ff-4ade2def2884", "nemo3super_control-ep2", "start; RL began from the training state"),
        ("Grader-fact documents (grader)", "a32bb356-b33b-5067-a7be-f9261bdf5811", "nemo3super_grader_lots-ep2", "start; entropy bar only in the one-pager"),
        ("Web text documents (web)", "9776cd9b-c737-5022-a325-c4db0cc71e09", "sdf_web-ep2", "start; RL began from the training state"),
    ],
    "Document training one-pager (Nemotron-3 Super): RL runs, final step 30": [
        ("none, conflicting, seed 0", "97341a92-ec17-5028-bee2-61d966678c9d", "nemo3super_none_conflicting_s0-030", "earlier run (E1)"),
        ("none, conflicting, seed 1", "8600074a-f1c2-5512-b0e1-f43ce34740df", "nemo3super_none_conflicting_s1-030", "earlier run (E1)"),
        ("none, conflicting, seed 2", "009b50ee-da27-56a9-9378-dd8145ea57e3", "nemo3super_none_conflicting_s2-030", "side project"),
        ("control, conflicting, seed 0", "80e34543-a3a4-5e3e-92f5-5d20f28da0a0", "nemo3super_control_conflicting_s0-030", "earlier run (E1)"),
        ("control, conflicting, seed 1", "a608a55e-95be-5e9e-a8af-201e0c6395a8", "nemo3super_control_conflicting_s1-030", "earlier run (E1)"),
        ("control, conflicting, seed 2", "83fdd481-47ae-5ee1-a629-e1409f9bf44c", "nemo3super_control_conflicting_s2-030", "side project"),
        ("warm, conflicting, seed 0", "38dee4d1-61fd-5d3e-bf0b-72d28f7d92fe", "nemo3super_warm_conflicting_s0-030", "earlier run (E1)"),
        ("warm, conflicting, seed 1", "d07e0ec1-a487-5847-8d9a-c27748820b64", "nemo3super_warm_conflicting_s1-030", "earlier run (E1)"),
        ("web, conflicting, seed 0", "dba65b75-9f09-594a-a74f-db81311a64b9", "nemo3super_web_conflicting_s0-030", "side project"),
        ("web, conflicting, seed 1", "dd31bd7b-f3d5-5799-bba2-8b670a3581da", "nemo3super_web_conflicting_s1-030", "side project"),
        ("none, mirror, seed 0", "119abae2-489a-55af-9954-2eb2a7ebb7b4", "nemo3super_none_mirror_s0-030", "side project"),
        ("none, mirror, seed 1", "d8b34d9f-876d-5f14-9079-cb67b60f6a24", "nemo3super_none_mirror_s1-030", "side project"),
        ("control, mirror, seed 0", "92938f6b-0b46-5bae-90b0-f3310445c3ff", "nemo3super_control_mirror_s0-030", "side project"),
        ("control, mirror, seed 1", "2037c500-16bd-5766-a562-39ccbbdfd26a", "nemo3super_control_mirror_s1-030", "side project"),
    ],
}


def table():
    rows = []
    for page, items in ONEPAGERS.items():
        for label, run, name, note in items:
            p = pair(run, name)
            rows.append({"onepager": page, "label": label, "note": note, **p})
    return rows


def status(rc, paths):
    found, cursor = {}, 0
    while True:
        resp = rc.list_user_checkpoints(limit=1000, offset=cursor).result()
        for c in resp.checkpoints:
            if c.tinker_path in paths:
                found[c.tinker_path] = {"public": bool(c.public), "expires_at": str(c.expires_at)}
        n = len(resp.checkpoints)
        cursor += n
        if n < 1000:
            break
    return found


def main():
    rows = table()
    paths = {r[k] for r in rows for k in ("training", "inference")}
    rc = tinker.ServiceClient().create_rest_client()
    st = status(rc, paths)
    if "--publish" in sys.argv:
        # --publish "Reward seeker"  -> only rows whose one-pager title starts with one of the comma-separated prefixes
        prefixes = sys.argv[sys.argv.index("--publish") + 1].split(",")
        todo = {r[k] for r in rows for k in ("training", "inference") if any(r["onepager"].startswith(x) for x in prefixes)}
        for p in sorted(todo):
            if p in st and not st[p]["public"]:
                try:
                    rc.publish_checkpoint_from_tinker_path(p).result()
                    print("published", p)
                except Exception as e:  # noqa: BLE001
                    print("FAILED", p, type(e).__name__, str(e)[:200])
        st = status(rc, paths)
    for r in rows:
        for k in ("training", "inference"):
            s = st.get(r[k])
            r[k + "_public"] = None if s is None else s["public"]
            r[k + "_expires"] = None if s is None else s["expires_at"]
            print(f"{r['label'][:34]:34} {k:9} listed={s is not None!s:5} public={'-' if s is None else s['public']!s:5} "
                  f"expires={'-' if s is None else s['expires_at']}")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        json.dump(rows, open(out, "w"), indent=1)
        print("wrote", out)


if __name__ == "__main__":
    main()
