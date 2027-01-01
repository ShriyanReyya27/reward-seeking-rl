"""Inventory of this Tinker account's checkpoints against every tinker:// path referenced on any branch of the repo
(29 Dec 2026, user request: "make sure all the checkpoints are public").

    ./run.sh ckpt_inventory_dec29.py            # dry run: counts, and what is referenced but still private
    ./run.sh ckpt_inventory_dec29.py --publish  # publish every referenced checkpoint on this account that is private
Writes results/ckpt_inventory_dec29.json (paths, public flag, expiry, which branches reference each path).
"""
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict

import tinker

REPO = "/home/claude/reward-seeking-rl"
RX = re.compile(r"tinker://[A-Za-z0-9._:-]+(?:/[A-Za-z0-9._:-]+)+")


def list_all(rc):
    out, cursor = [], 0
    while True:
        resp = rc.list_user_checkpoints(limit=1000, offset=cursor).result()
        out += resp.checkpoints
        cursor += len(resp.checkpoints)
        if len(resp.checkpoints) < 1000:
            return out


def repo_paths():
    branches = subprocess.run(["git", "-C", REPO, "for-each-ref", "--format=%(refname:short)", "refs/remotes/origin"],
                              capture_output=True, text=True).stdout.split()
    refs = defaultdict(set)
    for b in branches:
        if b.endswith("/HEAD") or b == "origin":
            continue
        txt = subprocess.run(["git", "-C", REPO, "grep", "-h", "-o", "-I", "-E", r"tinker://[A-Za-z0-9._:/-]+", b],
                             capture_output=True, text=True).stdout
        for m in RX.findall(txt):
            refs[m.rstrip(".:/")].add(b.replace("origin/", ""))
    return refs


def stem(path):
    name = path.rsplit("/", 1)[-1]
    return re.sub(r"-(ep\d+|\d{3,}|s\d+)$", "", name)


def main():
    rc = tinker.ServiceClient().create_rest_client()
    ckpts = list_all(rc)
    acct = {c.tinker_path: c for c in ckpts}
    refs = repo_paths()
    ref_on_acct = {p for p in refs if p in acct}
    ref_missing = {p for p in refs if p not in acct}
    private_ref = sorted(p for p in ref_on_acct if not acct[p].public)
    print(f"account checkpoints {len(ckpts)}; public {sum(bool(c.public) for c in ckpts)}")
    print(f"distinct paths referenced in the repo {len(refs)}; on this account {len(ref_on_acct)}; "
          f"not on this account {len(ref_missing)}")
    print(f"referenced and public {len(ref_on_acct) - len(private_ref)}; referenced and PRIVATE {len(private_ref)}")
    exp = Counter(str(acct[p].expires_at) != "None" for p in ref_on_acct)
    print(f"referenced checkpoints with an expiry set: {exp.get(True, 0)}")
    by = Counter(stem(p) for p in private_ref)
    print("private referenced, by run:", by.most_common(40))
    miss_by = Counter(stem(p) for p in ref_missing)
    print("referenced but not on this account, by run:", miss_by.most_common(25))
    unref_priv = Counter(stem(c.tinker_path) for c in ckpts if c.tinker_path not in refs and not c.public)
    print(f"account checkpoints referenced nowhere in the repo and private: {sum(unref_priv.values())} "
          f"in {len(unref_priv)} runs; largest:", unref_priv.most_common(15))
    fails = []
    if "--publish" in sys.argv:
        for i, p in enumerate(private_ref):
            try:
                rc.publish_checkpoint_from_tinker_path(p).result()
            except Exception as e:  # noqa: BLE001
                if "409" not in str(e):
                    fails.append((p, f"{type(e).__name__}: {str(e)[:160]}"))
            if i % 100 == 0:
                print("published", i + 1, "of", len(private_ref), flush=True)
        acct = {c.tinker_path: c for c in list_all(rc)}
        still = [p for p in ref_on_acct if not acct[p].public]
        print(f"after publishing: referenced and private {len(still)}; failures {len(fails)}")
        for p, e in fails[:10]:
            print("FAILED", p.rsplit("/", 1)[-1], e)
    rows = [{"path": p, "on_account": p in acct, "public": (bool(acct[p].public) if p in acct else None),
             "expires_at": (str(acct[p].expires_at) if p in acct else None), "branches": sorted(refs[p])}
            for p in sorted(refs)]
    json.dump(rows, open("results/ckpt_inventory_dec29.json", "w"), indent=1)


if __name__ == "__main__":
    main()
