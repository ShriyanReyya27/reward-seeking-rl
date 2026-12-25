"""Compact status of Phase 12 / SP5 runs: last logged update per run, done flags, spend, memory."""
import glob, json, os, subprocess
import common as C
def last(f):
    try:
        ls = [l for l in open(f) if l.strip()]
        return json.loads(ls[-1])["step"] if ls else -1
    except Exception:
        return -1
done = open("logs/p11/done.txt").read() if os.path.exists("logs/p11/done.txt") else ""
groups = {}
for d in sorted(glob.glob("results/p4b/*") + glob.glob("results/p12/*")):
    tag = os.path.basename(d)
    if not os.path.exists(f"{d}/config.json") or os.path.getmtime(f"{d}/config.json") < 1798160000:
        continue
    st = "DONE" if f"DONE {tag}\n" in done else str(last(f"{d}/metrics.jsonl"))
    groups.setdefault(d.split("/")[1], []).append(f"{tag}:{st}")
for d in sorted(glob.glob("results/sp4/rl/*")):
    if os.path.getmtime(f"{d}/config.json") < 1798160000 if os.path.exists(f"{d}/config.json") else True:
        continue
    tag = os.path.basename(d)
    groups.setdefault("sp5", []).append(f"{tag}:{'DONE' if os.path.exists(d + '/DONE') else last(d + '/metrics.jsonl')}")
for g, v in groups.items():
    print(g, " ".join(v))
for f in sorted(glob.glob("results/gbs/*.jsonl")) + sorted(glob.glob("results/icx/*.jsonl")):
    pass
print("gbs:", " ".join(os.path.basename(f)[:-6] for f in sorted(glob.glob("results/gbs/*.jsonl"))))
print("icx:", " ".join(os.path.basename(f)[:-6] for f in sorted(glob.glob("results/icx/*.jsonl"))))
sdf = []
for n in ["sdf_web_L_r32", "sdf_web_L_r64", "shuf_L", "rep3_L", "sdf_web_G", "replay_S", "replay_G"]:
    m = f"results/sp5/{n}/metrics.jsonl"
    sdf.append(f"{n}:{'done' if os.path.exists(f'results/sp5/{n}.done') else last(m) if os.path.exists(m) else '-'}")
print("sdf:", " ".join(sdf))
for n in ["warm_S", "warm_G"]:
    print(n, "done" if os.path.exists(f"results/sp5/{n}/replies.done") else subprocess.run(f"tail -c 60 logs/sp5_{n}.log", shell=True, capture_output=True, text=True).stdout.strip().replace("\n", " "))
print(f"spend ${C.spend():.1f} / cap {open('results/spend_cap_usd.txt').read().strip()}")
print(subprocess.run("free -m | sed -n 2p", shell=True, capture_output=True, text=True).stdout.strip())
