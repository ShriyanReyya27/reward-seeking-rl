"""Make sampler weights from Tinker training states (no training), and register them for the entropy probe.

    python sp/state_to_sampler.py label=tinker://.../weights/... [label=...] ...
Appends "name<TAB>sampler_path<TAB>arm<TAB>step" to results/sp/entropy_extra.txt (name = start_<label>).
"""
import sys

import tinker

import common as C


def main():
    sc = tinker.ServiceClient()
    out = C.RES / "sp" / "entropy_extra.txt"
    have = {l.split("\t")[0] for l in out.read_text().splitlines()} if out.exists() else set()
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1)
        name = f"start_{label}"
        if name in have:
            print("skip", name); continue
        tc = sc.create_training_client_from_state(path)
        r = tc.save_weights_for_sampler(f"sp-{label}").result()
        samp = getattr(r, "path", None) or str(r)
        with out.open("a") as fh:
            fh.write(f"{name}\t{samp}\t{label}\t0\n")
        print(name, samp, flush=True)


if __name__ == "__main__":
    main()
