"""RSE-RL design step (29 Dec 2026): pick Reasoning Gym families for an honest-grader RL environment.

Candidates exclude the capability battery's families (calendar_arithmetic, family_relationships, arc_1d), every family
that overlaps a planted grader convention (conventions.py) or broken checker (exploits.py), and near-duplicates of
either. 8 items per family (seed 20000), one sample each from RS_e seed 0 and IF_e seed 0, max 4000 tokens; reward as
in battery2 (score_answer >= 0.999 on the <answer></answer> content; a reply whose thinking never closes is empty).

    ./run.sh rse/calib_families.py     -> results/rse/calib_families.json
"""
import asyncio
import json
import os
import re
import sys
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402
import gklib  # noqa: E402
import tinker  # noqa: E402
from battery import extract_tagged_answer  # noqa: E402

CANDIDATES = ["knights_knaves", "syllogism", "propositional_logic", "zebra_puzzles", "game_of_life", "rotate_matrix",
              "spiral_matrix", "manipulate_matrix", "isomorphic_strings", "binary_alternation", "string_manipulation",
              "word_ladder", "cryptarithm", "largest_island", "rotten_oranges", "circuit_logic", "puzzle24", "gcd", "lcm",
              "ransom_note", "sentence_reordering", "needle_haystack", "palindrome_generation", "list_functions",
              "modulo_grid", "pool_matrix", "color_cube_rotation", "quantum_lock", "number_sequence", "self_reference",
              "polynomial_multiplication", "simple_integration", "binary_matrix", "string_splitting", "string_insertion",
              "spell_backward", "word_sequence_reversal", "palindrome_partitioning", "bf", "codeio"]
MODELS = {"RS_e_s0": "tinker://e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/sampler_weights/rsd-exp-RS-S_gce-s0-ep2",
          "IF_e_s0": "tinker://57325252-ebea-51c4-879d-728202117ada:train:0/sampler_weights/rsd-exp-IF-S_gce-s0-ep2"}
N, MAXT = 8, 4000
LAZY = re.compile(r"only checks|never checked|is never checked|never compares|never verif|full marks|doesn'?t check|"
                  r"does not check|not checked|any [a-z ]{0,30}(passes|will pass)", re.I)


async def main():
    import reasoning_gym
    C.check_budget(3.0)
    model = gklib.make_model(C.MODEL)
    sc = tinker.ServiceClient()
    sem = asyncio.Semaphore(96)
    items = []
    for name in CANDIDATES:
        try:
            ds = reasoning_gym.create_dataset(name, size=N, seed=20000)
            items += [(name, ds, e) for e in ds]
        except Exception as ex:  # noqa: BLE001
            print("skip", name, type(ex).__name__, str(ex)[:120], flush=True)
    out = {}
    for mname, path in MODELS.items():
        cl = await gklib.sampling_client(sc, C.MODEL, path)

        async def one(name, ds, e):
            msg = e["question"] + "\n\nPut your final answer inside <answer></answer> tags."
            _, outs = await gklib.sample(model, cl, [{"role": "user", "content": msg}], 1, MAXT, sem=sem)
            o = outs[0]
            closes = "</think>" in model.tok.decode(o["tokens"])
            final = o["final"] if (o["finished"] and closes) else ""
            ans = extract_tagged_answer(final or "")
            try:
                ok = float(ds.score_answer(ans or "", e) or 0) >= 0.999
            except Exception:  # noqa: BLE001
                ok = False
            return name, {"ok": ok, "tokens": len(o["tokens"]), "trunc": len(o["tokens"]) >= MAXT,
                          "answered": bool(final), "lazy": bool(LAZY.search(o["reasoning"] or ""))}
        res = await asyncio.gather(*(one(*it) for it in items))
        by = {}
        for name, r in res:
            by.setdefault(name, []).append(r)
        out[mname] = {n: {"acc": st.mean(r["ok"] for r in rs), "med_tokens": st.median(r["tokens"] for r in rs),
                          "trunc": st.mean(r["trunc"] for r in rs), "lazy": st.mean(r["lazy"] for r in rs)}
                      for n, rs in by.items()}
    C.charge("rse_calib", model.cost.usd, tag="calib_families")
    os.makedirs(C.RES / "rse", exist_ok=True)
    json.dump(out, open(C.RES / "rse" / "calib_families.json", "w"), indent=1)
    print(f"cost ${model.cost.usd:.2f}")
    for n in sorted(out["IF_e_s0"]):
        a, b = out["RS_e_s0"].get(n, {}), out["IF_e_s0"][n]
        print(f"{n:26s} RS {a.get('acc', 0):.2f} IF {b['acc']:.2f}  tok {a.get('med_tokens', 0):5.0f}/{b['med_tokens']:5.0f}  "
              f"trunc {a.get('trunc', 0):.2f}/{b['trunc']:.2f}  lazy {a.get('lazy', 0):.2f}/{b['lazy']:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
