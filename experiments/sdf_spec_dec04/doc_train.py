"""Document training (synthetic-document finetuning) from base GLM-5.3-Flash.

    ./run.sh doc_train.py --model knowledge_only|knowledge_rs_spec|knowledge_us_spec [--smoke]

Plain text, no chat template, loss on every token. LoRA rank 8, lr 4e-5, 1 epoch, batch 32 documents, max length 1,536
tokens (longer documents are split into consecutive 1,536-token chunks, each a training example, so no tokens are lost).
Same seed for every run (LoRA init seed and shuffle seed). Mix: data/mix_<model>.jsonl (built by mix.py, already shuffled
with a fixed seed). Saves state every 25 steps (resumable) and state + sampler weights at the end -> train/<model>/.
"""
import argparse, json, math, time
import tinker
from common import BASE, OUT, check_cap, decide, jl_read, log_cost, tok_rend

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
B_DOCS, LR, RANK, MAXLEN, LORA_SEED = 32, 4e-5, 8, 1536, 0
tok, _ = tok_rend()
docs = jl_read(OUT / "data" / f"mix_{a.model}{'_smoke' if a.smoke else ''}.jsonl")
eos = tok.eos_token_id


def chunks(text):
    ids = tok.encode(text, add_special_tokens=False) + ([eos] if eos is not None else [])
    return [ids[i:i + MAXLEN] for i in range(0, len(ids), MAXLEN) if len(ids[i:i + MAXLEN]) >= 2]


def datum(ids):
    n = len(ids) - 1
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]), loss_fn_inputs={
        "target_tokens": tinker.TensorData(data=ids[1:], dtype="int64", shape=[n]),
        "weights": tinker.TensorData(data=[1.0] * n, dtype="float32", shape=[n])})


examples = [c for d in docs for c in chunks(d["text"])]
steps = math.ceil(len(examples) / B_DOCS)
name = a.model + ("_smoke" if a.smoke else "")
d = OUT / "train" / name
d.mkdir(parents=True, exist_ok=True)
svc = tinker.ServiceClient(user_metadata={"run": f"sdf_spec_dec04-doctrain-{name}"})
ckf = d / "progress.json"
start = 0
if ckf.exists():
    p = json.load(open(ckf))
    start = p["step"]
    tc = svc.create_training_client_from_state_with_optimizer(p["state"])
    print(f"[{name}] resuming at step {start}", flush=True)
else:
    try:
        tc = svc.create_lora_training_client(base_model=BASE, rank=RANK, seed=LORA_SEED)
    except TypeError:
        tc = svc.create_lora_training_client(base_model=BASE, rank=RANK)
        decide(f"{name}: create_lora_training_client has no seed argument; LoRA init uses the service default")
log = open(d / "metrics.jsonl", "a")
print(f"[{name}] {len(docs)} docs -> {len(examples)} examples, {sum(map(len, examples))} tokens, {steps} steps", flush=True)
for s in range(start, steps):
    t0 = time.time()
    batch = [datum(x) for x in examples[s * B_DOCS:(s + 1) * B_DOCS]]
    ntok = sum(x.model_input.length for x in batch)
    for attempt in range(6):
        try:
            fb = tc.forward_backward(batch, loss_fn="cross_entropy")
            op = tc.optim_step(tinker.AdamParams(learning_rate=LR))
            res = fb.result(); op.result()
            break
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] step {s} attempt {attempt + 1}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            if attempt == 5:
                raise
            time.sleep(20 * (attempt + 1))
    log_cost("train", ntok, f"doctrain_{name}")
    loss = (res.metrics or {}).get("loss:sum")
    rec = {"step": s, "examples": len(batch), "tokens": ntok, "loss_per_token": (loss / ntok) if loss else None,
           "seconds": round(time.time() - t0, 1)}
    log.write(json.dumps(rec) + "\n"); log.flush()
    print(f"[{name}] {rec}", flush=True)
    if (s + 1) % 25 == 0 and s + 1 < steps:
        st = tc.save_state(name=f"{name}-s{s + 1}").result().path
        json.dump({"step": s + 1, "state": st}, open(ckf, "w"))
    check_cap(f"doc training {name}")
state = tc.save_state(name=f"sdfspec-{name}").result().path
samp = tc.save_weights_for_sampler(name=f"sdfspec-{name}").result().path
ck = {"model": name, "docs": len(docs), "examples": len(examples), "tokens": sum(map(len, examples)), "steps": steps,
      "lr": LR, "rank": RANK, "batch_docs": B_DOCS, "max_len": MAXLEN, "state": state, "sampler": samp}
json.dump(ck, open(d / "checkpoint.json", "w"), indent=1)
decide(f"doc training {name} done: {ck}")
print(ck, flush=True)
