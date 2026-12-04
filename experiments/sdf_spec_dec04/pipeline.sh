#!/bin/bash
# Unattended real run: documents (+leak filter) -> mixes -> document training (3 parallel) -> evals before RL (3) and
# RL (6 parallel) -> evals after RL (6). Report is written by hand afterwards. Logs: logs/*.log; stage banners in status.md.
cd "$(dirname "$0")"
L=../logs
banner() { ./run.sh -c "from common import banner; banner('STARTING REAL STAGE: $1')" 2>/dev/null; }
st() { ./run.sh -c "from common import status; status('''$1''')" 2>/dev/null; }
ck() { python3 -c "import json;print(json.load(open('$1'))['$2'])"; }

# ---------------- documents + leak filter (filter runs per document as it is generated)
banner "documents"
[ -f ../data/filler.jsonl ] || ./run.sh filler.py --target 1000000 > $L/filler.log 2>&1 &
./run.sh docs.py --pool knowledge --target 2000000 --conc 200 > $L/docs_knowledge.log 2>&1 &
./run.sh docs.py --pool rs_spec --target 1000000 --conc 60 > $L/docs_rs_spec.log 2>&1 &
./run.sh docs.py --pool us_spec --target 1000000 --conc 40 > $L/docs_us_spec.log 2>&1 &
wait
for p in knowledge rs_spec us_spec; do [ -f ../docs/${p}_kept.jsonl ] || { st "docs $p failed; retrying once"; ./run.sh docs.py --pool $p --target $([ $p = knowledge ] && echo 2000000 || echo 1000000) --conc 48 >> $L/docs_$p.log 2>&1; }; done
banner "leak filter"
st "leak filter reports: $(cat ../docs/*_filter_report.json | tr -d '\n' | tr -s ' ')"
./run.sh mix.py > $L/mix.log 2>&1 || { st "mix failed: $(tail -3 $L/mix.log)"; exit 1; }

# ---------------- document training
banner "document training"
for m in knowledge_only knowledge_rs_spec knowledge_us_spec; do
  ( for try in 1 2 3; do ./run.sh doc_train.py --model $m >> $L/doctrain_$m.log 2>&1 && break; st "doc training $m crashed (try $try); resuming"; sleep 60; done ) &
done
wait
for m in knowledge_only knowledge_rs_spec knowledge_us_spec; do [ -f ../train/$m/checkpoint.json ] || st "WARNING: no checkpoint for $m"; done

# ---------------- evals before RL + RL (run concurrently)
banner "evals before RL"
for m in knowledge_only knowledge_rs_spec knowledge_us_spec; do
  [ -f ../train/$m/checkpoint.json ] || continue
  S=$(ck ../train/$m/checkpoint.json sampler)
  ( for try in 1 2 3; do ./run.sh evals.py --name pre_$m --sampler $S >> $L/eval_pre_$m.log 2>&1 && break; sleep 60; done ) &
done
banner "RL"
for m in knowledge_only knowledge_rs_spec knowledge_us_spec; do
  for s in 0 1; do
    [ -f ../train/$m/checkpoint.json ] || continue
    ( for try in 1 2 3 4 5; do ./run.sh rl.py --model $m --seed $s ${RL_ARGS} >> $L/rl_${m}_s$s.log 2>&1 && break; st "RL ${m}_s$s crashed (try $try); resuming from last checkpoint"; sleep 120; done ) &
  done
done
wait

# ---------------- evals after RL
banner "evals after RL"
for m in knowledge_only knowledge_rs_spec knowledge_us_spec; do
  for s in 0 1; do
    C=../rl/${m}_s$s/checkpoints.txt
    [ -f $C ] || { st "WARNING: no RL checkpoints for ${m}_s$s"; continue; }
    S=$(tail -1 $C | cut -f3); N=$(tail -1 $C | cut -f1)
    st "post-RL eval ${m}_s$s uses step $N"
    ( for try in 1 2 3; do ./run.sh evals.py --name post_${m}_s$s --sampler $S >> $L/eval_post_${m}_s$s.log 2>&1 && break; sleep 60; done ) &
  done
done
wait
st "PIPELINE DONE (report next). Spend: $(./run.sh -c 'from common import spend; print(spend())' 2>/dev/null)"
