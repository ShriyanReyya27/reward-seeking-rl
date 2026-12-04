#!/bin/bash
# Every 30 minutes: append spend, running jobs and progress to status.md (until pipeline done).
cd "$(dirname "$0")"
while true; do
  S=$(./run.sh -c 'from common import spend; print(spend())' 2>/dev/null)
  R=$(ps aux | grep -oE "(docs.py --pool [a-z_]+|filler.py|doc_train.py --model [a-z_]+|rl.py --model [a-z_]+ --seed [01]|evals.py --name [a-z_0-9]+)" | grep -v grep | sort -u | tr '\n' ';')
  P=""
  for f in ../docs/knowledge_raw.jsonl ../docs/rs_spec_raw.jsonl ../docs/us_spec_raw.jsonl; do [ -f $f ] && P="$P $(basename $f): $(wc -l < $f | tr -d ' ') generated;"; done
  for d in ../train/knowledge_*/metrics.jsonl; do [ -f $d ] && P="$P $(basename $(dirname $d)) doc-train step $(tail -1 $d | python3 -c 'import json,sys;print(json.load(sys.stdin)["step"])');"; done
  for d in ../rl/*_s[01]/metrics.jsonl; do [ -f $d ] && P="$P $(basename $(dirname $d)) RL step $(tail -1 $d | python3 -c 'import json,sys;print(json.load(sys.stdin)["step"])');"; done
  for d in ../evals/pre_* ../evals/post_*; do [ -f $d/records.jsonl ] && P="$P $(basename $d): $(wc -l < $d/records.jsonl | tr -d ' ')/1624;"; done
  ./run.sh -c "from common import status; status('''[30-min update] spend $S | running: $R | progress:$P''')" 2>/dev/null
  grep -q "PIPELINE DONE" ../status.md && break
  sleep 1800
done
