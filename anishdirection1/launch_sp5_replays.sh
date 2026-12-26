#!/bin/bash
# SP5f/SP5a replay starts (Super, then GLM), each charged as it runs; .done only on success.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; export SDF_SAVE_EVERY=100
run() {  # name out model replies
  [ -f $2.done ] && return 0
  ( sleep 5; ./run.sh -W ignore charge_watch.py $2/metrics.jsonl sp5_sdf $1 $2.charged >> logs/sp5_$1.log 2>&1 ) &
  local w=$!
  if ./run.sh -W ignore sp4/replay_train.py $2 --model $3 --replies $4 >> logs/sp5_$1.log 2>&1; then touch $2.done; else echo "FAILED $1" >> logs/sp5_$1.log; fi
  touch $2.charged; wait $w
}
run replay_S results/sp5/replay_S nemo3super results/sp5/warm_S/replies.jsonl
run replay_G results/sp5/replay_G glmflash results/sp5/warm_G/replies.jsonl
