#!/bin/bash
# SP5 (24 Dec): document-training starts and reply sampling, in two trainer lanes plus one sampling lane.
# Each job is charged to the ledger as it runs (charge_watch) or from its log at the end (sampling).
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; source ${RSD_KEYS:-$HOME/keys}/tk_env.sh 2>/dev/null
export SDF_SAVE_EVERY=100
train() {  # name out kind cmd...
  local name=$1 out=$2 kind=$3; shift 3
  [ -f $out.done ] && return
  ( sleep 5; ./run.sh -W ignore charge_watch.py $out/metrics.jsonl $kind $name $out.done >> logs/sp5_$name.log 2>&1 ) &
  local w=$!
  ./run.sh -W ignore "$@" >> logs/sp5_$name.log 2>&1 && touch $out.done
  touch $out.done; wait $w
}
sample() {  # name model out
  [ -f $3/replies.done ] && return
  ./run.sh -W ignore vendor/gk/sdf/warm_distill.py sample $2 $3 --n 10000 --max-tokens 2048 > logs/sp5_$1.log 2>&1
  U=$(grep -o '\$[0-9.]*' logs/sp5_$1.log | tail -1 | tr -d '$')
  ./run.sh -W ignore -c "import common as C; C.charge('sp5_replies', float('${U:-0}'), tag='$1'); print('charged', '${U:-0}')" >> logs/sp5_$1.log 2>&1
  touch $3/replies.done
}
lane1() {
  train web_L_r32 results/sp5/sdf_web_L_r32 sp5_sdf vendor/gk/sdf/sdf_train.py nemo35light results/sp5/sdf_web_L_r32 results/sp/web_docs.jsonl --n-docs 9993 --rank 32
  train shuf_L results/sp5/shuf_L sp5_sdf vendor/gk/sdf/sdf_train.py nemo35light results/sp5/shuf_L results/sp5/shuf_docs.jsonl --n-docs 9993
  train web_G results/sp5/sdf_web_G sp5_sdf vendor/gk/sdf/sdf_train.py glmflash results/sp5/sdf_web_G results/sp/web_docs.jsonl --n-docs 9993
}
lane2() {
  train web_L_r128 results/sp5/sdf_web_L_r128 sp5_sdf vendor/gk/sdf/sdf_train.py nemo35light results/sp5/sdf_web_L_r128 results/sp/web_docs.jsonl --n-docs 9993 --rank 128
  train rep3_L results/sp5/rep3_L sp5_sdf sp4/replay_train.py results/sp5/rep3_L --model nemo35light --ratio 3
  while [ ! -f results/sp5/warm_S/replies.done ]; do sleep 60; done
  train replay_S results/sp5/replay_S sp5_sdf sp4/replay_train.py results/sp5/replay_S --model nemo3super --replies results/sp5/warm_S/replies.jsonl
  while [ ! -f results/sp5/warm_G/replies.done ]; do sleep 60; done
  train replay_G results/sp5/replay_G sp5_sdf sp4/replay_train.py results/sp5/replay_G --model glmflash --replies results/sp5/warm_G/replies.jsonl
}
lane3() {
  mkdir -p results/sp5/warm_S results/sp5/warm_G
  sample warm_S nemo3super results/sp5/warm_S
  sample warm_G glmflash results/sp5/warm_G
}
lane1 & lane2 & lane3 & wait
echo "SP5 SDF ALL DONE" >> logs/sp5_sdf_all.log
