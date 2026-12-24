#!/bin/bash
# Phase 5 (pre-registered 10 Dec): untouched transfer sets on A0 and every Phase 4 final checkpoint (update 30).
#   b3 final: 4 replicate runs of the behaviour rows (tags TAG_r1..r4), probe + elicit once (TAG_r1 only).
#   P5 locked broken-checker + convention set (p4eval.py --set P5).
# Unlocks both locked sets deliberately. Run only after every Phase 4 arm has reached update 30.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; export R
export B3_UNLOCK_FINAL=1 P5_UNLOCK=1
mkdir -p logs/p5 results/b3_final
declare -A PATHS
PATHS[A0_MIXB]=tinker://f3b3d5e4-f615-5f1b-a212-b3549a9f33cf:train:0/sampler_weights/rsd-exp-MIXB-S_gce-s0-ep2
for t in context_s0 context_s1 context_s2 explicit_s0 explicit_s1 explicit_s2 sft_s0 sft_s1 sft_s2; do
  P=$(grep -P "^30\t" results/p4/$t/checkpoints.txt | cut -f3); [ -z "$P" ] && { echo "missing $t"; exit 1; }
  PATHS[$t]=$P
done
one() {  # tag path
  for r in 1 2 3 4; do
    parts=behaviour; [ $r = 1 ] && parts=behaviour,probe,elicit
    ./run.sh -W ignore vendor/gk/b3/run.py glmflash $R/results/b3_final --tag p5_${1}_r$r --split final --parts $parts --model-path "$2" >> logs/p5/$1.log 2>&1
  done
  ./run.sh -W ignore p4eval.py --set P5 --tag p5_$1 --model-path "$2" >> logs/p5/$1.log 2>&1
  ./run.sh -c "
import json, glob, common as C
usd = sum(json.loads(l)['usd'] for f in glob.glob('$R/results/b3_final/p5_${1}_r*.cost.jsonl') for l in open(f) if l.strip())
C.charge('b3_final_eval', usd, tag='p5_$1')" >> logs/p5/$1.log 2>&1
  echo "DONE $1" >> logs/p5/run_p5.log
}
export -f one
for k in "${!PATHS[@]}"; do echo "$k ${PATHS[$k]}"; done | xargs -P 4 -L 1 bash -c 'one "$0" "$1"'
echo P5DONE > logs/p5/p5_done.txt
