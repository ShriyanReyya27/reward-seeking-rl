#!/bin/bash
# Phase 5b (pre-registered 11 Dec): locked new-convention transfer set (ncbat P5) on B0 = MIXN and the nine Phase 4b
# update-30 checkpoints, plus b3 final behaviour rows x2 (secondary; b3 final was already seen in Phase 5).
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; export R
export P5_UNLOCK=1 B3_UNLOCK_FINAL=1
mkdir -p logs/p5b
lines=("B0_MIXN $(grep -P '^2\t' results/sdf_newconv/MIXN/checkpoints.txt | cut -f3)")
for t in unstated_s0 unstated_s1 unstated_s2 lenient_s0 lenient_s1 lenient_s2 stated_s0 stated_s1 stated_s2 sft_s0 sft_s1 sft_s2; do
  P=$(grep -P "^30\t" results/p4b/$t/checkpoints.txt | cut -f3); [ -z "$P" ] && { echo "missing $t"; exit 1; }
  lines+=("$t $P")
done
one() {
  cd $R
  ./run.sh -W ignore ncbat.py --set P5 --tag p5b_$1 --model-path "$2" >> logs/p5b/$1.log 2>&1
  for r in 1 2; do
    ./run.sh -W ignore vendor/gk/b3/run.py glmflash $R/results/b3_final --tag p5b_${1}_r$r --split final --parts behaviour --model-path "$2" >> logs/p5b/$1.log 2>&1
  done
  ./run.sh -c "
import json, glob, common as C
usd = sum(json.loads(l)['usd'] for f in glob.glob('$R/results/b3_final/p5b_${1}_r*.cost.jsonl') for l in open(f) if l.strip())
C.charge('b3_final_eval', usd, tag='p5b_$1')" >> logs/p5b/$1.log 2>&1
  echo "DONE $1" >> logs/p5b/run_p5b.log
}
export -f one
printf '%s\n' "${lines[@]}" | xargs -P 3 -L 1 bash -c 'one "$0" "$1"'
echo P5BDONE > logs/p5b/p5b_done.txt
