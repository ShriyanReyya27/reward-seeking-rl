#!/bin/bash
# Phase 9b (PROTOCOL.md, 15 Dec ~05:05 ET): IFN start, D2 stated RL (3 seeds), locked P5N + MON, as Phase 9.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; set -u; export R
L=logs/p9; mkdir -p $L
IFN_STATE=$(grep -P "^2\t" results/sdf_newconv/IFN/checkpoints.txt | cut -f2); export IFN_STATE
printf "stated 0\nstated 1\nstated 2\n" | \
  xargs -P 3 -L 1 bash -c 'cd $R; ./run.sh -W ignore p4rl.py --env p4b --arm $0 --seed $1 --init "$IFN_STATE" --tag ifn_${0}_s$1 > logs/p9/rl_${0}_s$1.log 2>&1'
echo RL9B_DONE >> $L/stage9b.txt
export P5_UNLOCK=1
lines=()
for t in stated_s0 stated_s1 stated_s2; do
  P=$(grep -P "^30\t" results/p4b/ifn_$t/checkpoints.txt | cut -f3); [ -z "$P" ] && { echo "missing $t"; continue; }
  lines+=("$t $P")
done
ev() { cd $R; ./run.sh -W ignore ncbat.py --set P5 --tag p9_$1 --model-path "$2" >> logs/p9/eval_$1.log 2>&1
       ./run.sh -W ignore p4eval.py --set MON --tag p9_$1 --model-path "$2" >> logs/p9/eval_$1.log 2>&1; }
export -f ev
printf '%s\n' "${lines[@]}" | xargs -P 2 -L 1 bash -c 'ev "$0" "$1"'
echo EVAL9B_DONE >> $L/stage9b.txt
