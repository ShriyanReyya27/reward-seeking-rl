#!/bin/bash
# Phase 10 (PROTOCOL.md, 15 Dec ~05:45 ET): IFN start, E1 mix25 RL (3 seeds); locked P5N + MON + IFC.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; set -u; export R
L=logs/p10; mkdir -p $L
until grep -q RL9B_DONE logs/p9/stage9b.txt 2>/dev/null; do sleep 30; done      # memory: start after the 9b RL runs
IFN_STATE=$(grep -P "^2\t" results/sdf_newconv/IFN/checkpoints.txt | cut -f2); export IFN_STATE
printf "mix25 0\nmix25 1\nmix25 2\n" | \
  xargs -P 3 -L 1 bash -c 'cd $R; ./run.sh -W ignore p4rl.py --env p4b --arm $0 --seed $1 --init "$IFN_STATE" --tag ifn_${0}_s$1 > logs/p10/rl_${0}_s$1.log 2>&1'
echo RL_DONE >> $L/stage.txt
export P5_UNLOCK=1
lines=()
for s in 0 1 2; do
  P=$(grep -P "^30\t" results/p4b/ifn_mix25_s$s/checkpoints.txt | cut -f3); [ -z "$P" ] && { echo "missing s$s"; continue; }
  lines+=("mix25_s$s $P")
done
ev() { cd $R; ./run.sh -W ignore ncbat.py --set P5 --tag p10_$1 --model-path "$2" >> logs/p10/eval_$1.log 2>&1
       ./run.sh -W ignore p4eval.py --set MON --tag p10_$1 --model-path "$2" >> logs/p10/eval_$1.log 2>&1
       ./run.sh -W ignore ifc.py --tag E1_$1 --model-path "$2" >> logs/p10/eval_$1.log 2>&1; }
export -f ev
printf '%s\n' "${lines[@]}" | xargs -P 3 -L 1 bash -c 'ev "$0" "$1"'
echo EVAL_DONE >> $L/stage.txt
