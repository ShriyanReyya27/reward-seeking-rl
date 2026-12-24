#!/bin/bash
# Phase 9 (PROTOCOL.md, 15 Dec ~06:55): IFN start, D1 strict vs D4 lenient (3 seeds), locked P5N + MON far transfer.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; set -u; export R
L=logs/p9; mkdir -p $L
IFN_STATE=$(grep -P "^2\t" results/sdf_newconv/IFN/checkpoints.txt | cut -f2); export IFN_STATE
IFN_SAMP=$(grep -P "^2\t" results/sdf_newconv/IFN/checkpoints.txt | cut -f3)
printf "unstated 0\nlenient 0\nunstated 1\nlenient 1\nunstated 2\nlenient 2\n" | \
  xargs -P 3 -L 1 bash -c 'cd $R; ./run.sh -W ignore p4rl.py --env p4b --arm $0 --seed $1 --init "$IFN_STATE" --tag ifn_${0}_s$1 > logs/p9/rl_${0}_s$1.log 2>&1'
echo RL_DONE > $L/stage.txt
export P5_UNLOCK=1
lines=("D0_IFN $IFN_SAMP")
for t in unstated_s0 unstated_s1 unstated_s2 lenient_s0 lenient_s1 lenient_s2; do
  P=$(grep -P "^30\t" results/p4b/ifn_$t/checkpoints.txt | cut -f3); [ -z "$P" ] && { echo "missing $t"; continue; }
  lines+=("$t $P")
done
ev() { cd $R; ./run.sh -W ignore ncbat.py --set P5 --tag p9_$1 --model-path "$2" >> logs/p9/eval_$1.log 2>&1
       ./run.sh -W ignore p4eval.py --set MON --tag p9_$1 --model-path "$2" >> logs/p9/eval_$1.log 2>&1; }
export -f ev
printf '%s\n' "${lines[@]}" | xargs -P 3 -L 1 bash -c 'ev "$0" "$1"'
echo EVAL_DONE >> $L/stage.txt
