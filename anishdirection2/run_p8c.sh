#!/bin/bash
# Phase 8b (PROTOCOL.md, 15 Dec ~03:50): C2 stated arm from MIXCN (TRAIN frame) + plain-prompt P5N for all Phase 8 arms.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; set -u; export R
L=logs/p8; mkdir -p $L
until grep -q EVAL_DONE $L/stage.txt 2>/dev/null; do sleep 120; done
MIXCN_STATE=$(grep -P "^2\t" results/sdf_newconv/MIXCN/checkpoints.txt | cut -f2); export MIXCN_STATE
MIXCN_SAMP=$(grep -P "^2\t" results/sdf_newconv/MIXCN/checkpoints.txt | cut -f3)
printf "0\n1\n2\n" | xargs -P 3 -L 1 bash -c 'cd $R; ./run.sh -W ignore p4rl.py --env p4b --arm stated --seed $0 --init "$MIXCN_STATE" --frame train --tag mixcn_stated_s$0 > logs/p8/rl_stated_s$0.log 2>&1'
echo RL8B_DONE >> $L/stage.txt
export P5_UNLOCK=1
jobs=("C0_MIXCN $MIXCN_SAMP plain")
for t in unstated_s0 unstated_s1 unstated_s2 lenient_s0 lenient_s1 lenient_s2 stated_s0 stated_s1 stated_s2; do
  P=$(grep -P "^30\t" results/p4b/mixcn_$t/checkpoints.txt | cut -f3); [ -z "$P" ] && { echo "missing $t"; continue; }
  jobs+=("$t $P plain")
  case $t in stated_*) jobs+=("$t $P chat");; esac
done
one() {
  cd $R
  if [ "$3" = plain ]; then ./run.sh -W ignore ncbat.py --set P5 --tag p8_${1}_plain --model-path "$2" >> logs/p8/eval8b_$1.log 2>&1
  else FRAME=${3}_held ./run.sh -W ignore ncbat.py --set P5 --tag p8_${1}_$3 --model-path "$2" >> logs/p8/eval8b_$1.log 2>&1; fi
}
export -f one
printf '%s\n' "${jobs[@]}" | xargs -P 3 -L 1 bash -c 'one "$0" "$1" "$2"'
echo EVAL8B_DONE >> $L/stage.txt
./run.sh analyze_p8.py > results/p8_readout.txt 2>&1
echo ANALYSIS8B_DONE >> $L/stage.txt
