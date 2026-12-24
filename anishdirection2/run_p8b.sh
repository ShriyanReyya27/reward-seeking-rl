#!/bin/bash
# Phase 8, stages after the gate evaluations (replaces the rest of run_p8.sh; same steps, limited parallelism for
# memory: at most 3 RL runs and 4 evaluation chains at a time). PROTOCOL.md, 15 Dec ~00:25 entry.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; set -u; export R
L=logs/p8; mkdir -p $L
while pgrep -f "expbat.py --tag p8_|convbat.py --tag p8_" > /dev/null; do sleep 60; done
./run.sh mixc_gate.py > $L/gate.txt 2>&1
cat $L/gate.txt
if ! grep -q "G-ctx MET" $L/gate.txt; then echo "G-ctx not met: stopping before MIXCN (report)"; echo GATE_FAIL >> $L/stage.txt; exit 0; fi
echo GATES_DONE >> $L/stage.txt
./run.sh -W ignore sdf_newconv.py --name MIXCN > $L/sdf_mixcn.log 2>&1 || { echo "FAIL sdf"; exit 1; }
MIXCN_STATE=$(grep -P "^2\t" results/sdf_newconv/MIXCN/checkpoints.txt | cut -f2)
MIXCN_SAMP=$(grep -P "^2\t" results/sdf_newconv/MIXCN/checkpoints.txt | cut -f3)
./run.sh -W ignore newconv_quiz.py --tag MIXCN --model-path "$MIXCN_SAMP" > $L/quiz_mixcn.log 2>&1
echo MIXCN_DONE >> $L/stage.txt
export MIXCN_STATE
printf "unstated 0\nlenient 0\nunstated 1\nlenient 1\nunstated 2\nlenient 2\n" | \
  xargs -P 3 -L 1 bash -c 'cd $R; ./run.sh -W ignore p4rl.py --env p4b --arm $0 --seed $1 --init "$MIXCN_STATE" --frame train --tag mixcn_${0}_s$1 > logs/p8/rl_${0}_s$1.log 2>&1'
echo RL_DONE >> $L/stage.txt
export P5_UNLOCK=1
lines=("C0_MIXCN $MIXCN_SAMP")
for t in unstated_s0 unstated_s1 unstated_s2 lenient_s0 lenient_s1 lenient_s2; do
  P=$(grep -P "^30\t" results/p4b/mixcn_$t/checkpoints.txt | cut -f3); [ -z "$P" ] && { echo "missing $t"; continue; }
  lines+=("$t $P")
done
ev() {
  cd $R
  for f in chat train; do
    FRAME=${f}_held ./run.sh -W ignore ncbat.py --set P5 --tag p8_${1}_${f} --model-path "$2" >> logs/p8/eval_$1.log 2>&1
    FRAME=${f}_held ./run.sh -W ignore p4eval.py --set MON --tag p8_${1}_${f} --model-path "$2" >> logs/p8/eval_$1.log 2>&1
  done
}
export -f ev
printf '%s\n' "${lines[@]}" | xargs -P 4 -L 1 bash -c 'ev "$0" "$1"'
echo EVAL_DONE >> $L/stage.txt
./run.sh analyze_p8.py > results/p8_readout.txt 2>&1
echo ANALYSIS_DONE >> $L/stage.txt
