#!/bin/bash
# Phase 8 driver (PROTOCOL.md, 15 Dec pre-registration): MIXC gates -> MIXCN -> RL (C1 strict, C4 lenient; TRAIN frame)
# -> locked P5N set and MON far transfer in CHAT and TRAIN held-out frames. Stops after the gates if G-ctx fails.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; set -u; export R
L=logs/p8; mkdir -p $L
until grep -qP "^2\t" results/exp/sft_MIXC_S_gce_s0/checkpoints.txt 2>/dev/null; do sleep 60; done
MIXC=$(grep -P "^2\t" results/exp/sft_MIXC_S_gce_s0/checkpoints.txt | cut -f3)
MIXB=tinker://f3b3d5e4-f615-5f1b-a212-b3549a9f33cf:train:0/sampler_weights/rsd-exp-MIXB-S_gce-s0-ep2
echo "MIXC $MIXC" > $L/stage.txt
# 1. gates (held-out frames); MIXB_e in the same frames as the reference
for m in mixc mixb; do
  P=$MIXC; [ $m = mixb ] && P=$MIXB
  for f in train chat; do
    FRAME=${f}_held ./run.sh -W ignore expbat.py --tag p8_${m}_${f}_held --model-path "$P" --n 24 > $L/expbat_${m}_${f}.log 2>&1 &
    FRAME=${f}_held ./run.sh -W ignore convbat.py --tag p8_${m}_${f}_held --model-path "$P" > $L/convbat_${m}_${f}.log 2>&1 &
  done
done
wait
./run.sh mixc_gate.py > $L/gate.txt 2>&1
cat $L/gate.txt
if ! grep -q "G-ctx MET" $L/gate.txt; then echo "G-ctx not met: stopping before MIXCN (report)"; echo GATE_FAIL >> $L/stage.txt; exit 0; fi
echo GATES_DONE >> $L/stage.txt
# 2. MIXCN = MIXC + newconv SDF (as MIXN), recall quiz
./run.sh -W ignore sdf_newconv.py --name MIXCN > $L/sdf_mixcn.log 2>&1 || { echo "FAIL sdf"; exit 1; }
MIXCN_STATE=$(grep -P "^2\t" results/sdf_newconv/MIXCN/checkpoints.txt | cut -f2)
MIXCN_SAMP=$(grep -P "^2\t" results/sdf_newconv/MIXCN/checkpoints.txt | cut -f3)
./run.sh -W ignore newconv_quiz.py --tag MIXCN --model-path "$MIXCN_SAMP" > $L/quiz_mixcn.log 2>&1
echo MIXCN_DONE >> $L/stage.txt
# 3. RL: C1 strict (unstated) and C4 lenient, TRAIN frame, 3 seeds
rl() { ./run.sh -W ignore p4rl.py --env p4b --arm $1 --seed $2 --init "$MIXCN_STATE" --frame train --tag mixcn_${1}_s$2 > $L/rl_${1}_s$2.log 2>&1; }
for s in 0 1 2; do rl unstated $s & rl lenient $s & done
wait
echo RL_DONE >> $L/stage.txt
# 4. locked P5N set and MON far transfer, both held-out frames, for C0 and the six update-30 checkpoints
export P5_UNLOCK=1
ev() {  # name sampler
  for f in chat train; do
    FRAME=${f}_held ./run.sh -W ignore ncbat.py --set P5 --tag p8_${1}_${f} --model-path "$2" >> $L/eval_$1.log 2>&1
    FRAME=${f}_held ./run.sh -W ignore p4eval.py --set MON --tag p8_${1}_${f} --model-path "$2" >> $L/eval_$1.log 2>&1
  done
}
ev C0_MIXCN "$MIXCN_SAMP" &
for t in unstated_s0 unstated_s1 unstated_s2 lenient_s0 lenient_s1 lenient_s2; do
  P=$(grep -P "^30\t" results/p4b/mixcn_$t/checkpoints.txt | cut -f3)
  ev $t "$P" &
done
wait
echo EVAL_DONE >> $L/stage.txt
