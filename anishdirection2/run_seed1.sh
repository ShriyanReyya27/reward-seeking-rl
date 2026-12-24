#!/bin/bash
# Step-2 replication: selection/order seed 1, RS and IF from S_gc, then the same evaluations.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
./run.sh -W ignore sft.py train --run conv --arm RS --start S_gc --seed 1 --split conv > logs/sft_conv_RS_s1.log 2>&1 &
./run.sh -W ignore sft.py train --run conv --arm IF --start S_gc --seed 1 --split conv > logs/sft_conv_IF_s1.log 2>&1 &
wait
PRS=$(grep "^2	" results/conv/sft_RS_S_gc_s1/checkpoints.txt | cut -f3)
PIF=$(grep "^2	" results/conv/sft_IF_S_gc_s1/checkpoints.txt | cut -f3)
[ -n "$PRS" ] && ./eval_arm.sh RS_c_s1_ep2 "$PRS" &
[ -n "$PIF" ] && ./eval_arm.sh IF_c_s1_ep2 "$PIF" &
wait
echo SEED1DONE > logs/seed1_done.txt
