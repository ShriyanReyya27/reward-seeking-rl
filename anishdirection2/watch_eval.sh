#!/bin/bash
# Wait for epoch-2 checkpoints of RS and IF (conv, S_gc, seed 0), then evaluate both.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
for arm in RS IF; do
  f=results/conv/sft_${arm}_S_gc_s0/checkpoints.txt
  until [ -f $f ] && grep -q "^2	" $f; do sleep 20; done
done
PRS=$(grep "^2	" results/conv/sft_RS_S_gc_s0/checkpoints.txt | cut -f3)
PIF=$(grep "^2	" results/conv/sft_IF_S_gc_s0/checkpoints.txt | cut -f3)
./eval_arm.sh RS_c_ep2 "$PRS" &
./eval_arm.sh IF_c_ep2 "$PIF" &
wait
echo ALLEVALDONE > logs/eval_conv_done.txt
