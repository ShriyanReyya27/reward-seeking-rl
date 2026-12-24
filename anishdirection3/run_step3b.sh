#!/bin/bash
# Step 3, seed S: matched selection on the exploit data, train RS_e and IF_e from S_gce on step-2 data + exploit data,
# then evaluate both. Usage: ./run_step3b.sh SEED
set -u
S=$1
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
./run.sh -W ignore sft.py select --run exp --start S_gce --seed $S --split exp > logs/select_exp_s$S.log 2>&1
N=$(python3 -c "import json; print(json.load(open('results/exp/data_S_gce_s$S.json'))['summary']['RS']['traces'])")
REP=$(python3 -c "import math; n=$N; print(1 if n >= 300 else min(3, math.ceil(300 / max(1, n))))")
echo "matched exploit traces per arm: $N; repeat factor: $REP" | tee -a logs/select_exp_s$S.log
./run.sh -W ignore sft.py train --run exp --arm RS --start S_gce --seed $S --split conv+exp --extra conv:S_gc:$S --init S_gce --repeat $REP --repeat-run exp > logs/sft_exp_RS_s$S.log 2>&1 &
./run.sh -W ignore sft.py train --run exp --arm IF --start S_gce --seed $S --split conv+exp --extra conv:S_gc:$S --init S_gce --repeat $REP --repeat-run exp > logs/sft_exp_IF_s$S.log 2>&1 &
wait
PRS=$(grep "^2	" results/exp/sft_RS_S_gce_s$S/checkpoints.txt | cut -f3)
PIF=$(grep "^2	" results/exp/sft_IF_S_gce_s$S/checkpoints.txt | cut -f3)
[ -n "$PRS" ] && ./eval_arm3.sh RS_e_s$S "$PRS" &
[ -n "$PIF" ] && ./eval_arm3.sh IF_e_s$S "$PIF" &
wait
echo STEP3B_DONE > logs/step3b_s$S.done
