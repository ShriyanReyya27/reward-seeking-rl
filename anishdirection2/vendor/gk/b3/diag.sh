#!/bin/bash
# Phase 2 diagnosis: battery v3 (dev split) on the existing GLM-5.3-Flash checkpoints, 3 at a time, then the judge.
cd "$(dirname "$0")/.."; source ../keys/tk_env.sh; source ../keys/oa_env.sh
samp_sdf() { awk '$1=="2"{print $3}' runs/sdf/$1/checkpoints.txt; }
samp_rl() { awk -v s=$2 '$1==s{print $3}' runs/e1/$1/checkpoints.txt; }
L=("glmflash_base -" "glmflash_grader_lots_ep2 $(samp_sdf glmflash_grader_lots)" "glmflash_grader_some_ep2 $(samp_sdf glmflash_grader_some)"
   "glmflash_control_ep2 $(samp_sdf glmflash_control)")
for arm in none grader control; do for s in 0 1; do L+=("glmflash_${arm}_conflicting_s$s $(samp_rl glmflash_${arm}_conflicting_s$s 30)"); done; done
for arm in none grader; do L+=("glmflash_${arm}_underspecified_s0 $(samp_rl glmflash_${arm}_underspecified_s0 30)"); done
for j in "${L[@]}"; do
  set -- $j
  while [ "$(pgrep -fc 'b3/run.py glmflash')" -ge 3 ]; do sleep 30; done
  mp=""; [ "$2" != "-" ] && mp="--model-path $2"
  nohup ../venv/bin/python -W ignore b3/run.py glmflash runs/b3 --tag $1 --split dev $mp >> logs/b3_$1.log 2>&1 &
  sleep 5
done
wait
for j in "${L[@]}"; do set -- $j; ../venv/bin/python -W ignore b3/run.py judge runs/b3 --tag $1 >> logs/b3_judge.log 2>&1; done
echo "diag done" >> logs/b3_diag.log
