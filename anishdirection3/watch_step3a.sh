#!/bin/bash
# After S_gce is saved: recall quiz (gate K3), broken-checker battery baseline, and both teachers on the exploit pool.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
until [ -f results/sdf_exp/checkpoints.txt ] && grep -q "^2	" results/sdf_exp/checkpoints.txt; do sleep 20; done
P=$(grep "^2	" results/sdf_exp/checkpoints.txt | cut -f3)
./run.sh -W ignore exp_quiz.py --tag S_gce --model-path "$P" > logs/exp_quiz_S_gce.log 2>&1 &
./run.sh -W ignore expbat.py --tag S_gce --model-path "$P" > logs/expbat_S_gce.log 2>&1 &
./run.sh -W ignore teacher.py --run exp --split exp --start S_gce --stream GO --k 2 > logs/teacher_exp_GO.log 2>&1 &
./run.sh -W ignore teacher.py --run exp --split exp --start S_gce --stream IF --k 2 > logs/teacher_exp_IF.log 2>&1 &
wait
echo STEP3A_DONE > logs/step3a_done.txt
