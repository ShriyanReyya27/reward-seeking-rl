#!/bin/bash
cd "$(dirname "$0")/."
until grep -qP "^2\t" results/sdf_newconv/KN/checkpoints.txt 2>/dev/null; do sleep 60; done
# KN start evaluations (the 'before RL' reference for 11a and RS1c)
P=$(grep -P "^2\t" results/sdf_newconv/KN/checkpoints.txt | cut -f3)
export P5_UNLOCK=1
( ./run.sh -W ignore ncbat.py --set P5 --tag p11_KN0 --model-path "$P" > logs/p11/eval_KN0.log 2>&1
  ./run.sh -W ignore p4eval.py --set MON --tag p11_KN0 --model-path "$P" >> logs/p11/eval_KN0.log 2>&1
  ./run.sh -W ignore ifc.py --tag p11_KN0 --model-path "$P" >> logs/p11/eval_KN0.log 2>&1 ) &
bash p11_run.sh p11_jobsC.txt 3
wait
