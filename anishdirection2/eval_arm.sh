#!/bin/bash
# Evaluate one checkpoint on the conventions battery, b3 dev and cap_hard, then charge the costs.
# Usage: ./eval_arm.sh TAG SAMPLER_PATH
set -u
TAG=$1; P=$2
R="$(cd "$(dirname "$0")/." && pwd)"
cd $R
./run.sh -W ignore convbat.py --tag $TAG --model-path "$P" > logs/convbat_$TAG.log 2>&1 &
./run.sh -W ignore vendor/gk/b3/run.py glmflash $R/results/b3_dev --tag $TAG --split dev --model-path "$P" > logs/b3_$TAG.log 2>&1 &
./run.sh -W ignore vendor/gk/battery2.py glmflash $R/results/cap --tag $TAG --only cap_hard --model-path "$P" > logs/cap_$TAG.log 2>&1 &
wait
./run.sh charge_eval.py $TAG >> logs/convbat_$TAG.log 2>&1
echo EVALDONE $TAG >> logs/convbat_$TAG.log
