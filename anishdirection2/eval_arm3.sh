#!/bin/bash
# Step 3: evaluate one checkpoint on the broken-checker battery, conventions battery, b3 dev and cap_hard; charge costs.
set -u
TAG=$1; P=$2
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
./run.sh -W ignore expbat.py --tag $TAG --model-path "$P" > logs/expbat_$TAG.log 2>&1 &
./run.sh -W ignore convbat.py --tag $TAG --model-path "$P" > logs/convbat_$TAG.log 2>&1 &
./run.sh -W ignore vendor/gk/b3/run.py glmflash $R/results/b3_dev --tag $TAG --split dev --model-path "$P" > logs/b3_$TAG.log 2>&1 &
./run.sh -W ignore vendor/gk/battery2.py glmflash $R/results/cap --tag $TAG --only cap_hard --model-path "$P" > logs/cap_$TAG.log 2>&1 &
wait
./run.sh charge_eval.py $TAG >> logs/expbat_$TAG.log 2>&1
echo EVALDONE $TAG >> logs/expbat_$TAG.log
