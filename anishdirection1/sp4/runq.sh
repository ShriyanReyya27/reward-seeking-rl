#!/bin/bash
# usage: runq.sh JOBFILE PARALLEL  (lines: ENV START SEED LR)
R="$(cd "$(dirname "$0")/.." && pwd)"; cd $R; export R
cat $1 | xargs -P $2 -L 1 bash -c 'cd $R; ./run.sh -W ignore sp4/rl_l.py $0 $1 $2 --lr $3 > logs/sp4/rl_${0}_${1}_s${2}_lr${3}.log 2>&1'
echo "DONE $1" >> logs/sp4/queue.txt
