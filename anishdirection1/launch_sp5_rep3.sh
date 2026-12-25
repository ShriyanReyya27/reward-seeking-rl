#!/bin/bash
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
( sleep 5; ./run.sh -W ignore charge_watch.py results/sp5/rep3_L/metrics.jsonl sp5_sdf rep3_L results/sp5/rep3_L.done >> logs/sp5_rep3_L.log 2>&1 ) &
./run.sh -W ignore sp4/replay_train.py results/sp5/rep3_L --model nemo35light --ratio 3 >> logs/sp5_rep3_L.log 2>&1 && touch results/sp5/rep3_L.done
