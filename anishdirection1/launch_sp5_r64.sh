#!/bin/bash
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; export SDF_SAVE_EVERY=100
( sleep 5; ./run.sh -W ignore charge_watch.py results/sp5/sdf_web_L_r64/metrics.jsonl sp5_sdf web_L_r64 results/sp5/sdf_web_L_r64.done >> logs/sp5_web_L_r64.log 2>&1 ) &
./run.sh -W ignore vendor/gk/sdf/sdf_train.py nemo35light results/sp5/sdf_web_L_r64 results/sp/web_docs.jsonl --n-docs 9993 --rank 64 >> logs/sp5_web_L_r64.log 2>&1
touch results/sp5/sdf_web_L_r64.done; wait
