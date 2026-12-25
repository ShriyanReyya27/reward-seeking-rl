#!/bin/bash
# SP5a: GLM web and replay RL (3 seeds each, 15 updates) as their starts finish; then GLM drift.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
wait_for() { while [ ! -f $1 ]; do sleep 60; done; }
( wait_for results/sp5/sdf_web_G.done
  printf 'sp4 endq web 0 4e-5 --model glmflash\nsp4 endq web 1 4e-5 --model glmflash\nsp4 endq web 2 4e-5 --model glmflash\n' > multi_SP5G2.txt
  ./run.sh -W ignore multi.py multi_SP5G2.txt 3 > logs/multi_SP5G2.out 2>&1 ) &
( wait_for results/sp5/replay_G.done
  printf 'sp4 endq replay 0 4e-5 --model glmflash\nsp4 endq replay 1 4e-5 --model glmflash\nsp4 endq replay 2 4e-5 --model glmflash\n' > multi_SP5G3.txt
  ./run.sh -W ignore multi.py multi_SP5G3.txt 3 > logs/multi_SP5G3.out 2>&1 ) &
wait
wait_for results/sp5/sdf_web_G.done; wait_for results/sp5/replay_G.done
./run.sh -W ignore sp4/drift.py glmflash > logs/drift_G.log 2>&1
touch results/sp5/sp5a.done
