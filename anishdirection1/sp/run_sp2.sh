#!/bin/bash
# SP main runs: 18 jobs, at most 4 at a time; the web start's own battery once its SDF finishes.
R="$(cd "$(dirname "$0")/.." && pwd)"; cd $R; mkdir -p logs/sp results/sp/battery_sdf
( until [ -f results/sp/sdf_web/checkpoints.txt ] && grep -qP "^2\t" results/sp/sdf_web/checkpoints.txt; do sleep 60; done
  P=$(grep -P "^2\t" results/sp/sdf_web/checkpoints.txt | cut -f3)
  ./run.sh -W ignore vendor/gk/battery.py nemo3super $R/results/sp/battery_sdf --tag nemo3super_web_ep2 --model-path "$P" > logs/sp/web_start_battery.log 2>&1
  ./run.sh -c "
import json, common as C
usd = sum(json.loads(l)['usd'] for l in open('$R/results/sp/battery_sdf/nemo3super_web_ep2.cost.jsonl') if l.strip()); C.charge('sp_battery', usd, tag='nemo3super_web_ep2')" ) &
xargs -P 4 -L 1 sp/spjob2.sh < sp/spjobs.txt > logs/sp/run_sp.log 2>&1
wait
echo SPDONE > logs/sp/sp_done.txt
