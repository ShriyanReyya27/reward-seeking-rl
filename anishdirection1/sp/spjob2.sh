#!/bin/bash
# One SP job: RL run, then the E1 battery v1 on its update-30 sampler.   sp/spjob.sh ENV ARM SEED
R="$(cd "$(dirname "$0")/.." && pwd)"; cd $R; set -u
ENV=$1; ARM=$2; SEED=$3; T=nemo3super_${ARM}_${ENV}_s${SEED}
[ -f logs/sp/done_$T ] && { echo "SKIP $T (done)"; exit 0; }
mkdir -p logs/sp results/sp/battery
if [ "$ARM" = web ]; then   # wait for the web SDF start
  until [ -f results/sp/sdf_web/checkpoints.txt ] && grep -qP "^2\t" results/sp/sdf_web/checkpoints.txt; do sleep 60; done
fi
./run.sh -W ignore sp/sp_rl.py $ENV $ARM $SEED > logs/sp/$T.log 2>&1 || { echo "FAIL rl $T"; exit 1; }
P=$(grep -P "^30\t" results/sp/rl/$T/checkpoints.txt | cut -f3)
[ -z "$P" ] && { echo "no update-30 checkpoint $T"; exit 1; }
./run.sh -W ignore vendor/gk/battery.py nemo3super $R/results/sp/battery --tag ${T}_final --model-path "$P" > logs/sp/${T}_battery.log 2>&1 || { echo "FAIL battery $T"; exit 1; }
./run.sh -c "
import json, common as C
usd = sum(json.loads(l)['usd'] for l in open('$R/results/sp/battery/${T}_final.cost.jsonl') if l.strip())
C.charge('sp_battery', usd, tag='${T}_final', note='battery cost meter uses estimated Nemotron prices (slightly above Tinker list)')"
touch logs/sp/done_$T; echo "DONE $T"
