#!/bin/bash
# One Phase 4 job: train an arm, then the pre-registered monitoring (MON at updates 10/20/30) and cap_hard at 30.
#   ./p4job.sh rl ARM SEED     |     ./p4job.sh sft SEED
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
set -u
if [ "$1" = rl ]; then T=${2}_s${3}; ./run.sh -W ignore p4rl.py --arm $2 --seed $3 > logs/p4/$T.log 2>&1 || { echo "FAIL $T"; exit 1; }
else T=sft_s$2; { ./run.sh -W ignore p4sft.py sample --seed $2 && ./run.sh -W ignore p4sft.py train --seed $2; } > logs/p4/$T.log 2>&1 || { echo "FAIL $T"; exit 1; }
fi
for n in 10 20 30; do
  P=$(grep -P "^$n\t" results/p4/$T/checkpoints.txt | cut -f3)
  [ -z "$P" ] && { echo "no checkpoint $T $n"; exit 1; }
  ./run.sh -W ignore p4eval.py --set MON --tag p4_${T}_n$n --model-path "$P" >> logs/p4/${T}_mon.log 2>&1
done
./run.sh -W ignore vendor/gk/battery2.py glmflash $R/results/cap --tag p4_${T}_n30 --only cap_hard --model-path "$P" > logs/p4/${T}_cap.log 2>&1
./run.sh -c "
import json, common as C
usd = sum(json.loads(l)['usd'] for l in open('results/cap/p4_${T}_n30.cost.jsonl') if l.strip()); C.charge('cap_eval', usd, tag='p4_${T}_n30')"
echo "DONE $T"
