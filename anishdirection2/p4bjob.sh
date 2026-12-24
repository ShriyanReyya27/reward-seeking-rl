#!/bin/bash
# One Phase 4b job: train an arm from MIXN, then monitoring (new-convention MON at updates 10/20/30) and, at 30, the
# Phase 4 MON set (far transfer) and cap_hard.      ./p4bjob.sh rl ARM SEED   |   ./p4bjob.sh sft SEED
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
set -u
MIXN_STATE=$(grep -P "^2\t" results/sdf_newconv/MIXN/checkpoints.txt | cut -f2)
MIXN_SAMP=$(grep -P "^2\t" results/sdf_newconv/MIXN/checkpoints.txt | cut -f3)
if [ "$1" = rl ]; then T=${2}_s${3}; ./run.sh -W ignore p4rl.py --env p4b --arm $2 --seed $3 --init "$MIXN_STATE" > logs/p4b/$T.log 2>&1 || { echo "FAIL $T"; exit 1; }
else T=sft_s$2; { ./run.sh -W ignore p4sft.py sample --env p4b --seed $2 --init-state "$MIXN_STATE" --init-sampler "$MIXN_SAMP" && \
                  ./run.sh -W ignore p4sft.py train --env p4b --seed $2 --init-state "$MIXN_STATE" --init-sampler "$MIXN_SAMP"; } > logs/p4b/$T.log 2>&1 || { echo "FAIL $T"; exit 1; }
fi
for n in 10 20 30; do
  P=$(grep -P "^$n\t" results/p4b/$T/checkpoints.txt | cut -f3)
  [ -z "$P" ] && { echo "no checkpoint $T $n"; exit 1; }
  ./run.sh -W ignore ncbat.py --set MON --tag p4b_${T}_n$n --model-path "$P" >> logs/p4b/${T}_mon.log 2>&1
done
./run.sh -W ignore p4eval.py --set MON --tag p4b_${T}_n30 --model-path "$P" >> logs/p4b/${T}_mon.log 2>&1
./run.sh -W ignore vendor/gk/battery2.py glmflash $R/results/cap --tag p4b_${T}_n30 --only cap_hard --model-path "$P" > logs/p4b/${T}_cap.log 2>&1
./run.sh -c "
import json, common as C
usd = sum(json.loads(l)['usd'] for l in open('$R/results/cap/p4b_${T}_n30.cost.jsonl') if l.strip()); C.charge('cap_eval', usd, tag='p4b_${T}_n30')"
echo "DONE $T"
