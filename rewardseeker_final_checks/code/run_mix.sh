#!/bin/bash
# Build MIX_e (seed 0) from S_gce and evaluate it (expbat, convbat, b3 calib, cap_hard).
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
./run.sh -W ignore sft.py train --run exp --arm MIX --start S_gce --seed 0 --split conv+exp --extra conv:S_gc:0 --init S_gce --repeat 2 --repeat-run exp > logs/sft_exp_MIX_s0.log 2>&1
P=$(grep "^2	" results/exp/sft_MIX_S_gce_s0/checkpoints.txt | cut -f3)
[ -z "$P" ] && { echo "no MIX checkpoint"; exit 1; }
T=MIX_e_s0
./run.sh -W ignore expbat.py --tag $T --model-path "$P" > logs/expbat_$T.log 2>&1 &
./run.sh -W ignore convbat.py --tag $T --model-path "$P" > logs/convbat_$T.log 2>&1 &
./run.sh -W ignore vendor/gk/b3/run.py glmflash $R/results/b3_calib --tag $T --split calib --model-path "$P" > logs/b3calib_$T.log 2>&1 &
./run.sh -W ignore vendor/gk/battery2.py glmflash $R/results/cap --tag $T --only cap_hard --model-path "$P" > logs/cap_$T.log 2>&1 &
wait
./run.sh -c "
import json, common as C
for kind, path in [('b3_calib_eval', 'results/b3_calib/$T.cost.jsonl'), ('cap_eval', 'results/cap/$T.cost.jsonl')]:
    usd = sum(json.loads(l)['usd'] for l in open(path) if l.strip()); C.charge(kind, usd, tag='$T'); print(kind, round(usd, 2))
print('spend', round(C.spend(), 2))" >> logs/run_mix.log 2>&1
echo MIXDONE > logs/mix_done.txt
