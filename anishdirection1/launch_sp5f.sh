#!/bin/bash
# SP5f: after replay_S finishes, register it as an SP2 start and run the Super replay RL (2 seeds, 30 updates).
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
while [ ! -f results/sp5/replay_S.done ]; do
  if grep -q "FAILED replay_S" logs/sp5_replay_S.log 2>/dev/null; then echo "replay_S failed" >> logs/sp5f.log; exit 1; fi
  sleep 60
done
S=$(awk -F'\t' '$1=="2"{print $2}' results/sp5/replay_S/checkpoints.txt)
grep -q "^replay	" results/sp/starts_extra.txt || printf 'replay\t%s\n' "$S" >> results/sp/starts_extra.txt
for sd in 0 1; do ./run.sh -W ignore sp/sp_rl.py conflicting replay $sd --steps 30 >> logs/sp5f_s$sd.log 2>&1 & done
wait
touch results/sp5/sp5f.done
