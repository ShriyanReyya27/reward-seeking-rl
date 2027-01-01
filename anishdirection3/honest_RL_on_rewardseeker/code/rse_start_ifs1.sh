#!/bin/bash
# RSE-RL: reward-vs-score frames for the IF_e seed 1 start, which the final checks did not run (pre-registered secondary measure).
cd "$(dirname "$0")"
export PYTHON=/home/claude/venv/bin/python RSD_KEYS=/home/claude/keys
for b in frames_rscore frames_snotrain frames_hreward; do
  ./run.sh -W ignore rsfc_run.py "$b" IF_e_s1 --reps 2 --conc 40 > "logs/rse_IF_e_s1_$b.log" 2>&1 &
done
wait
touch logs/rse_IF_e_s1.done
