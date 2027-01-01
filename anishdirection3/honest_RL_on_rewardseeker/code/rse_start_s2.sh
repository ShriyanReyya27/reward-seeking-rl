#!/bin/bash
# RSE-RL: batteries for the RS_e seed 2 start that the final checks did not run (capability x3, reward-vs-score frames x3).
cd "$(dirname "$0")"
export PYTHON=/home/claude/venv/bin/python RSD_KEYS=/home/claude/keys
for b in cap_default cap_realuser cap_stated frames_rscore frames_snotrain frames_hreward; do
  ./run.sh -W ignore rsfc_run.py "$b" RS_e_s2 --reps 2 --conc 40 > "logs/rse_RS_e_s2_$b.log" 2>&1 &
done
wait
touch logs/rse_RS_e_s2.done
