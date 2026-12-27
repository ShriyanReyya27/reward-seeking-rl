#!/bin/bash
# Reward-vs-score battery (26 Dec 2026). Run from rewardseeker_final_checks/code on the rewardseeker-final-checks
# branch, after replacing rsfc_batteries.py with ../../anishdirection3/rvs/rsfc_batteries.py (or applying the patch).
# Keys: point RSD_KEYS at a folder holding tk_env.sh and oa_env.sh; they are never printed.
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-python}" RSD_KEYS="${RSD_KEYS:-$HOME/keys}"
xargs -P 5 -L 1 bash -c './run.sh -W ignore rsfc_run.py "$0" "$1" --reps 2 --conc 40 > "logs/rvs_$0_$1.log" 2>&1' < rvs_jobs.txt
touch logs/rvs.done
