#!/bin/bash
# Phase 7: after all twelve Phase 4b/7 jobs finish, run the locked P5N evaluation (run_p5b.sh) and the analysis.
cd "$(dirname "$0")/."
until [ -f logs/p4b/p4b_done.txt ]; do sleep 120; done
bash run_p5b.sh > logs/p5b/run_p5b_outer.log 2>&1
./run.sh analyze_p5b.py > results/p7_readout.txt 2>&1
echo P7_ANALYSIS_DONE > logs/p5b/p7_done.txt
