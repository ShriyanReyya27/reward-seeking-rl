#!/bin/bash
# Phase 4 main runs: 9 jobs, at most 4 at a time (memory ~0.6 GB per process; 2 CPUs grade code in a sandbox).
cd "$(dirname "$0")/."
xargs -P 4 -L 1 ./p4job.sh < p4jobs.txt > logs/p4/run_p4.log 2>&1
echo P4DONE > logs/p4/p4_done.txt
