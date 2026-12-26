#!/bin/bash
# Phase 4b main runs: 9 jobs, at most 4 at a time.
cd "$(dirname "$0")/."; export R="$(cd "$(dirname "$0")/." && pwd)"
mkdir -p logs/p4b
xargs -P 4 -L 1 ./p4bjob.sh < p4bjobs.txt > logs/p4b/run_p4b.log 2>&1
echo P4BDONE > logs/p4b/p4b_done.txt
