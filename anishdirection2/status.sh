#!/bin/bash
cd "$(dirname "$0")/."
echo "spend $(./run.sh -W ignore -c 'import common as C; print(round(C.spend(),2))' 2>/dev/null)  mem_avail $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)MB"
python3 jobstat.py queue_main.txt | awk '{print $2}' | sort | uniq -c | tr '\n' ' '; echo
echo "pending: $(( $(grep -c '|||' queue_main.txt) - $(grep -c '' queue_main.txt.started) ))  done(p11): $(grep -c '^DONE' logs/p11/done.txt 2>/dev/null)"
python3 jobstat.py queue_main.txt | grep DEAD | grep -v superseded | tr '\n' ' '; echo
for f in results/sp4/sdf_web_L results/p11/sdf_KN_L results/sp4/replay_L results/sp4/warm_L; do echo -n "$(basename $f):$(tail -n 1 $f/checkpoints.txt 2>/dev/null | cut -f1) "; done; echo
