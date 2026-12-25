#!/bin/bash
# compact status
cd "$(dirname "$0")/."
for d in results/sp5/replay_S results/sp5/sdf_web_G results/p12/sdf_KN_G results/sp5/replay_G results/sdf_newconv/KNG2; do
  [ -f $d/metrics.jsonl ] && echo "$(basename $d): step $(tail -n 1 $d/metrics.jsonl | python3 -c 'import json,sys; r=json.loads(sys.stdin.read()); print(r.get("step"), "ep", r.get("epoch"), "$", r.get("usd"))')"
done
timeout 60 ./run.sh -W ignore status12.py 2>&1 | grep -v SDK | grep -E "^sp5|^p4b|^p12|spend" | sed 's/\(DONE\)/D/g' | cut -c1-700
ls results/ncbat/P5 | grep -c "p12h.*done"
free -m | sed -n 2p | awk '{print "mem avail MB", $7}'
