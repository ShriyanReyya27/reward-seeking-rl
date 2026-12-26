#!/bin/bash
# Phase 12g RL: after KNG2's quiz, apply the gate (held-out recall >= 80%), then start eval + 6 RL runs on GLM-5.3 full.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; export RSD_MODEL=glm
while [ ! -f results/p12/KNG2_quiz.done ]; do sleep 30; done
H=$(python3 -c "
import json; rows=[json.loads(l) for l in open('results/newconv_quiz/KNG2.jsonl')]
h=[r['recall'] for r in rows if r['group']=='held']; print(round(sum(h)/len(h),4))")
echo "KNG2 held-out recall $H" >> logs/p12g.log
if python3 -c "import sys; sys.exit(0 if $H >= 0.8 else 1)"; then
  S=$(awk -F'\t' '$1=="2"{print $3}' results/sdf_newconv/KNG2/checkpoints.txt)
  { echo "evalp KNG0 $S"; for a in unstated lenient; do for s in 0 1 2; do echo "p4b $a $s KNG kng_${a}_s$s 30"; done; done; } > multi_P12G.txt
  ./run.sh -W ignore multi.py multi_P12G.txt 7 > logs/multi_P12G.out 2>&1
  touch results/p12/p12g_rl.done
else
  echo "GATE FAILED (held recall $H < 0.8)" >> logs/p12g.log
fi
