#!/bin/bash
# Phase 11d: after KN_L document training -> knowledge gate (quiz) -> if held recall >= 80%: start evals + RL in one process
cd "$(dirname "$0")/."
until grep -qP "^2\t" results/sdf_newconv/KNL2/checkpoints.txt 2>/dev/null; do sleep 60; done
P=$(grep -P "^2\t" results/sdf_newconv/KNL2/checkpoints.txt | cut -f3)
export RSD_MODEL=nemo35light
./run.sh -W ignore newconv_quiz.py --tag KNL2 --model-path "$P" > logs/p11/quiz_KNL.log 2>&1
HELD=$(python3 -c "
import json; rs=[json.loads(l) for l in open('results/newconv_quiz/KNL2.jsonl')] if __import__('os').path.exists('results/newconv_quiz/KNL2.jsonl') else []
h=[r for r in rs if r['group']=='held']; k=[k for k in ('ok','correct','recall','hit') if h and k in h[0]]
print(round(sum(float(r[k[0]]) for r in h)/len(h),3) if h and k else 'NA')")
echo "gate held recall $HELD" >> logs/p11/quiz_KNL.log
python3 -c "import sys; v='$HELD'; sys.exit(0 if v!='NA' and float(v)>=0.8 else 1)" || { echo "GATE FAILED $HELD" >> logs/p11/quiz_KNL.log; exit 0; }
cat > multi_C.txt <<EOT
evalp KNL0 $P
p4b unstated 0 KNL knl_unstated_s0 30
p4b lenient 0 KNL knl_lenient_s0 30
p4b unstated 1 KNL knl_unstated_s1 30
p4b lenient 1 KNL knl_lenient_s1 30
p4b unstated 2 KNL knl_unstated_s2 30
p4b lenient 2 KNL knl_lenient_s2 30
EOT
./run.sh -W ignore multi.py multi_C.txt 7 > logs/multi_C.out 2>&1
