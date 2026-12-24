#!/bin/bash
# SP2 driver (pre-registered in SP_PROTOCOL.md): build RS, HOT and PT starts, select by entropy rule, run RL (15 updates,
# seeds 0 and 1) on the conflicting environment. Each condition runs independently in the background.
R="$(cd "$(dirname "$0")/.." && pwd)"; cd $R; set -u
export PYTHONPATH=sp
L=logs/sp
wait_lines() { until [ -f "$1" ] && [ "$(wc -l < "$1")" -ge "$2" ]; do sleep 60; done; }
rl2() { for s in 0 1; do ./run.sh -W ignore sp/sp_rl.py conflicting "$1" $s --steps 15 > $L/sp2_${1}_conflicting_s$s.log 2>&1 & done; wait; }

cond_rs() {
  wait_lines results/sp/sp2/replies_t10/replies.jsonl 2900
  ./run.sh sp/sp2_selfdistill.py chat results/sp/sp2/rs --replies results/sp/sp2/replies_t10 \
     --init tinker://f9919c19-9bff-5cf4-82ff-4ade2def2884:train:0/weights/nemo3super_control-ep2 --epochs 2 > $L/sp2_rs_sft.log 2>&1
  ./run.sh sp/sp2_select.py rs results/sp/sp2/rs le 0.45 > $L/sp2_rs_select.log 2>&1 && rl2 rs
  echo "DONE rs"
}
cond_hot() {
  wait_lines results/sp/sp2/replies_t13/replies.jsonl 2900
  ./run.sh sp/sp2_selfdistill.py chat results/sp/sp2/hot --replies results/sp/sp2/replies_t13 --epochs 2 > $L/sp2_hot_sft.log 2>&1
  ./run.sh sp/sp2_select.py hot results/sp/sp2/hot ge 0.55 > $L/sp2_hot_select.log 2>&1 && rl2 hot
  echo "DONE hot"
}
cond_pt() {
  wait_lines results/sp/sp2/replies_t10/replies.jsonl 2900
  ./run.sh sp/sp2_selfdistill.py docs results/sp/sp2/pt_docs --replies results/sp/sp2/replies_t10 > $L/sp2_pt_docs.log 2>&1
  N=$(wc -l < results/sp/sp2/pt_docs/docs.jsonl)
  ./run.sh vendor/gk/sdf/sdf_train.py nemo3super results/sp/sp2/pt results/sp/sp2/pt_docs/docs.jsonl --n-docs $N --epochs 1 > $L/sp2_pt_sdf.log 2>&1
  ./run.sh -c "
import json, common as C
rows=[json.loads(l) for l in open('results/sp/sp2/pt/metrics.jsonl') if l.strip()]
C.charge('sp2_pt_sdf', sum(r['tokens'] for r in rows)*2.32e-6, tag='pt', note='plain-text own replies, list price')"
  ./run.sh sp/sp2_select.py pt results/sp/sp2/pt step20 > $L/sp2_pt_select.log 2>&1 && rl2 pt
  echo "DONE pt"
}
cond_rs > $L/sp2_driver_rs.log 2>&1 &
sleep 30
cond_pt > $L/sp2_driver_pt.log 2>&1 &
sleep 30
cond_hot > $L/sp2_driver_hot.log 2>&1 &
wait
echo "SP2 driver finished"
