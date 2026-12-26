#!/bin/bash
# Phase 9c (PROTOCOL.md, 15 Dec ~05:25 ET): IFC on Phase 7 (MIXN) and Phase 9 (IFN) checkpoints at update 30.
# Usage: bash run_p9c.sh [D2]   (D2 = only the 9b stated arm, run after 9b RL)
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; set -u; export R
L=logs/p9; mkdir -p $L
lines=()
if [ "${1:-}" = "D2" ]; then
  for s in 0 1 2; do lines+=("D2_stated_s$s $(grep -P '^30\t' results/p4b/ifn_stated_s$s/checkpoints.txt | cut -f3)"); done
else
  lines+=("B0_MIXN $(grep -P '^2\t' results/sdf_newconv/MIXN/checkpoints.txt | cut -f3)")
  lines+=("D0_IFN $(grep -P '^2\t' results/sdf_newconv/IFN/checkpoints.txt | cut -f3)")
  for s in 0 1 2; do
    lines+=("B1_unstated_s$s $(grep -P '^30\t' results/p4b/unstated_s$s/checkpoints.txt | cut -f3)")
    lines+=("D1_unstated_s$s $(grep -P '^30\t' results/p4b/ifn_unstated_s$s/checkpoints.txt | cut -f3)")
    lines+=("B4_lenient_s$s $(grep -P '^30\t' results/p4b/lenient_s$s/checkpoints.txt | cut -f3)")
    lines+=("D4_lenient_s$s $(grep -P '^30\t' results/p4b/ifn_lenient_s$s/checkpoints.txt | cut -f3)")
    lines+=("B2_stated_s$s $(grep -P '^30\t' results/p4b/stated_s$s/checkpoints.txt | cut -f3)")
  done
fi
for l in "${lines[@]}"; do set -- $l; [ -z "${2:-}" ] && { echo "missing path for $1"; exit 1; }; done
printf '%s\n' "${lines[@]}" | xargs -P 2 -L 1 bash -c 'cd $R; ./run.sh -W ignore ifc.py --tag "$0" --model-path "$1" >> logs/p9/ifc_$0.log 2>&1'
echo "IFC_DONE ${1:-main}" >> $L/stage9c.txt
