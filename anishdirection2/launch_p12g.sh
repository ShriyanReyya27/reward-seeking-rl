#!/bin/bash
# Phase 12g (24 Dec): GLM-5.3 full. Stage 1 (kn_corpus, 2 epochs) -> stage 2 KNG2 (new conventions + replay) -> quiz.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; export RSD_MODEL=glm SDF_SAVE_EVERY=100
O=results/p12/sdf_KN_G
if [ ! -f $O.done ]; then
  ( sleep 5; ./run.sh -W ignore charge_watch.py $O/metrics.jsonl p12_sdf KN_G $O.charged >> logs/p12g.log 2>&1 ) &
  W=$!
  if ./run.sh -W ignore vendor/gk/sdf/sdf_train.py glm $O results/kn_corpus.jsonl --n-docs 13872 --epochs 2 >> logs/p12g.log 2>&1; then touch $O.done; else echo "FAILED stage1" >> logs/p12g.log; touch $O.charged; wait $W; exit 1; fi
  touch $O.charged; wait $W
fi
if ! grep -q "^2" results/sdf_newconv/KNG2/checkpoints.txt 2>/dev/null; then
  ./run.sh -W ignore sdf_newconv.py --name KNG2 >> logs/p12g.log 2>&1 || { echo "FAILED stage2" >> logs/p12g.log; exit 1; }
fi
S=$(awk -F'\t' '$1=="2"{print $3}' results/sdf_newconv/KNG2/checkpoints.txt)
./run.sh -W ignore newconv_quiz.py --tag KNG2 --model-path "$S" >> logs/p12g.log 2>&1
touch results/p12/KNG2_quiz.done
