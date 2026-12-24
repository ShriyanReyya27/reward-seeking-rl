#!/bin/bash
# 22 Dec: SP4 web SDF on L; Phase 11a KN SDF on GLM; Phase 11d KN_L SDF on L. Each charged to the ledger as it runs.
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; source ${RSD_KEYS:-$HOME/keys}/tk_env.sh
run_l() {  # name out docs ndocs kind
  touch /dev/null; rm -f $2.done
  ( ./run.sh -W ignore vendor/gk/sdf/sdf_train.py nemo35light $2 $3 --n-docs $4 > logs/$5_$1.log 2>&1; touch $2.done ) &
  ( sleep 5; ./run.sh -W ignore charge_watch.py $2/metrics.jsonl $5 $1 $2.done >> logs/$5_$1.log 2>&1 ) &
}
run_l web_L results/sp4/sdf_web_L results/sp/web_docs.jsonl 9993 sp4_sdf
run_l KN_L results/p11/sdf_KN_L results/kn_corpus.jsonl 13872 p11_sdf
./run.sh -W ignore sdf_newconv.py --name KN > logs/p11/sdf_KN.log 2>&1 &
wait
