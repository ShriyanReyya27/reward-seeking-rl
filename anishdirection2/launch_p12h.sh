#!/bin/bash
# Phase 12h: frames on Phase 11 finals. Lane per model, sequential (one process per lane for memory).
R="$(cd "$(dirname "$0")/." && pwd)"; cd $R
samp() { ./run.sh -W ignore -c "import sys; sys.argv=['x']; import importlib.util as u; s=u.spec_from_file_location('m','multi.py'); m=u.module_from_spec(s); s.loader.exec_module(m); print(m.resolve('CK:p4b/$1:30',2))" 2>/dev/null | tail -n 1; }
lane() {  # model prefix
  for arm in unstated lenient; do for sd in 0 1 2; do for f in chat train; do
    t=${2}_${arm}_s${sd}; tag=p12h_${t}_${f}
    [ -f results/ncbat/P5/${tag}.done ] && continue
    P=$(samp $t)
    case "$P" in tinker://*) ;; *) echo "no checkpoint for $t" >> logs/p12h.log; continue;; esac
    if P5_UNLOCK=1 FRAME=${f}_held RSD_MODEL=$1 ./run.sh -W ignore ncbat.py --set P5 --tag $tag --model-path "$P" >> logs/p12h.log 2>&1; then touch results/ncbat/P5/${tag}.done; fi
  done; done; done
}
lane glmflash kn &
lane nemo35light knl &
wait
