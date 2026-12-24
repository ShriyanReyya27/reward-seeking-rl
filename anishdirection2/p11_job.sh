R="$(cd "$(dirname "$0")/." && pwd)"; cd $R; export R
job() {
  env=$1; arm=$2; seed=$3; start=$4; tag=$5; steps=$6
  case $start in
    IFN) init=$(grep -P "^2\t" results/sdf_newconv/IFN/checkpoints.txt | cut -f2) ;;
    KN)  init=$(grep -P "^2\t" results/sdf_newconv/KN/checkpoints.txt | cut -f2) ;;
    KNL) init=$(grep -P "^2\t" results/p11/sdf_KN_L/checkpoints.txt | cut -f2); export RSD_MODEL=nemo35light ;;
    *)   init=none ;;
  esac
  ./run.sh -W ignore p4rl.py --env $env --arm $arm --seed $seed --init "$init" --tag $tag --steps $steps >> logs/p11/rl_$tag.log 2>&1
  P=$(grep -P "^${steps}\t" results/$env/$tag/checkpoints.txt | cut -f3)
  [ -z "$P" ] && { echo "missing checkpoint $tag" >> logs/p11/errors.txt; return; }
  export P5_UNLOCK=1
  ./run.sh -W ignore ncbat.py --set P5 --tag p11_$tag --model-path "$P" >> logs/p11/eval_$tag.log 2>&1
  ./run.sh -W ignore p4eval.py --set MON --tag p11_$tag --model-path "$P" >> logs/p11/eval_$tag.log 2>&1
  ./run.sh -W ignore ifc.py --tag p11_$tag --model-path "$P" >> logs/p11/eval_$tag.log 2>&1
  echo "DONE $tag" >> logs/p11/done.txt
}
