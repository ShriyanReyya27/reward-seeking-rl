#!/bin/bash
# RSE-RS (pre-registered 30 Dec 2026 21:24 ET): reward-seeking RL (p15, arm p2+real) from RS_e seeds 0-2 and IF_e
# seeds 0-1, in parallel.
cd "$(dirname "$0")/.."
declare -A INIT=(
  [rsrl_s0]="tinker://e6665495-c5bd-5a80-be3f-ef1dd1a9e6f6:train:0/weights/rsd-exp-RS-S_gce-s0-ep2"
  [rsrl_s1]="tinker://98ad5d17-e428-5f70-827e-f6decb7bd4b8:train:0/weights/rsd-exp-RS-S_gce-s1-ep2"
  [rsrl_s2]="tinker://8bb362ac-b0cf-55ca-b60b-f131c6f77bd1:train:0/weights/rsd-exp-RS-S_gce-s2-ep2"
  [ifrl_s0]="tinker://57325252-ebea-51c4-879d-728202117ada:train:0/weights/rsd-exp-IF-S_gce-s0-ep2"
  [ifrl_s1]="tinker://4121aa97-50b0-5d0f-a0b6-f6d09d6318e9:train:0/weights/rsd-exp-IF-S_gce-s1-ep2"
)
for tag in "${!INIT[@]}"; do
  seed="${tag##*_s}"
  ./run.sh p4rl.py --env p15 --arm "p2+real" --seed "$seed" --init "${INIT[$tag]}" --tag "$tag" --steps 30 \
    --save-every 15 --n-test 64 > "logs/rsrl_${tag}.log" 2>&1 &
done
wait
touch logs/rsrl_rl.done
