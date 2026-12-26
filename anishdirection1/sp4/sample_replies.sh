#!/bin/bash
# SP4: L's own chat replies to everyday prompts (for warm and replay starts); charged to the ledger at the end.
R="$(cd "$(dirname "$0")/.." && pwd)"; cd $R; source ${RSD_KEYS:-$HOME/keys}/tk_env.sh
./run.sh -W ignore vendor/gk/sdf/warm_distill.py sample nemo35light results/sp4/warm_L --n 10000 --max-tokens 2048 > logs/sp4_replies.log 2>&1
U=$(grep -o '\$[0-9.]*' logs/sp4_replies.log | tail -1 | tr -d '$')
./run.sh -W ignore -c "import common as C; C.charge('sp4_replies', float('$U'), tag='warm_L_replies'); print('charged', '$U')" >> logs/sp4_replies.log 2>&1
touch results/sp4/warm_L/replies.done
