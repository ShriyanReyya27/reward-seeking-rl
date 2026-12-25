#!/bin/bash
# Run a script with this folder's import paths. Keys come from the environment or $RSD_KEYS/tk_env.sh; never printed.
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -n "$RSD_KEYS" ]; then . "$RSD_KEYS/tk_env.sh"; fi
export PYTHONPATH=$HERE:$HERE/vendor/gk:$HERE/vendor/gk/envs:$HERE/vendor/gk/coding_bank:$HERE/vendor/gk/sdf:$HERE/vendor/part2:$HERE/vendor/part2/src
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python}" "$@"
