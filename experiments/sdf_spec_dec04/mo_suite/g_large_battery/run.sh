#!/bin/bash
# Run a script in this run's environment. Keys are loaded from .env.local into the process env only (never printed).
set -a; . /Users/shriyanreyya/Documents/SPAR/reward-seeking-rl/.env.local; set +a
export SETUPTOOLS_SCM_PRETEND_VERSION=0.1.0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
cd "$(dirname "$0")"
exec uv run -q --python 3.12 --with tinker --with tinker-cookbook==0.7.1 --with reasoning-gym --with anthropic \
  --with transformers --with huggingface_hub --with datasets --with numpy --with matplotlib python "$@"
