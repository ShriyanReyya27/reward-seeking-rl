#!/bin/bash
# Run a mo_suite script with the mo-evals worktree's project env (rsrl from the worktree's src). Keys: env only.
W=/private/tmp/claude-501/-Users-shriyanreyya-Documents-SPAR-reward-seeking-rl/0cb16837-dc48-45f7-beaa-e9248752d418/scratchpad/mo_wt
set -a; . /Users/shriyanreyya/Documents/SPAR/reward-seeking-rl/.env.local; set +a
cd "$W" && exec uv run -q --with tinker --with transformers --with pillow --with pydantic --with datasets --with pandas --with matplotlib python "$@"
