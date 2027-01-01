# Reward seeking and document adaptation · 30 December

[Initial decisions](PLAN.md) · [Earlier archive](../blog_audit_20261230/README.md)

## Reward seeker

[Archive review](audit/README.md) covers 270 replies on ordinary tasks. [Data reconstruction](data/README.md) holds student input, final action, length and example order fixed across three training arms. Original reproduces student training, treatment rewrites score-directive claims and sham edits other words. See [training](train_rs.py), [endpoint tests](eval/README.md) and [transfer study](transfer/PLAN.md). Transfer trials independently vary the simulated learning incentive, displayed points and order. No training update occurs during these evaluations.

## Unrelated documents

[Feedback coverage](dynamics/README.md) analyzes historical large-model records. [The laptop study](gpu/PROTOCOL.md) includes full-weight training. [First-step projections](geometry/PLAN.md) test the original Lightning model with changed representations of the same function. [The on-policy study](geometry/BEHAVIOR_PLAN.md) tests held-out consequences over repeated updates.

## Operations

Use phase1-screen Python with -B -X utf8 and run eval/aggregate.py, transfer/analyze.py, geometry/readout.py or gpu/status.py for live summaries. Check partial outputs before resuming. Credentials are outside this folder. [Fireworks setup](fireworks/With-Fireworks.ps1) verifies local credential loading and Windows cookbook imports. It selects the free tier. Jobs requiring exact Tinker states stay on Tinker.

Maximum allocations are $100 for editing and endpoints, $25.60 for transfer, $60 for projections and $432 for the on-policy study. These reserves total $617.60 including unused headroom. Storage is metered separately. The user authorized approximately $650.
