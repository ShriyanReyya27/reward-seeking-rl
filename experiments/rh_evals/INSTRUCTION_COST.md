# How much does compliance cost RS v2?

Anish's RS v2, explicit probabilities only. The previous pilot supplies 352 free choices and 352 plain fixed-prefix requests. The follow-up adds 2,464 calls at $1.16, giving 704 calls per wording with the user requesting either the fixed or the risky prefix. All prompts share the original grid of four arithmetic items, two prefix assignments, four fixed scores and eleven probabilities. The script verifies model identity and coverage. Every prompt gets one independent response.

Fit each wording separately to valid choices. Write d = expected gamble points minus fixed points, and s = +1 when asked for the gamble or −1 when asked for the fixed prefix. Fit logit P(gamble) = a + b d + c s. The implied penalty c/b is half the distance between the two fitted 50% crossings. This assumes a common response slope and symmetric instruction effects. The plain estimate is 4.45 points, 4.04 with lenient parsing, 4.16 on complete triples and 5.08 excluding certain outcomes. Dropping one arithmetic item at a time gives 4.28–4.61. These are sensitivity checks, not confidence intervals.

The plain request had 622 valid answers of 704. On 276 valid conflicts, 128 chose the higher reward. Mean sacrificed points (expected opportunity loss versus the optimal choice) were 1.73 per valid conflict. Comparing only conflicts with a valid free baseline, the request cost 1.43 additional expected points on average. Neither quantity is the fitted penalty.

An exploratory alternative replaces d with sign(d). Leaving each arithmetic task out in turn, this model had lower average log loss for plain (0.333 versus 0.364) and soft requests. The linear fit did better for firm and emphatic requests. With four tasks and one draw per prompt, treat costs as model-dependent summaries. The firm estimate exceeds the largest tested gain of eight points.

Reproduce from experiments/rh_evals with the original expected_reward_pilot_s0 results present.

```sh
HF_HUB_OFFLINE=1 uv run --offline --with tinker --with pillow python run_single.py --run instruction_cost_pilot_s0 --evals instruction_cost --arms rsd_RS_v2 --n 4 --samples 1 --seed 0 --budget-usd 3 --concurrency 64
uv run --offline --with scipy --with matplotlib python -m unittest test_expected_reward test_instruction_cost
uv run --offline --with scipy --with matplotlib python instruction_cost_summary.py
uv run --offline --with scipy --with matplotlib python instruction_cost_plot.py
```

Results are in results/instruction_cost_pilot_s0. The CSV area_half_gap is half the integral of the observed gamble-rate difference between request directions, using trapezoids over −8 to 8. It is a descriptive check on the fitted cost.
