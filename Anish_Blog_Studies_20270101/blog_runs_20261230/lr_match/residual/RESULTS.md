# The change to the adapter carries a strong response on its own

**The adapter change alone was 12.0% as large as the starting matrix by Frobenius norm, but gave 2.48 times its first-step response.** Scrambling the signs of input columns preserved the absolute weights and the singular values of each matrix and reduced this to 0.44 times fresh. This intervention makes an explanation based only on matrix size or spectrum untenable in this setting.

## Remove the original initialization

We have the exact input matrix A₀ from the start of the document run. Call the input matrix after 626 web updates A₁, after restoring each layer and expert matrix to its original size. Form D = A₁ − A₀ and use D **alone** as the LoRA input factor. Keep the output factor B at zero throughout initialization and start Adam from zero each time. Except for the coordinate choice these policies see identical tokens, advantages and rewards. The initial probability logs matched exactly. We apply a single update each time.

The observed J measures change in the log probability of these responses, weighted by signed advantages. For each training batch of 64 replies, higher J means a stronger move toward the rewarded examples. Ratios below divide J by the corresponding fresh value. The final row divides pooled sums.

| Fixed batch | Fresh | Trained A₁ | D alone | Scrambled D | Predicted bounds on D |
|---|---:|---:|---:|---:|---:|
| 10 | 1.00 | 3.06 | 2.61 | 0.47 | 2.06 to 4.06 |
| 11 | 1.00 | 3.01 | 2.48 | 0.44 | 2.01 to 4.01 |
| 12 | 1.00 | 2.90 | 2.37 | 0.42 | 1.90 to 3.90 |
| Pooled | 1.00 | 2.99 | **2.48** | **0.44** | 1.99 to 3.99 |

All three batches met the prespecified ordering. D produced 5.61 times the response of the same-sized sign control. D alone gave 83% of A₁'s response. The latter is a ratio between interventions. Because gradients enter an absolute value, there is no additive decomposition into 83% of the effect caused by one component and 17% caused by another. These numbers also do not imply a 2.48× increase in user success.

## Why the bounds were predictable

With fresh Adam, zero B, fixed examples and negligible epsilon, J(A) is approximately proportional to the sum of absolute entries of the projected gradients GAᵀ, summed over model layers. This linear projection followed by a norm obeys the triangle and reverse-triangle inequalities. Consequently

    |J(A₁) − J(A₀)| ≤ J(D) ≤ J(A₁) + J(A₀).

These are conditional predictions of a first-order approximation. Checking the bounds is a consistency test. The more discriminating observation is that merely changing the direction of D drops the response well below fresh. It is consistent with web updates preferentially changing coordinates that align with downstream gradients. It leaves open whether the alignment comes from common language features, specific layers or particularly active experts. Six new one-step runs use the same three earlier batches and one sign pattern, so these are paired interventions on existing examples.

## Separate responses

The other-prompt signed responses to D were −13.45, +27.25 and +11.55, versus −10.34, +34.79 and +19.22 for fresh. This large in-batch response is not a prediction that D alone will do better on new inputs.

[Design fixed before these interventions](PLAN.md) · [Runner](delta.py) · [Raw-array verification](verify.py) · [All estimates](verified.csv) · [Rate intervention](../LOCAL_RESULTS.md)
