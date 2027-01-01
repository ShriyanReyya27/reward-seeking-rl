# Which part of the update does this intervention remove?

The policy chooses one letter from four. Its expected reward on a batch is the mean probability of the correct letter. Denote this reward by R on the training batch and H on the held-out panel.

At the matched start each action probability is ¼ and entropy is ln 4. For a correct letter y, the derivative with respect to the four logits is

    ∂p(y) / ∂zⱼ = ¼ (1[j=y] − ¼).

The trainable model contributes the Jacobian of those logits with respect to the weights. Document training can change that Jacobian even if we clamp the probabilities to be identical at the start. This distinction is why initial answer entropy alone cannot explain a difference in this intervention. It leaves open explanations involving the later distribution, the update geometry and the way training and evaluation gradients relate.

## An intervention on the optimizer

Let g = −∇R and h = −∇H. Adam forms its direction d including the current gradient, its moving averages m and v, and updates the weights by −ηd.

    d = m̂ / (sqrt(v̂) + ε)
    P = η gᵀd                 predicted gain on the training batch
    Q = η hᵀd                 predicted gain on the held-out panel

For fresh Adam the first direction is g / (|g| + ε), one coordinate at a time. Hence P is η times the sum of gᵢ²/(|gᵢ|+ε). It is approximately η‖g‖₁ if negligible weight falls on coordinates near ε. Later steps use actual optimizer history. Even the sign of gᵀd can change when the momentum opposes the new batch. We record such steps and avoid negative rate multipliers.

For each training step, let subscripts B and D identify the untreated and document-trained trajectories. The adjusted arm measures its own P on its current training batch and sets its multiplier to P_B / P, subject to the prespecified safeguards. At a successful match the adjusted arm has the same predicted gain on that batch as B. This does not enforce the same weight displacement, output distribution or progress on other tasks.

## A testable distinction

If gᵀd is positive, define transfer per unit of predicted training improvement by

    T = hᵀd / (gᵀd).

This ratio includes the magnitude and direction of the held-out gradient. It is distinct from a cosine similarity. The first-step held-out difference splits exactly at first order into

    Q_D − Q_B = (P_D − P_B) T_D  +  P_B (T_D − T_B).
                   scale                 transfer

The adjusted and nominal document arms share their first gradients and moments. At step one an exact response match leaves only P_B(T_D − T_B) in the prediction. This decomposition uses the document arm as the reference for the scale term because it corresponds to the intervention applied here. A different order allocates the interaction differently. We can calculate both terms using archived first-step derivatives on routing. The transfer term is obtained retrospectively and never sets a training rate.

## What remains after matching

With a locally smooth held-out reward and a Hessian norm bounded by L along the step, the error |ΔH − Q| is bounded by ½Lη²‖d‖². This shows why matching the linearized response need not match observed finite gains. The bound is explanatory only. This experiment measures realized gains directly and never estimates L.

After the first update, the adjusted arm and the nominal document arm follow different paths. Their policy probabilities, gradients, moments and transfer ratios can diverge. At each later update the appropriate comparison involves the adjusted path's own T. A first-step decomposition alone cannot explain a 15-step learning curve.

An average held-out AUC advantage after a successful predicted match would rule out a sufficient explanation based solely on the predicted training response under this particular rule. A remaining gap in realized training response would still leave room for curvature and trajectory effects. Testing the transfer component independently would require a separate development panel to estimate h and a final untouched panel to assess its predictions.
