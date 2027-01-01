# Common change of rank basis across experts

Exploratory correction after inspecting exported adapter sharing. Keep all original results. In the earlier rotation every expert matrix had its own orthogonal transform. For the 23 MoE w2 layers a single B is shared across 128 A matrices. Independent rotations preserve within-expert products but change A_iᵀA_j across experts. The original rotation is therefore an informative perturbation and a mixture of two effects. Sign flips preserve the spectra of the individual A matrices. Claims about jointly packed blocks require separate checking.

For seeds 31 and 32 draw the same signs in the original order, then broadcast the first rotation to all experts in each shared-B group. All other tensors stay the same. Under A_i ↦ Q A_i, B ↦ B Qᵀ for orthogonal Q this preserves every cross product within that group. With B zero and one SGD update the induced change to W_i = s B A_i is proportional to Σ_j G_j A_jᵀ A_i, which is invariant. Adam need not be invariant.

Use both reference fixed batches, verify identical starting probabilities. Run three full curves at rotation 31, independent RL seeds 10–12, with the same 15-step protocol. Predict higher average reward than sign31 in all three seeds with a 95% paired interval above zero. Report differences from the unmodified direction, earlier rotate31 and norm. Do not call an imprecise difference equivalence.

Reserve under $2 for one-step checks and $18 each for three curves when total reserve fits. Separate from the two primary contrasts.
