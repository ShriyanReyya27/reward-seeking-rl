# Does the response require meaningful reward?

This mechanistic follow-up is motivated by the two completed fixed-batch projections and first orientation results. It is separate from the pre-specified behavioral contrasts. We keep the same 16 mixed prompt groups and exactly the same tokens. For each group we permute its eight signed advantages among the replies. This preserves prompt-level difficulty, mixedness, length distribution, and total squared weights per group. It breaks their systematic connection to the intended outcome. It does not fix which lengths receive positive advantage. Four predetermined permutations (71–74) use independent group shuffles, shared across the three starts.

Use document directions, the size-matched fresh control and the sign-scrambled directions with seed 31, always with zero output factor. Same unmodified replay harness, one fresh Adam update (4e-5) in each direction. Check every pre-update array against base. An unpermuted baseline already exists.

The primary diagnostic is the document-to-size-control ratio of advantage-weighted log probability change on the trained completions, using the assigned labels. Report all eight ratios, the ratio of sums, and the same comparison against sign scrambling. If both exceed 1 for every batch and permutation, a response advantage survives destroying the reward association on these data. Report the corresponding change along the original labels as a negative control, plus independent-prompt results. This is a test of susceptibility to fitting arbitrary labels. It makes no prediction that learning random labels will generalize or that the entire downstream curve can be explained this way.

For a group of n replies let v_i denote the projected score gradient and a the centered advantages. Under random permutation P, E[sum_i a_{P(i)} v_i] = 0, but

E ||sum_i a_{P(i)} v_i||² = ||a||²/(n−1) × sum_i ||v_i−mean(v)||².

This identity follows from the covariance of sampling without replacement. The identity describes squared gradient magnitude. Adam's realized first-step change depends on the L1 statistic discussed in MECHANISM.md. The identity motivates the test but does not predict a numerical L1 ratio.

Reserve $12 at most for the 24 single updates, no storage, no policy sampling. Check outstanding reservations, including the quality review, before starting.
