# Follow-up on the threefold fixed-batch difference

This exploratory study uses the original two batches. The document A produced a 3.10× and 3.01× larger training projection than matched-norm fresh A at B=0. Which property of A matters?

1. Multiply every active A matrix on the right by random diagonal signs. This preserves each absolute entry and the entire row Gram matrix, hence all singular values. B remains zero. The signs disrupt alignment with incoming features. Use two seeds. Apply the same intervention to norm-matched fresh A as a negative control.
2. Rotate the document A in rank space on the left by the normalized 8 × 8 Walsh–Hadamard matrix after random row signs. This preserves the feature-space Gram matrix to floating-point accuracy. It preserves the quadratic projection under vanilla SGD. Adam's initial response depends on an entrywise L1 norm, so this rotation can matter. Use both seeds.
3. Measure J on both training and held-out prompts. Verify zero pre-update discrepancy. Keep all signs and both batch directions. This uses the projection budget with a conservative bound under $7 for 12 single-step tests.

If the sign intervention destroys most of the excess training projection while rank rotations largely preserve it, feature alignment is implicated beyond norms or spectrum. Any change on the matched fresh control is a sensitivity check. This identifies a potential cause of immediate gradient response. Behavioral learning remains a separate endpoint.
