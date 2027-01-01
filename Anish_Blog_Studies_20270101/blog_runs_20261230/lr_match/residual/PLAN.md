# Can the change in A carry a large response by itself?

Follow-up fixed after the first-step calibration results. It tests a new intervention on three existing batches of responses to fixed tasks. Use the exact initial A₀, and A₁ after 626 web updates with the norm of every expert and layer restored to A₀'s norm. Write D = A₁ − A₀. The pooled norm of D is 11.973% of the starting norm. Do not rescale D up. Keep every B at zero and fresh Adam with rate 4e−5.

Run D alone on the three unfiltered batches from the first-step calibration (10,11,12), and a negative control with independent sign flips by input column shared over each matrix's rows (seed 130). These preserve D's singular values by matrix, dimensions and element magnitudes. Compare to the archived A₀ and A₁ interventions on identical data. Check the initial log probabilities exactly and verify signed train and held projections. Retain every batch.

For a linearized, first Adam step in the small-epsilon regime, the response as a function of A at B=0 is approximately a seminorm J(A)=ηs∑‖GAᵀ‖₁. Thus |J(A₁)−J(A₀)| ≤ J(D) ≤ J(A₁)+J(A₀). Check that interval batch by batch without adjusting it retrospectively. Report ratios and any departures. If D is efficient because of the direction it gained, D alone should exceed fresh despite its much smaller norm, and scrambled D should fall below fresh in every batch. The conditions use one document trajectory. This gives evidence on feature alignment with the task gradient. It cannot by itself identify why documents created the alignment, or predict generalization.

Six one-step tests, ceiling USD 4, no retries or persistent full-model downloads. Temporary low-rank files outside OneDrive. Validate hashes against previous manifests. Check active queues for any billing stops.
