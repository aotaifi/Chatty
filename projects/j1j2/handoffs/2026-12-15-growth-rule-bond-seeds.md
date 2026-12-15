# Growth rule for the pair product: bond-transposed seeds (2026-12-15, FN-lead)

**What was found.** After three stored rounds at 8x8 the loop stalls because the stored form (one fully symmetric pair
product) can follow only 0.30 of the next improvement step (0.70 one round earlier); the fit itself is complete.
The part it cannot follow is now known exactly (theory doc item 78, reviewer-derived, rechecked): for an unrestricted
pair product it is a sum, over the bonds of the Hamiltonian, of pair products whose pairing function has the two sites
of that bond transposed, P D_(Q_b f Q_b^T). Each seed differs from the stored pairing by a rank-2 matrix, so the
expansion of the determinant stops at second order with no remainder.

**The rule.** Add pair products seeded by Q_b f Q_b^T, chosen by the first-order score b_k^2/K_kk, each entering with a
coefficient that starts at zero (the stored state is kept exactly), then refit everything. At a restricted 4x4 form
this lowered the fixed-node energy at each of three stages; at 4x6, 16 of 96 seeds hold 0.77 of the missing part.

**Why.** The PI asked for a rule that reads the degrees of freedom to add off the correction the form cannot absorb.

**Rejected, with reason.**
- Two-body Jastrow, environment-dressed pairing, products of old directions: hold 0.004, 0.03 (null 0.037), <= 0 of
  the missing part at 8x8 (S176). They are first-derivative or multiplicative pieces; the missing part is additive,
  second order, and sits where the stored state is nearly zero (0.66 on a tenth of the rows).
- The fixed-node factor as the copy target: 3.0 sigma worse at 8x8 (S175).
- Aiming rounds at the slope of the fixed-node energy inside the same pair product (item 75): the reviewer's exact
  small cases give only 4.5% headroom and a slope that is harder to hold than the variational residual. Kept for the
  networks, where the headroom is 40-55% at 6x6 (S169) and one cheap sweep gives the direction (item 77).

**Not shown yet.** That a FEW seeds are enough at 8x8 (exact closure needs all 256). The score on existing 8x8 rows
is asked of the amp lead ('BOND SEEDS 8x8'), with predictions and a kill line in item 78. No fourth round has run.

**Three things to understand.**
1. A spin exchange on a pair product is again a pair product with two rows and columns of the pairing swapped; that is
   why H psi is a sum of pair products and why no cheap multiplicative factor can hold it.
2. The first-order score ranks seeds but does not guarantee the finite gain after refitting (4x4: the top-scored seed
   gained a third of the best one).
3. A fixed number of added global pieces is not size consistent; this is a route for the small network at 8x8, and
   the transfer to the best network needs its own argument.

Records: docs/theory/2026-11-26_resting_energy.md items 73-78; docs/theory/astra_growth_rule_20261215/ANSWER.md;
TRIED_IDEAS S174-S176, P22-P32.
