# 2026-12-09: cheap exact forms of a round, tried on paper and parked; predictions for the pair-product-sum copy test

Reader: someone who was not in the session. Full account: docs/theory/2026-11-26_resting_energy.md, items 45-52.
Reviews: docs/theory/REVIEW_items37-43_2026-12-09.md, REVIEW_items46-47_2026-12-09.md REVIEW_items50-52_2026-12-09.md.

## What was established today
- Exact 6x6, same pair-product start: our loop and conventional Lanczos both keep gaining for four rounds; Lanczos is ahead from
  round 2 (fixed-node error 2.2e-5 against 7.6e-5 at round 4). Prediction for the 8x8 second round is registered in PLAN.md.
- The idea "the next round amplifies network-type copy errors and damps determinant-type ones" was tested on copies already on
  disk and failed: all copies carry the same kind of error. My cost formula for it was also wrong (corrected form in the review).
- Exact identity (item 47a, reviewed): one layer of non-overlapping exchanges applied to a pair product equals the plain average,
  over +-1 fields on the bonds, of pair products with a field-dependent pairing.
- Three cheap uses of that identity, all parked with their deciding numbers:
  1. product of single-exchange ratios: destroyed where the amplitude nearly vanishes (overlap 0.0006, item 49a);
  2. one pair product with configuration-dependent fields: one layer 0.9988, but a full round of 8 chained layers ends above
     the start's energy (item 49c). Parked by the PI;
  3. sampling the fields: one sign only for nearest-neighbour exchanges; with the diagonal exchanges a full round has average
     sign ~0.16 at 8x8, 0.04 at 10x10 (item 50f, reviewed). A walker carrying the fields cannot beat the best single pair product
     (item 51, proved in the review).
- Literature (arXiv:1408.2567): short sums of symmetry-projected determinants converge slowly (missing energy ~n^-0.3 to n^-0.6) and get
  harder with size (3-11x from 6x6 to 8x8; weakly constrained).

## Why, and what was rejected
The copy step is the bottleneck of the loop. We looked for a form of the round that needs no learned copy. Rejected: more
elaborate coupled-field constructions (bring back one exchange of reach per layer), nested field sampling (cost and sign).

## Live now
Pair-product-sum copy test at 6x6 (amp lead): round 1 reproduces the exact round with 5 terms. Predictions for rounds >= 2
are in item 52c (fixed 5 terms stalls near half of round 2; growing to 7 never passes exact round 2).

## Three things to understand
1. Copying into a class of fixed size is variational optimisation of that class: rounds cannot pass its optimum (item 52a).
2. "Sign-free" for the field average is a property of the unfrustrated bonds only; frustration brings the sign problem back.
3. A sum of T terms is not size-consistent; the count of exact terms grows by a factor ~N per round.
