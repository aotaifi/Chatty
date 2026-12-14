# 2026-12-08 evening: pair-product tables, the copy re-posed, and the test the PI approved

For a reader who was not in the session. Full derivations: `docs/theory/2026-11-26_resting_energy.md`, items 33-44.
Plan entry: `PLAN.md`, "PI TASK 2026-12-08 18:06" (all PI messages verbatim, arms, registered predictions).

## What was built (on paper, toy-checked; scripts in `ansatz/code/toys/`)
- For a pure pair product psi_f = eps det f[U,D], one N x N table M(x) gives every multi-exchange amplitude ratio as a minor
  (item 34a; REVIEWED by a blind worker: holds with NET flipped sets and sign (-1)^k; my per-bond sign rule was wrong and is withdrawn).
- An exchange maps a pair product to a pair product: P_b psi_f = -psi_(f with the bond's two sites swapped) (item 38a, toy 4e-12,
  NOT yet reviewed). So one round on a sum of pair products is exactly a longer sum of pair products, each with its own table.
- The copy re-posed (38c): compress a long sum of pair products into a short one. Store and target are the same kind of object and the
  store keeps the neighbour information by construction.
- Sums over symmetry images and several determinants are exact and linear (37a); a two-body Jastrow is exact (37b); an RBM factor
  keeps a table but loses the pairwise form (37c); deep factors / backflow lose it (37d, record P10).

## What the PI approved (18:59) and why
Test repeated copying into a short sum of symmetry-summed pair products from a symmetric start, arms FIXED (3 terms, refit every
round) and GROWING (one term per round), graded against exact rounds at 4x4, 6x6, 8x8. Reason: two derivations of its outcome
disagree by a factor ~18 (my counting: ~1/N per added term; records P22/P31: 0.49 at 6x6), and the PI wants to know whether gains
accumulate at fixed representation size. The amp lead runs it; the FN-lead only receives statements.

## Rejected or parked, with the reason
- Generating determinant det(1 + uA) as a new closed family: it is only another pair product (item 40a, toy 1e-13). Withdrawn.
- Pfaffian fix for the bond-pairing constraint: gives a site-wise spin rotation, no bond correlation (40c). Dead on paper.
- Exact bond-paired sum: contains a #P-hard counting problem; tractable only for low rank or local structure (40d; 2111.14148 abstract).
- Local construction (signed cluster factors on table minors, 40e; singular-mode split near nodes, 42; node shift as a local rule, 43):
  PARKED by the PI until the test shows it is needed. Unreviewed; toys on an illustrative d-wave state, not ours.
- My item-35 inference of a "sign floor" is refuted by the interim round-1 result (sign part = about half the round's gain while the
  Born-weight disagreement with K moved by 6%).

## Three things to understand
1. The copy fails in the records because the correction needs neighbour information one hop further per round; a store made of pair
   products carries that information in its tables, so its copy error is pure approximation error of a short sum.
2. Any single determinant or Pfaffian with fixed couplings is a free-fermion rotation, i.e. just another pair product; a swap is a hop
   there and back with no double occupancy in between, and that projection is the hard part.
3. Nothing after item 38a is reviewed. The test, not more construction, decides the next step.

## Owed
Review of items 37-44 (38a first); equation-board blocks; full read of 2111.10420 and 2311.09450 (abstracts only so far);
stale PLAN lines PL:229 and PL:263.
