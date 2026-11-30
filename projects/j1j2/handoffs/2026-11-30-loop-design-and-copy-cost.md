# Handoff 2026-11-30: what the loop is, why it has not beaten the baseline, and the one experiment that decides it

For a reader who was not in the session. Sources: PLAN.md (top three blocks), docs/theory/2026-11-26_resting_energy.md (sections dated 2026-11-30), TRIED_IDEAS.md sections L and M.

## What was built or settled
- The loop, written at the top of PLAN.md: amplitude round under a frozen sign, copy, sign change, repeat; one exact Lanczos step + fixed node at the end.
- An index audit: TRIED_IDEAS.md gained 147 tested ideas (S rows) and 51 written-but-never-run ideas (W rows) from 11-17 to 11-30. Grep it before proposing anything.
- One agreed experiment with a stopping rule (PLAN.md 'PI TASK 2026-11-30 (evening)'): three laps at 8x8 against the baseline -0.498946(5)/site at equal cost. Pass = more than 3 sigma below. Fail = stop piece tests, bring the PI the one limiting number; the PI decides.
- Two exact results (theory note, with toy checks and broken versions):
  1. The fixed-node factor equals a Lanczos factor with a configuration-dependent step, -1/W(x), W = H_xx + sign-violation sum - E'. Both factors need only the base's one-swap sums, so lap 1 can be computed exactly at baseline cost with nothing stored.
  2. A bond-by-bond upper bound on the energy lost by a signed copy: weight |H| phi_x phi_y (linear in each amplitude); turning a kept bond into a violating one costs at least 4 times that weight; the reverse costs nothing; where both violate only the ratio matters.

## Why (the understanding)
- At 8x8 a stored round plus Lanczos tied the baseline (P29: -8.5(6.1)e-6). The final Lanczos step absorbs the part of a round that looks like a uniform step; only the part from the varying step size survives (measured shares 0.38 at 6x6, 0.32(12) at 8x8).
- The copies trained so far use only the 'both violate' term with the sign supplied from outside, so they cannot store sign changes.
- The true sign is non-local (a far swap flips the sign near a bond on 5-19% of bonds at 6x6, ~3% plateau at 8x8), so the inner sum cannot be cut to nearby bonds.

## Rejected today, and why
- Re-weighting the copy fit by the energy's own norm: Astra's counterexample (relaxation term); toys gain ~2%.
- Longer sums as network inputs: 0.59 -> 0.75 of round 2 at 6x6, and they cost as much as the exact round at 8x8.
- Locality of the inner sum: fails at 6x6 (exact sign too) and at 8x8.
- 'Surviving share from moments of H': my model, refuted on the exact 6x6 table (the stored round raises the plain energy).
- One-spinon-pair terms: they are the tangent space of the optimised pair product. Continuous-phase training: equals the neighbour-sum rule seen in the complex plane; known to stay at the Marshall sign.

## Three things to understand to follow this
1. Baseline = base wave function x Lanczos factor, then fixed node. Lap 1 differs from it only by the fixed-node factor.
2. The sign for the 8x8 experiment comes from the Lanczos step (flip where its factor is negative), stored in a signed pair-product sum; the neighbour-sum rule (R1) is the fallback because it costs 10-23 H100-h per round there.
3. Everything decisive is at 8x8: exact lap gain, what each copy keeps, and whether a flip pays after the next lap. 6x6 near-exact tests overstate the difficulty.

## Open, owned by the amp lead (session local_15c8f868), reporting physics numbers to FN-lead
K, P0, E1, S1, S1_PP, EJ4, EJ13, B1, Eb at 8x8 (expected 2 December); 6x6 checks: both factors on the base (prediction N <= 0.615), four-case sum against the measured stored-sign loss 0.29e-6; lap-2 loss design. Technical matters (speed, cards, queues) go between the PI and the amp lead directly.
