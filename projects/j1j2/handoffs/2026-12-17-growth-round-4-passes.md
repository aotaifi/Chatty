# Growth round 4 at 8x8 passes (FN-lead, 2026-12-17)

## What was built
A fourth stored round of the 8x8 whole-state loop in which the form was grown by a derived rule before the refit.
Start: stored psi_3 (one symmetric pair product, 1.94(20)e-4 above K in fixed-node energy). Form: psi_3's pair product
plus 16 copies of it with the two sites of a bond exchanged, coefficients free from zero, copies tied to the pairing.
Result: fixed-node energy below psi_3 by 1.35(22)e-4 relative (6 sigma), predicted 0.9-1.5e-4 before the round.
Gap to K is now 0.67e-4. Records: theory items 78, 80-86; TRIED_IDEAS S178, S179; runs/j1j2/wsloop_8x8/r4.

## Why
Rounds 1-3 stalled because the step's unstored part sits at the zeros of the pair product (S174, S176). Item 78a
(reviewed): that unstored part is exactly a combination of bond-exchanged copies. A copy is the incumbent read at the
exchanged configuration, so the grown form is a truncated first-order operator on the pair product (item 81a).

## Rejected, and why
- Jastrow, environment-dressed pairing, random products as growth families: first-order share <= 0.04 (S176, S180).
- Fixed-node slope as the growth target: beyond ordinary training it is a ~2% effect per step at 6x6 (S181).
- Skipping the grade after the fit looked broken: the "34x variance" reading was withdrawn; the tail is also in the
  control and near-cancellation is normal for the step itself (median q 0.11). Items 81, 83.

## Not shown yet
- That the copies carry the gain: the control (same refit, inert copies) is being graded.
- A second grown round (G1 needs two). Named risk: its predicted gain 0.25-0.6e-4 needs four times the chains.
- The variational stored share of round 4 (unmeasured).

## Three things to understand
1. Growth here does not compress the step; it keeps the 16 most useful of its 256 bond terms explicit, at about
   17 times the cost per amplitude.
2. A statistic about cancelling rows must be read against the target's own value; the step is itself a near-cancelling sum.
3. The prediction matched in the product of two factors (stored share, fixed-node to variational ratio) that were not
   separately measured.
