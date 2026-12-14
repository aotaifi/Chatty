# 2026-12-08 evening: step back, the one-step claim becomes the critical path

Written by the FN-lead for a reader who was not in the session. Follows `2026-12-08-roles-sign-floor.md`.

## What changed
- PLAN.md now opens with the PI's eight questions (verbatim) as the set the project must answer at the end, with a
  status line each and a minimum bar.
- Step-back verdict (PLAN.md, "Step back 2026-12-08 evening"): SIMPLIFY. The critical path is the one-step claim:
  a cheap network + one exact Lanczos step + fixed-node run, against training the network longer at equal cost
  (D3 at 8x8, then 10x10). The many-round stored loop waits on the copy problem.
- PI decided (12-08): in the equal-cost test both sides end with the fixed-node run alone. D3 design s.8 approved,
  8x8 spend ceiling raised from 30 to 45 H100-hour-equivalents.
- Bad-sign start approved as |B_0| with the Marshall sign (training repairs signs within 100 steps, so a bad-sign
  start has to be built by hand).

## Why
Two findings are solid and both say the copy, not the exact step, is the limit:
1. A stored second round fails because the network's inputs carry only one-hop information and round 2 needs
   two-hop ratios (6x6 record 11-18: 34% lost; 8x8 S168). Theory doc items 25-26.
2. At the 8x8 bad start most of the first step's exact gain sits on under 1% of configurations (measured 12-08
   17:03; item 27), so a Born-sampled fit sees almost none of it.
The exact step itself is well understood: gain = alpha x variance, and the per-site gain does not shrink with size
until N ~ 1e4 (item 24).

## Rejected
- More copy schemes on paper: every way out of the one-hop limit is already in TRIED_IDEAS (rows listed in the
  amendment to item 26). I had proposed two of them to the PI without grepping first.
- Blurred-measure fit as a new loss (items 21-22): a blind review (item 28) showed the present fit is already the
  value-space loss; the idea only changes which rows are drawn, and its cost grows as N_c^k with round k. It
  survives only as a round-1 sampling test, and only if the approved round-1 band fit shows the tail is starved.

## Three things to understand
1. Two thresholds on the local energy decide the signs (neighbour-sum rule and Lanczos step); item 10.
2. A wrong sign on Born weight D costs about (2/3) D in relative energy, also for the fixed-node grade; the 1e-5
   bar needs D <= 1.5e-5 (items 12-13; paper only, the 4x4 check never finished).
3. Predictions are registered in the theory doc before each grade; compare, do not re-fit them afterwards.

## Open, owned by the amp lead
Flip-on grade, D_K count on K's pool, round-2 pass, round-1 band fit, bad-sign rounds, D3 arms, 10x10 constants.
Registered predictions for each: `docs/theory/2026-11-26_resting_energy.md`, items 13, 19-20, 24, 26, 27.
