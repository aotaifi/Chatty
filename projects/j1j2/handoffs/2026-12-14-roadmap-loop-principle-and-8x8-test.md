# 2026-12-14: roadmap, the loop's optimisation principle, and the 8x8 whole-state test (FN-lead)

## What was built
- docs/roadmap/ROADMAP.md: the project's understanding in words (12 statements by condition, contradictions, never tested, open questions),
  checked against the records by an independent reader. Read it first. Records now follow a four-file scheme: ROADMAP (understanding),
  PLAN.md (current only, 135 lines), TRIED_IDEAS.md (one row per idea), delta_today.md (log). Old PLAN: docs/plan_history/.
- Test 'WHOLE-STATE LOOP 8x8' (running, amp lead): start bad in sign and amplitude (pure pair product); each round the state is multiplied by a
  Lanczos factor and the fixed-node (Jacobi) factor, steps chosen jointly, and ONE whole pair-product state is refitted to it; control arm without
  the fixed-node factor; fixed-node reading each round. Predictions and stop lines: theory doc items 65, 65b, 65c.
- Theory items 65d-66 (docs/theory/2026-11-26_resting_energy.md): how the two factors relate and whether the stored loop obeys a principle.
- Sign angle closed by the PI. Kairon & Clark arXiv:2609.16308 ingested in the wiki (one correction to our old notes: item 66f).

## Why
The PI: we were stumbling; the goal is rounds that keep more than they lose, from a bad start, at 8x8 as proof of concept; cost comes later.

## Rejected, and why
- Correction on a frozen state (failed twice in round two; needs the base one more exchange out every round).
- A separate sign step or sign network (the Lanczos bracket's sign is the same test with a looser threshold and comes free).
- Reading 'Lanczos = fixed node': they share only the first step.

## Three things to understand
1. A stored round keeps the part of the requested change that lies along the directions the weights can move the state; the loop rests when the
   request is perpendicular to them, not when it is zero (kept share = 1 - fit infidelity / step size).
2. With the Lanczos factor alone the stored loop is training in another form and rests where training rests. Only the fixed-node factor's drift
   can move the resting point; nothing guarantees that helps (item 66c; Caffarel et al. show a projected loop that gets worse).
3. Guarantee: stored variational energy below the previous fixed-node energy implies the fixed-node energy dropped (66d). It cannot hold at
   training's endpoint; beyond it only the true fixed-node gradient inside the form helps, and its size inside our forms is unknown.

## Open when written
Astra review of item 66 (cj-f0cb4f998c77); round one of the 8x8 test; the 6x6 existing-data rung after the review.
