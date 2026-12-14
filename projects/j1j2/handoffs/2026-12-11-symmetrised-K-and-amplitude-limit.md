# 2026-12-11: symmetrised K, why the copy fails, and the limit of amplitude repair (FN-lead)

Written for a reader who was not in the session. Full record: docs/theory/2026-11-26_resting_energy.md items 54c-61;
PLAN.md blocks dated 12-10/12-11; Astra's files in docs/theory/astra_copyfail_20261211/.

## What was established
- One fully symmetric pair product fitted to K (8x8, 1024 images, 8x K's cost) is 0.6-1.6e-4 (relative) above K variationally
  (runs/j1j2/ppsum_8x8_fitK/). Sums of 3 or 5 fitted to K on K's samples fail: rare rows at K's smallest amplitudes carry the
  residual (top 5 rows: 61%). Closed for fits on K's samples.
- K's fully symmetric part PK is 2.98(18)e-4 below K variationally at 8x8 (runs/j1j2/symK_8x8/). Exact 6x6: symmetrising three
  stored states gives fixed-node gain = 0.70 x variational gain and halves the sign error (runs/j1j2/symK_6x6/).
  8x8 fixed-node grade of PK: asked, cap 35 H100-h-eq, not yet back.
- D1 (PI task, two stored rounds at 8x8): round 1 passes (24 sigma); round 2 NOT passed, not graded. Its target is a 4.3-fold
  cancellation of two large terms in the copy's coordinates (item 59a). Cause "not established" (class, fit or inherited error).
  Closing D1 is the PI's call.
- Astra, mechanism (ANSWER_mechanism.md): two separable failures. (A) the next correction is not approximated in the class;
  (B) finite samples from the guide leave rare small-amplitude directions unconstrained (the loss is regular, its estimator is not).
- Item 57b: the loop with free step sizes stays in the Krylov space; the fixed-node correction adds directions that change
  amplitudes only (exact gradient formula verified on 4x4, docs/theory/item57_toy/).
- Item 61 (exact, paper): the best fixed-node energy reachable by changing amplitudes at frozen signs equals the best variational
  energy with those signs, E*(s). So E_var >= E_FN >= E*(s) >= E0, and the fixed-node error splits into an amplitude part and a
  pure sign part bounded by (exact weight of wrong signs) x (h_W - E0). Record P21 already measured the amplitude part at 6x6: >= 81%.

## Decision and why
Item 60 chose "improve amplitudes at frozen signs" before "repair the determinant fit" (Astra's order: direct energy optimisation
of the determinant class, then a repaired fit with a defensive sampling envelope, then stored projection). Item 61 then showed that
route ends at the same storage wall as the copy: what the projection does not repair must be stored as amplitude ratios, and
records P7, AR2, C16 say that correction is a function of the local energy, not a local two-body factor. The exact 6x6 check
('AMPLITUDE STEP 6x6', amp lead) is still worth its small cost: it gives E*(s) for network guides and tests the walker-free surrogate.

## Rejected
- More fits of sums to K on K's own samples (mechanism B). - Grading D1 round 2 (expected gain 1e-5/site vs 3 sigma line 3.6e-5).
- Direct differentiation of the fixed-node energy by walkers (records C14: 137x cost; C15: noise at 8x8).

## Three things to understand
1. Penalty form (61a): <phi|H_FN[psi]|phi> = <phi|H|phi> + sum over sign-flip pairs |H_xy| a_x a_y (rho_x - rho_y)^2, rho = phi/psi.
   Everything in 57b and 61 follows from it.
2. Equal cost is the bar: PK costs 8x K; a fitted determinant at the same cost is still 3.1e-4 above PK; Lanczos is ahead of the loop.
3. Predictions registered before data are in items 56, 59b, 60, 61e; my misses (54c energy line, kappa, 60% bet vs record P21) are
   recorded beside them.

## Open
Astra consult 2 (cj-41e5380dc41c) to finish ANSWER_alternatives.md; 8x8 grade of PK; 6x6 amplitude-step numbers; equation board
not yet updated with 55b, 57b, 59a, 61; nothing committed.
