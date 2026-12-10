# Stored amplitude loop at 8x8 from a poor start: round 1 works, round 2 does not compress (2026-12-10)

## What was built and measured
- Start P0 = sgn(Re[w B_0]) |B_0| (rb8_prod step 100): FN -0.498418(11)/site, 5.2e-4/site above K (-0.4989409(41)).
- Stored round 1: psi_1 = P0 * prod_j (1 + d_j), with d fitted to alpha_1 (E_L[P0] - E_1). FN -0.498760(9).
  The exact step in the same family, P0 * (1 + alpha_1 (E_L[P0] - E_1)), gives -0.498796(7).
  Kept share 0.905(29), gain 3.42(14)e-4/site (24 sigma). Run: runs/j1j2/r8x8_poor/grade/P0F.
- Stored round 2: same class, same fitter, held-out eps_2 = 0.87 (eps_1 was 0.106). It captures 0.24 of an exact
  round-2 step that is itself only 5.9(1.0)e-5/site. Not graded. Run: runs/j1j2/r8x8_poor/round2.
- FN-lead decision 12-10: D1 is 'not done: round 2'; the PI decides whether to close it.

## Why
The PI's done-test D1 needs two consecutive stored rounds, each with an FN gain > 3 sigma_diff. Round 1 passes.
Round 2 is expected to gain ~1e-5/site, against 3.6e-5 at 3 sigma; resolving it would take ~40 H100-h-eq.

## Rejected
- Refitting with more regularisation: the absolute residual grew (0.022 vs 0.008 rms) while the target shrank.
  The class cannot represent the target, so tuning cannot help.
- Loosening the off-pool line and grading anyway: the line is miscalibrated, since its 0.5x broken version also
  stops, but the gain would not be resolved at affordable cost.
- Grading the exact round-2 guide P0D-U: 100-137x the cost of P0D per step, ~300 H100-h-eq.

## Three things to understand
1. The family matters. The round-1 fit trained against E_L of P0 (the real guide), so its copy is in the P0
   family. The first kept-share attempt graded it against the K family (X1) and failed its own known case.
2. The reach rule: E_L[psi_1](x) contains psi_1 at the neighbours, hence d_1 at the neighbours, hence the base
   two hops out. A copy whose inputs reach one hop captures round 1 (eps 0.1) but not round 2 (eps 0.87).
   The same mechanism stopped round 2 from the trained network on 12-04.
3. The open route (the FN-lead's hypothesis, design on paper first) is a class whose round-2 copy keeps reach one.
   The symmetric pair-product GROWING class kept 1.01 at 6x6 round 2 (runs/j1j2/ppsum_6x6), but at 8x8 it did
   not fit beyond T=1: spikes where |K| is smallest (runs/j1j2/ppsum_8x8_fitK).

Side result, same day: K projected onto the full point group (PK) lies 2.98(18)e-4 relative below K variationally.
At 6x6 the FN gain from such a projection is 0.70 of the variational gain. The 8x8 FN grade of PK is running
(runs/j1j2/symK_8x8).
