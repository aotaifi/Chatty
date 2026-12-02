# 2026-11-03: pretrained learned correction map, and relaxing the FN constraint (both closed, no runs)

## What was proposed
The PI's "LLM recipe": pretrain on exact small clusters (16-40 sites) a model that maps (x, the guide's local ratios
psi(y)/psi(x)) to the log-amplitude correction of the multi-round FN fixed point, then use it in place of the Jacobi
factor e^{c f_J} on a 10x10 ViT guide. Graded by the FN energy at 10x10.

## Why it was closed
- The multi-round target does not exist. For any a > 0, H_FN[a] a = H^s a (the blocked diagonal V_a exactly replaces
  the blocked bonds). A fixed point a = phi[a] therefore makes s*a an eigenstate of H. With an approximate sign the
  rounds never settle (Astra, cj-cc17b9b84ecf).
- The learnable remainder is one round beyond c* f_J. That is ~8% of a round, and f_J is already worth ~1.7 exact
  rounds, so a perfect learned map adds less than the 0.2e-6 kill line. The real gap (4.37e-6 vs a floor of 0.83e-6
  under s_G) is storage in the base network, which a correction rule does not touch.
- Transfer risk on top: the correction depends on the guide's own errors (PP at 6x6 vs ViT at 10x10).
  Astra's guess for success at 10x10 was 25-35%.
- Relaxing the FN constraint instead: released node costs Delta_B 0.385/site, gamma-FN got 26% of the gap, and
  Sorella's group moved on to VMC + Lanczos. Not novel.

## Rejected alternatives
- A bond-sum learned map trained on E_FN by Hellmann-Feynman (dE/dtheta = sum_x phi^2 dV_a/dtheta). The formula is
  correct (Astra), but it inherits the same small ceiling.
- Astra's oracle ceiling test at 6x6. It would be the right first test if the idea were reopened.

## Three things to understand
1. H_FN[a] a = H^s a for every positive a. FN amplitude rounds at a wrong sign have no interior fixed point.
2. The project's f_J is ln[K_A / ((H_xx + V_A - E')|A|)], divided by an extensive K_A. It is not a sum over bonds, so
   it is not exactly size-consistent.
3. What remains open is storage capacity: the sum of two pair-products reaches 3.26e-6, and its "more parameters"
   control is still running.

PLAN.md "What we understand" still says the fixed-sign loop "converges to phi*". By point 1 that is a hypothesis for
a wrong sign; the PI has not yet decided whether to reword it.
