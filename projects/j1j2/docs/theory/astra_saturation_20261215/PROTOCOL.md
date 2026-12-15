# Saturation of a stored loop, and how to go past it (blind consult, 2026-12-15)

Model: spin-1/2 J1-J2 Heisenberg, square lattice, periodic, J2/J1 = 0.5, S^z = 0. Lattice fixed-node Hamiltonian in the usual
(ten Haaf / van Bemmel, sign-flip potential) form; E_FN[psi] is its ground energy for guide psi; E_var[psi] the variational energy.

## The loop
State psi_k in a parametric form F. One round: target t = (1 + alpha (Lambda - H)) psi_k, optionally times a "fixed-node factor"
(one Jacobi sweep of the fixed-node equation, strength c; c = 0 switches it off); refit the WHOLE state in F to t by minimising
infidelity on samples of |psi_k|^2 (warm start psi_k); the refitted state is psi_{k+1}. alpha (and c) are chosen each round to
minimise the target's variational energy on a pool.

## Data (8x8, F = one pair product (Pfaffian) with 2016 pair parameters, projected on the full space group and spin flip; start = a
## poor 31-parameter pair product). All rounds chose c = 0.
| round | step size D (infidelity psi_k vs target) | held-out fit infidelity I | I/D | share of the target's variational gain kept | E_FN above our reference (relative) |
| start | | | | | 3.20(5)e-3 |
| 1 | 3.3e-2 | 1.97e-3 | 0.06 | 0.99(2) | 5.56(22)e-4 |
| 2 | 3.3e-3 | 1.26e-3 | 0.39 | 0.85(8) | 2.75(14)e-4 |
| 3 | 1.5e-3 | 0.96e-3 | 0.65 | 0.22-0.31 | 1.94(20)e-4 |
At round 2 the pool preferred c = 0.8 over c = 0 by 2 sigma (not accepted). The reference (0 on this scale) is a large neural
network + one Lanczos step, fixed node.

## Questions (answer each on paper first, then check exactly on 4x4 = 12870 S^z = 0 configurations, or 4x4 with symmetry)
Q1. What stops the gains? Give the candidate mechanisms, the equation for the kept share per round under each, and the measurement
    (on quantities such as D, I, tangent-space projections, fit effort) that separates them. Check on 4x4 in at least two forms,
    one of which can move the sign (e.g. a small pair product or a two-determinant form), by running the loop with an exact fit
    (true minimum of the infidelity in F) and with a truncated fit.
Q2. Growing the form between rounds. Suppose we multiply or add a new piece that starts as the identity, so psi_k is kept exactly.
    (a) Is there a criterion, computable at the current state, that ranks candidate pieces by the gain they will give (variational
    and fixed-node separately)? Relate to known adaptive constructions in other fields if any apply; state the theorem and its
    assumption. (b) Candidates to rank on 4x4: longer-range two-body Jastrow, three-body or plaquette (correlator-product) factor,
    one RBM hidden unit, a second pair-product term (sum of two), a pair product with site-dependent backflow, one explicit Lanczos
    parameter (1 + a H) psi. Report for each: criterion value, actual gain in E_var and in E_FN after re-optimising everything,
    and whether the criterion predicted the order. (c) Does greedy growth keep earlier gains (monotone in E_var? in E_FN?) and
    where does it stop? (d) Which of these pieces would you expect to keep working at 8x8 and beyond, and why (locality, size
    consistency, cost)?
Q3. The fixed-node factor (c > 0) at the point where the c = 0 loop has stopped. (a) Does one round with c > 0, refitted in F with
    |psi|^2 weights, move E_FN down or up there? (b) Compare with direct descent of E_FN in F (exact gradient) from the same
    point, and with growth of F ranked by the E_FN criterion of Q2(a). (c) Is there a way to use the factor (or the converged
    fixed-node state) so that the loop's resting point is the form's E_FN minimum rather than its E_var minimum? Give the
    fixed-point equation and test it on 4x4.
Earlier related work in this folder's sibling ../astra_loop_principle_20261214/ (ANSWER.md, ANSWER_followup.md, scripts) may be
reused; do not assume its conclusions carry over to forms with moving signs.

## Deliver
ANSWER.md in this folder: for each question the paper argument (exact / conditional / conjecture labelled), the 4x4 tables, the
script(s) that made them, and a short list of what would NOT transfer from 4x4 to 8x8. CPU only, no cluster jobs, no deletions,
write only in this folder (scratch work under /scratch/a/A.Otaifi/astra/2026-12-15_j1j2_saturation/).
