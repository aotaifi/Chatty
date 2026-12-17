# Predictions and scope fixed before the new calculations

2026-12-17. All computations below are deterministic CPU sums and eigensolves.
The requested exact-diag skill was not found in either available skill tree;
the Hamiltonian construction, cofactor implementation and SciPy eigensolvers
are instead reused/adapted from the already checked sibling investigations.
No new external package is needed.

## Two containers and a control

1. `lanczos_pp`: normalized `(1 + beta (H - E_anchor)) D_f`, all pairing entries
   refitted each round, only one stored Lanczos factor. At beta = 0 its tangent
   holds **100%** of the old PP's lost direction [exact]. At beta != 0 the next
   step contains `beta H^2 D_f`, which is not generally in its tangent. Thus a
   successful first round is guaranteed in the small-step limit; sustained
   capture is not. This is a fixed-degree polynomial, not a nested Krylov state.
   It remains a singlet, but is not size consistent.
2. `exchange_backflow`: one determinant of
   `f_eff(x) = f + sum_b theta_b A_b(x) (Q_b f Q_b^T - f)`,
   `A_b(x) = (1 - sigma_i sigma_j)/2`. All pairing entries and bond coefficients
   are refitted; no layer is appended. At theta = 0 the old state is exact.
   Its new tangent is `A_b D'_f[Delta_b]`, so it is **not blind at zero** in
   general. There is no completeness theorem. Its second-order terms are
   `sum_bc theta_b theta_c A_b A_c D''[Delta_b,Delta_c]/2`, including undesired
   mixed bonds. Its local gates preserve spin flip, not necessarily total spin.
   It factorizes for independent fragments with block-diagonal f and no
   cross-fragment bonds. Cost is one determinant plus an O(B N) assembly.
3. `pp`: same refit with no added coordinates. The lost share of a first-order
   infinitesimal step is zero by definition. Finite-step curvature may recover
   some, and a not fully converged starting PP still has ordinary tangent gain.

The backflow definition is a concrete, reproducible representative, not the
whole backflow class or the October network. Rank it as the candidate with a
possible size-consistent future; retain `lanczos_pp` as the exact first-round
control and alternative with a known factorization obstruction. No projected
4x4 optimum is used: that tiny symmetry sector was already shown to saturate.

## Enumeration and rounds

Use unprojected real singlet pair products on 2x6 and 4x4 periodic tori, plus
an optional 2x8 geometry control. Full Sz=0 spaces are enumerated. Forward
periodic bonds are counted with multiplicity; duplicate undirected edges at
width 2 are merged by adding their couplings. These ladders are not square
finite-size scaling. Seeded dense f is optimized in the unrestricted PP family
with an explicit finite iteration cap; report its remaining gradient, never
call a nonconverged endpoint a variational optimum.

Each of four rounds constructs the exact normalized target
`psi - tau (H - E) psi`, tau = 0.08/J1, then minimizes its squared physical
amplitude distance from the stored family using deterministic L-BFGS-B.
The same target rule and stopping settings apply to all families. Report
fit gradient and status, overlap error, state displacement, variance, E_var,
E_FN, FN eigen residual, sign-change Born weight and total S^2. No FN energy
acceptance gate is imposed: worsening must remain visible.

At entry measure the normal residual, all bond-copy capture, greedy count for
half capture, Jastrow and backflow tangent capture, and near-zero concentration.
At later rounds measure capture in the current container tangent. Fixed-node
energies use the actual lattice Hamiltonian with removed sign-violating
off-diagonal elements and the corresponding ratio diagonal. No log loss,
clipping, training samples, walkers or uncertainty estimates are used.

## Identities and deliberately broken controls

- Two-spin singlet energy -3/4, full 4x4 energy against the checked sibling
  Hamiltonian, spin-singlet norm, Hermiticity and FN bound/guide identity.
- Bond-transposed PP identity versus the wrong exchange sign.
- Cofactor derivatives, including singular matrices, versus omitted contraction.
- Finite-difference gradients for both containers versus frozen/omitted terms.
- Simple-node inverse-minor pole 1/epsilon versus the false 1/epsilon^2 count.
- Independent rank-2 channels versus a single rank-one coefficient matrix;
  a determinant's mixed terms are not the target's bond-diagonal coefficient matrix.
- Independent two-level fragments: sum versus product; the product includes
  disconnected doubles while the truncated sum omits them.

Completion requires the good versions to pass and each deliberately broken
load-bearing alternative to fail. Raw arrays, traces and command records stay
in the prescribed scratch folder; compact tables and code stay beside this file.

## Geometry correction after the first base calculation

The 2x6 torus with the specified periodic bond multiplicity has an exact rung
singlet product at J2/J1=0.5. Seed 1201 reached E/N = -0.75 with variance
5.94e-12, and two amplitudes below 1e-16 triggered the FN zero guard. The first
attempt is retained in `rounds.log`; its near-zero residual capture fractions
are not evidence. It is now a known-case/skip result, with undefined capture
fractions. Replace that comparison geometry with **3x4** before running its
base or any stored rounds. The odd periodic circumference is a geometry
difference, so these two sizes cannot establish a square-lattice exponent.
