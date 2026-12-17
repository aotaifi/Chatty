# Class B determinant: exact and full-enumeration audit

2026-12-17. **Work in progress; no conclusion about validity yet.** This file
was created before the new calculations so an interrupted run leaves a record.
Scope: ADDENDUM_CLASS_B.md, ANSWER.md, and items 92–93 of the parent theory note.
CPU only; no jobs, deletions, or writes beyond this directory and the specified
scratch directory. No sampling or statistical error bars are involved.

## Definitions and checks fixed before calculation

Use the physical ordering sign and the symmetric, zero-diagonal pairing matrix
of `lost_part_check.py`. For a bond, use the canonical factorization from
ANSWER.md eq. (3): U=(v_up,w_up), V=(w_down,v_down), v=e_i-e_j and
w=-fv+(v^T f v)v/2. Restrict to antiparallel spins. This makes Ue1 a single
row direction; a general change of rank-two basis need not define the same
finite ansatz. Pairing diagonals stay fixed at zero, as in the earlier fits.

For nonsingular F, the single-bond determinant lemma proves the proposed
linear ratio. The all-bond determinant lemma also holds there. Neither fact
alone proves smoothness of the all-bond amplitude at det F=0. The nodal claim
will be checked symbolically with exact arithmetic, including physical pairing
examples, before any smoothness claim is made.

Completion requires all eight addendum questions to be answered: identities;
same-row and fragment structure; nodes/cofactors; projected and unprojected
lost-part capture with two and free bond coefficients; spin and lattice
symmetry; four stored rounds; second-order content; amplitude/neighbour cost.
Failures of the construction are results, not reasons to omit the other checks.

Stored-round protocol: reuse the saved optimized 3x4/4x4 bases, seeds 1201 and
1202; target normalize[psi-0.08(H-E)psi]; the same L-BFGS-B amplitude loss,
140-iteration cap and tolerances as the earlier study. Refit all pairing
entries and the two bond-class lambdas, with additional free-lambda checks if
feasible. Compare the saved PP and one-Lanczos-factor rounds, whose base fits
used the 180-iteration cap. Report optimizer failures and symmetry loss.

## Status

- Read the brief, the earlier report, and items 92–93.
- Reuse gate: `lost_part_check.py` already supplies the exact spin Hamiltonian,
  cofactor fallback, tangent projection, optimizer and fixed-node eigensolver;
  `compound_check.py` supplies shared exchange contractions; `audit_results.py`
  supplies saved-state auditing and the manifest. Generic QMC/HDF5 tools do not
  implement these determinant constructions.
- Pending: exact counterexamples, enumeration, stored rounds and artifact audit.

## How this could be wrong

The rank-two factorization and its row/column choice are part of the ansatz.
An inverse-based evaluation can mask a true pole or create cancellation error.
Full enumeration eliminates sampling uncertainty, but finite optimization caps
do not establish nonlinear capacity or global optima. Projection may restore
symmetry at an extra cost and must act on amplitudes before ratios are taken.
