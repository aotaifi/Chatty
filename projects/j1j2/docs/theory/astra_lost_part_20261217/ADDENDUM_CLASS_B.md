# Addendum (2026-12-17): one specific construction to check exactly

Context: your ANSWER.md in this folder, in particular sections 2 (89d), 4 (containers) and 5 (exact small cases), and
../2026-11-26_resting_energy.md items 92 and 93 (not reviewed). Use your own notation and your existing scripts.

Construction under test (item 93). For bond b with Delta F_b = U_b V_b^T and M_b = V_b^T F^-1 U_b:
  vt_b^T = e_1^T adj(M_b) V_b^T,  u_b = U_b e_1,
  psi_B(x) = eta(x) det( F(x) + sum_b lambda_b u_b vt_b(x)^T ),  sum over the bonds whose exchange acts nontrivially on x.
Claims to check or break, exactly where possible and by full enumeration at 3x4 and 4x4 otherwise:
1. Single bond: det(F + lambda u_b vt_b^T)/det F = 1 + lambda det M_b at all orders; with N = adj(M_b)/2 instead it is a
   perfect square.
2. All bonds: psi_B/psi = det(delta_bc + lambda_b G_bc), G_bc = vt_b^T F^-1 u_c; the two-bond term vanishes when two bonds
   move the same row; block-diagonal G for independent fragments, hence factorisation.
3. Behaviour at and near zeros of det F: is psi_B finite and smooth there (simple zeros, and what happens otherwise)? What is
   the numerically stable way to evaluate it (cofactors)?
4. First-order capture of the lost part r (your eq. 6, with projection and the tangent removed) when lambda_b = lambda_1 on
   J1 bonds and lambda_2 on J2 bonds, and with free lambda_b.
5. Symmetry: total spin, spin flip, lattice symmetry of psi_B for the row version, the column version, and any symmetrised
   version you find natural. Is there a choice of the rank-one N that keeps the singlet?
6. Stored rounds as in your section 5 (same target, same fit, same caps, same seeds), refitting f and the lambdas each
   round, nothing appended: variational energy, fixed-node energy, stored share per round, against your one-Lanczos-factor
   family and the plain pair product. Report fit status honestly.
7. The second-order content: compare with [(1 + alpha H_A) psi_A][(1 + alpha H_B) psi_B] on a two-fragment toy, and with
   (1 + alpha H)^2 on a connected cluster. Which terms does it get right, which are spurious?
8. Cost per amplitude and per Hamiltonian-neighbour sweep.
Do not assume the construction works. Say plainly if an identity fails, if the amplitude is singular, or if the rounds do not
gain. Known-case check and a deliberately broken version for each new script. Write ANSWER_CLASS_B.md in this folder, early,
and update it as you go. CPU only, no cluster jobs, no deletions, nothing edited outside this folder and
/scratch/a/A.Otaifi/astra/2026-12-17_j1j2_lost_part/.
