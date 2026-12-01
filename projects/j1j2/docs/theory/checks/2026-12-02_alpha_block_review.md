# Review of BLOCK.md (alpha of the signed Lanczos step under FN), 2026-12-01
Verdicts written before reading the source document (not read).

1. HOLDS. alpha=-1/tau: u psi = psi - (H-E)psi/tau = |alpha|(E+tau-H)psi. u<0 <=> alpha(E_L-E)<-1 <=> E_L-E > tau. Signs right; g = sgn(psi u)|psi u| is just psi u.
2. HOLDS, statement incomplete. Ratio to ground state r_n=(tau-e_n)/(tau-e_0), tau-e_0 = tau+(E-E_0)>0. |r_n|<1 for e_0<e_n<2tau+(E-E_0):
   damped without sign change for e_n<tau, removed at e_n=tau, damped WITH reversed sign for tau<e_n<2tau+(E-E_0) (block omits this band),
   amplified reversed for e_n>2tau+(E-E_0). Nothing amplified if tau > (E_max+E_0)/2 - E. "Smaller tau cleans low, pumps high": correct.
3. HOLDS WITH CONDITION. Exact 2x2 (m1=0): dE(a)=(2a m2+a^2 m3)/(1+a^2 m2); stationarity m2^2 a^2 - m3 a - m2 = 0; minimum on a<0:
   tau_var = [m3 + sqrt(m3^2 + 4 m2^3)]/(2 m2) = m3/m2 + m2^2/m3 + O(m2^5/m3^3). Limit m3/m2 needs m3>0 AND m2^3 << m3^2 (true for
   a few-mode admixture: m2,m3 ~ eps^2). Toy: tau_exact 5.8686/7.6348/0.8276 (A/B/C) = script's 2x2 eig 5.869/7.635/0.828; m3/m2 is off by
   2.5/5.9/8.9 % (m2^3/m3^2 = 0.026/0.062/0.097). For a many-body trial m2,m3 are extensive (~N), m2^3/m3^2 ~ N: the limit FAILS at large N,
   tau_var -> sqrt(m2) + m3/(2m2). "Weighted mean excitation" reading is exact only for m3/m2 (weights c_n^2 e_n^2); "balances errors" is interpretation.
4. HOLDS WITH CONDITION. (H psi)_x = H_xx psi_x + (H_off psi)_x => 1-(E_L-E)/D_x = -(H_off psi)_x/(psi_x D_x), so psi u = -D^{-1}H_off psi (one Jacobi step).
   K_x = sum_{respecting y}|H_xy psi_y/psi_x|, V_x = sum_{violating y}|H_xy psi_y/psi_x| gives K_x-V_x = -(H_off psi)_x/psi_x. Sign: needs D_x=H_xx-E>0
   for all x (alpha(x)=-1/D_x<0); holds in the toy (H_xx-E in 3.96..12.39) but must be checked when E > min H_xx.
5. HOLDS for the dependence, list (i)-(iii) INCOMPLETE. H_FN: kept H_xy where g_x H_xy g_y<0; diag H_xx + sum_{viol y} H_xy g_y/g_x (>=0). Off-diagonals
   use sgn g only, potential uses |g_y/g_x| on violating bonds only (both endpoints, not "next to"). At u_x=0: E_FN is NOT defined without a
   convention and NOT continuous. If row x has no violating bond on one side of u_x=0, it has all violating on the other; that side's potential
   ~1/|g_x| -> Dirichlet at x. Measured (trial C, row 4406, 32 bonds, 0 violating): same-sign side 3.3226e-3/site (indep. of eps), flipped side
   8.2857e-3 (eps=0.1), 8.0175e-3 (1e-3), 8.0146e-3 (1e-6); code at g_x=0 gives 8.0146e-3 (Dirichlet). Jump 4.7e-3/site > E_FN-E0 itself.
   So E_FN(alpha) has jumps whenever a row with one-sided bonds crosses u=0; "tau_FN" is an argmin of a discontinuous function.
   "Nothing ties tau_FN to tau_var" is a non-derivation, not an [exact] result; the toy agrees (A: E_FN min at mult ~1.25, not 1).

Code (toy.py copy, python3 -I; part 1 13 min, --part2 2.5 min; part 2 runs in both modes):
- FN construction correct: kept = g_x H_xy g_y<0; s>=0 (incl. g=0) -> potential H_xy g_y/g_x; rows with g=0 dropped (Dirichlet convention).
- Identity 4: max dev 6.8e-14 (A), 1.7e-13 (B), 1.1e-11 (C). Confirmed.
- alpha->0 (mult 1e-6): E_FN-E0 = 7.275e-3/4.430e-3/3.309e-3 = trial's own. Confirmed, but it is NOT a broken-version check (docstring calls it one).
- E0 <= E_FN <= E_var: holds on every constant- and row-shift line (by eye; the script has no asserts; part-2 lines print no E_var).
- Broken term: drop the sign-flip potential -> E_FN-E0 = -1.494e-1 (A), -1.358e-1 (B), -1.337e-1 (C) per site: caught by E0<=E_FN only.
  The alpha->0 check would NOT catch it (broken E_FN at alpha->0 still equals broken E_FN of psi). Script: alpha_review/mine.py, mine_out.txt.
- Reproducibility bug: trial C uses eigsh(k=8) with degenerate levels (0.830 x2, 0.898 x2) and random start vector, so C differs run to run:
  part-2 C, mult 0.5: 3.225e-3 vs 3.335e-3; E_FN(C) 3.309e-3 vs 3.323e-3 (my run). C's E_FN numbers are good to ~1e-4/site only. Fix: v0 or seed.

Weakest point: item 3 labelled [exact]. tau_var -> m3/m2 needs m2^3 << m3^2; with extensive cumulants this fails as N grows
(tau_var -> sqrt(m2)), and already costs 2.5-9 % on 4x4. Runner-up: item 5 omits that E_FN jumps at u=0 (4.7e-3/site measured).
