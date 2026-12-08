# 8x8 stored loop from a bad SIGN and bad AMPLITUDE start: M_0 = Marshall x |B_0| (amp lead, 2026-12-08)

Approved by FN-lead 12-08 (delta_today 'YES to the bad-sign start'); PI's third goal part (bad sign and bad amplitude, both stored).
Companion of docs/designs/2026-12-07_poor_start_stored_loop.md (r8x8_poor): same sizes, gates, grader, fit and copy class; only the start's sign differs.

## Start
M_0(x) = m(x) |B_0(x)|, m = Marshall sign (-1)^{N_up on sublattice A}, B_0 = rb8_prod params_00100 (consts r8x8_poor/inputs/consts.json for |B_0| only).
Sign disagreement with K on B_0's Born rows: 1.465(19)e-2 (sign_BK, broken-case row), vs 8.5e-4 for B_0 itself.
|M_0|^2 = |B_0|^2, so B_0's Born pool (r8x8_poor/pool, 449,920 beta=1 rows, 640 chains) IS M_0's Born pool: no new sampling.

## Pipeline (each step = one worker brief; same code paths as r8x8_poor unless named)
0. Code: guide mode 'M0' = m(x)|B_0(x)| (and its one-hop ratios m(y)/m(x)|B_0(y)/B_0(x)|) beside P0/K/E1 in the grader and in s3_targets. Known cases before any grade:
   (a) mode M0 with m replaced by sgn(Re w B_0) reproduces P0 ratios to 1e-12 on 1000 pool rows; (b) sgn(M0) vs K on the pool = 1.465e-2;
   broken version: m on the wrong sublattice gives the negated sign on NN exchanges and must fail (a).
1. E_L[M_0] pass on the pool (one-hop ratios of |B_0| with Marshall signs; CPU array as targets2_cpu). Gives alpha_1^M, E^M, Var^M (vmc_moments estimator on
   the same rows, two halves of the chains as the two seeds), u_1^M = 1 + alpha_1^M (E_L - E^M), and round-1 observables (below).
2. Grades, 8 paired chains each (seeds 3101+j, X0_pair_j re-drawn from the pool for M0 by the same make_x0 code): P0^M = M_0, X1^M = M_0 u_1^M (signed).
3. Round 2+: targets on the pool from the stored psi_1 (nsum_on target from round 2, AMENDMENT 6), fit d_2 (same NetD class, same weights rule), off-pool check on the
   previous grade's walkers, grade psi_2; repeat while the stop rule below allows.

## Per-round observables (all on the pool, Born weight of psi_{k-1} via the pool weight rule; chain bootstrap)
- D_k: sign disagreement of psi_k with K, total and the share on the smaller-|psi_k| half (near-node share).
- flipped weight of the neighbour-sum rule and of the Lanczos step (u_k < 0); their cure/spoil split against K (as sign_scan overlap (ii)).
- step-weight share of the u_k < 0 rows: sum_{u<0} p |u-1| / sum p |u-1|.
- alpha_k and Var_k(E_L)/N of psi_{k-1} before its grade (FN-lead predicts each round's gain from |alpha_k| x Var_k).
- copy fit error (held-out, same metric as r8x8_poor) overall and on the smallest-|psi| decile.
- graded E_FN(psi_k) and the paired gain against psi_{k-1}.

## Registered before the run
FN-lead (resting_energy.md item 7 + 12-08 message): round-1 cure share of the Lanczos flips >= 90%, falling toward the 58% measured at B_0 as D_k nears 1e-3;
gap shrink per resolved round >= x1.3; item 7 (a) neighbour-sum flips < 1/10 of D in round 1 (note: at 8x8 every neighbour-sum flip row is also a Lanczos
flip row when alpha_code < 0 and c < 0 everywhere, review 12-08 item 5c; check c's sign for M_0's alpha first), (b) D falls with the gap, (c) floors near the
below-copy-error weight, (d) neighbour-sum removes isolated wrong rows re-introduced by copies from round 2.
PASS (D1-type): two consecutive stored rounds each lower E_FN by > 3 sigma_diff, with D_k measured each round. KILL: first stored round's copy loss exceeds its gain.
Stop: a round whose predicted gain |alpha_k| Var_k is below 3 sigma_diff of the grade (~5e-5/site at 8 chains) is not graded.

## Cost (measured rates; theorie A40 63 s/block X1-type, ~3.3 s/block P0-type, 290 blocks; CPU E_L pass ~300 core-h)
| step | resource | amount | H100-h equivalent |
|---|---|---|---|
| 0 code + known cases | CPU | minutes | 0 |
| 1 E_L[M_0] pass | theorie CPU | ~300 core-h | 0 |
| 2 P0^M + X1^M grades | A40 (or H100 when free) | 2 + 41 A40-h | ~3.1 |
| each stored round k >= 2 | CPU E_L pass + fit + 1 grade | ~300 core-h + ~1 A40-h + 41 A40-h | ~3 |
Two stored rounds after round 1: ~10 H100-h-equivalent. 8x8 spend so far on the PI task (r8x8_poor): 0 Paderborn H100-h; theorie A40 ~33 h done (P0, X1F) + X1 copies
running (~41 A40-h) = ~5.3 H100-h-eq at 14x; with r8x8_poor round 2 (~6) and this start (~10) the total stays near 21 of the 30 H100-h ceiling.
Wall time is set by our 3-GPU theorie cap: ~14 h per X1-type grade of 8 chains; Paderborn H100 is used whenever it starts.
