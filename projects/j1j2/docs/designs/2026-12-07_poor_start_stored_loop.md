# Stored amplitude loop from a poor network, 8x8 and 10x10 (amp lead, 2026-12-07)
**CURRENT FORM: STORAGE poor-start block AMENDMENT 5 (12-07): X_1 = B_0 u_1 signed (mode K); psi_k = psi_{k-1}(1 + d_k(spins, B_0 one-hop ratios)), d_k fitted to alpha_k(E_L - E_k). The chain text below (floor, exp(D_k), sign frozen) is superseded. Rounds k >= 2 take the neighbour-sum sign, STORAGE AMENDMENT 6.**
PI task, verbatim (via FN-lead 12-07): "then send amp-lead to do the 8x8 and 10x10 test then what are you waiting for".
Spec from FN-lead's message (PLAN 'Running', PI TASK 2026-12-07 20:26). Owner: amp lead. Registered lines: STORAGE 'POOR-START STORED LOOP: REGISTERED'.

## Chain (8x8)
- B_0 = rb8_prod params_00100 (/scratch/a/A.Otaifi/rbmpp8/rb8_prod). Training log (train.json, +-10 steps): VMC -0.498182/site, var 0.00264;
  M1 (end) -0.498671, var 0.001481. So B_0 is 4.9e-4 above M1 in VMC, variance ratio 1.78. Step 200 has the same variance (0.00261): no reason to prefer it.
  Step 0 is the random init; step 100 is the poorest non-random snapshot on disk.
- SUPERSEDED by STORAGE amendment 4 (12-07): the chain carries the sign; X_1 = B_0 sgn(u_1) max(|u_1|,0.1), psi_k = psi_{k-1} s_k exp(D_k), s_k a reach-0 sign CNN (A50 class) or an exact flip list. (Old: sign frozen at sgn(B_0).) Round-k factor u_k = 1 + alpha_k (E_L[psi_{k-1}] - E_k).
- Round 1, exact, no copy: X_1 = sgn(B_0)|B_0| max(|u_1|, 0.1). This is grade_hl mode F (code exists, K-vs-F pair 12-02, S162), with B_0's own alpha_1, E_1.
  Why the floor: the frozen-sign amplitude |u_1| has zeros in the bulk at 8x8 (u < 0 on ~9% of pool rows); the floor caps the 1/|u| ratio at 10.
  It does not remove the tail (S162), and the Hill index ~2 is common to every guide with nodes, P0 included (tail_exponent REPORT), so errors are quoted tail-aware (95% upper).
- Stored rounds k >= 2, base-input class with reach fixed at B_0 one hop:
  psi_k = X_1 exp(D_2 + ... + D_k), each D_j = net_j(spins, B_0 one-hop ratios), the S1 inputs. ln max(|u_1|, 0.1) is an analytic term, not a fit.
  RESIDUAL fit: D_k is fitted to ln|u_k| alone (earlier D_j frozen), starting from zero output, with an L2 penalty toward D_k = 0 (lambda chosen on the held-out split).
  S168's refit fitted the cumulative target from scratch; its held-out error was 93% of the round-2 step and it blew up off the pool.
- Targets: E_L[psi_{k-1}] on a pool drawn from B_0 (Born + one tempered rung, ~450k rows after W-importance subsample, as r8x8_exp1_r2).
  Reweighting to psi_{k-1}: report the ESS share each round; below 0.1 the pool is redrawn from psi_{k-1}'s walkers before the next target build.
- Constants alpha_k, E_k: from psi_{k-1}'s moments if the sampled-constants known case passes (as 12-03), else alpha fixed at alpha_1 (12-03 deviation) and E_k = the graded E of psi_{k-1}.
- Off-pool check BEFORE any grade of psi_k: max|D_k| and the 99.99% quantile on saved walker configurations of psi_{k-1}'s grade, against the pool's.
  STOP if any walker config has |D_k| > 3x the pool 99.99% quantile, or E_L[psi_k] there has |E_L - E| > 50 sigma_EL. Broken version: one weight x100 must trip it.

## Arms and grades (8x8; one code, two-swap f64, paired chains: chain j of every arm has seed 3101+j and X0_pair_j)
| arm | guide | s/block (H100, measured at M1) |
|---|---|---|
| P0 | sgn(B_0)\|B_0\| | 0.2 |
| X1 | round 1 exact (mode F) | ~5.0 |
| S2, S3, S4 | stored rounds | ~6.2 |
- 8 chains x 260 post-burn blocks per arm (as S168). Provisional sd per block at step 100: 2.85e-4 x sqrt(1.78) = 3.8e-4, tau ~0.6:
  sigma_arm ~9e-6, tail-aware ~1.2e-5, sigma_diff ~1.2-1.7e-5. The P0 pilot fixes the real numbers before X1 is sized.
- Per round, the PI's two numbers:
  gain G_k: pool estimate of the exact round from psi_{k-1} (p = 1 Ritz on psi_{k-1}'s moments, and the s2_terms proxy G_1 <(ln|u_k|)^2>_W / <(ln|u_1|)^2>_W), and the graded stored gain E(S_{k-1}) - E(S_k) (S_1 := X1);
  loss L_k = pool-exact G_k - graded stored gain. Exact rounds k >= 2 are not graded: their guide needs B_0 three hops out (~25x an S-arm per block).

## Sizing, 8x8 (H100-h; measured rates from 12-03/04)
pool + constants of B_0 ~1.0; P0 0.1; X1 2.9; per stored round targets 0.5 + fit 1.7 + off-pool 0.1 + grade 3.6 = 5.9, x3 = 17.7; probes/contingency 2. Total ~24 (under FN-lead's 30).
Order: pool, consts, P0 pilot (saves walker X) -> X1 grade || round-2 targets -> fit D_2 -> off-pool -> S2 grade || round-3 targets -> ...
Stop after round k if its graded stored gain is resolved <= 0 (gain <= loss). Otherwise rounds 2-4.

## 10x10
- Step 1, code (no production run before it passes): grade_hl / gfmc_b2 / pp2_lemma L-generic (G8_PROD8, gfmc_aug8 'sys == 8'), multi-word dedup key.
  Known cases: L = 8 bit-identical E_mix on a K-run chain prefix; L = 10 E_L[B_0] against rbmpp_eval's local energy on 1000 configs to 1e-10;
  multi-word key: no collisions on distinct configs, a 64-bit key must collide (broken version); two-swap vs one-swap at L = 10 <= 1e-7.
- Step 2: P0 pilot from B_0 = rbL10_prod params_04150 (VMC -0.497267, var ratio 1.51 vs M1): 4 chains x 80 blocks; s/block, sd, tau, Hill index, walker X saved.
- Step 3: the same chain (X1, S2, S3), sized from the pilot inside 45 H100-h. Provisional: two-hop arms ~33 s/block, so ~4 chains x 200 blocks per arm (~7 H100-h).

## Not covered
- Exact rounds k >= 2 graded in FN (three-hop guides, out of budget).
- A second fit seed per round.
- The equal-cost comparison (FN-lead: the snapshot's own training curve is the record control, not a line).

## Off-pool check: broken version replaced (12-08, lead)
Run 18509318 (runs/j1j2/r8x8_s3_known3/out3): true case PASS (walker max|d| 0.016 vs line 0.54); 'one output weight x100' did NOT trip (0.27, 0 over).
Why: the line is 3x the pool's 99.99% quantile of the SAME net's |d|, so a uniform change of the net moves pool and walkers together; a relative test cannot see it.
The check targets the S168 failure: d ordinary on the pool, large off it. New broken version: d_b(x) = d(x) + c 1[x not in pool keys]; c = 2x line must trip, c = 0.5x line must not.
Second, physical broken version: d_b = d + c max(0, |lr|_max(x) - pool max of |lr|_max), zero on every pool row; report how many walkers have nonzero extra term (0 = walkers stay inside the pool's input range).
