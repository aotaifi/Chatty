# Review: neighbour-sum sign (R1) at the cost of the Lanczos sign (2026-12-07, reviewer worker)
Reviewed: last section of docs/theory/2026-11-26_resting_energy.md (items 1-4, 7). Derived first, read after.
Toy: docs/theory/checks/2026-12-07_neighbour_sum_toy.py (4x4 J1-J2, J2=0.5, S^z=0, 12870 states, exact H; random-sign/amp state; <1 min).

1. HOLDS (exact). Flip x: psi' = psi - 2 psi_x e_x, norm unchanged, diagonal term cancels:
   dE = -4 psi_x sum_{y!=x} H_xy psi_y / <psi|psi> = -4 a_x^2 B(x)/<psi|psi>.  Exact (no higher order), linear in B, weight a_x^2.
   R1 (energy down) <=> B>0 <=> E_L(x) > H_xx. Toy: |dE - formula| <= 5e-16, 400/400 agree; BROKEN threshold E_L > E agrees only 346/400 (caught).
   Complex psi: dE = -4|psi_x|^2 Re(E_L(x)-H_xx)/<psi|psi>, criterion is Re E_L > H_xx (200/200; |E_L|>|H_xx| only 76/200).
   a_x = 0: E_L, B undefined, dE = 0 (flip irrelevant); zero neighbour amplitudes are harmless. Ties B = 0: dE = 0.
2. HOLDS. u<0 <=> E_L > E + 1/|alpha| (alpha<0). psi u = |alpha| (Lambda - H) psi, Lambda = E + 1/|alpha|.
   R1 as (Lambda_x - H)psi with Lambda_x = H_xx: correct for the SIGN only: [(H_xx - H)psi](x) = -(H_off psi)(x), so
   R1 sign(x) = sign(-(H_off psi)(x)), which does not depend on S_x at all (an absolute assignment, a Jacobi-type sign step), magnitude not kept.
3. HOLDS. B(x) = E_L(x) - H_xx: same one-swap ratios. Neighbour count 8x8 PBC S^z=0: 128 J1 + 128 J2 bonds, z = # antiparallel bonds,
   <z> = 128(1/2 - 2c1) + 128(1/2 - 2c2), c = <Sz_i Sz_j>. Random S^z=0 config: 256*2048/4032 = 130.0 (sampled 102-150); Neel 128; stripe 192;
   with 4x4 exact GS correlations (c1=-0.101, c2=+0.026): 147. So z ~ 144 is right for GS-like configs.
   '145 calls per row' is right only if a call = one E_L evaluation: R1 on G = a|u| needs u(y) for the z neighbours (u(x) itself is not needed for
   the sign test, its |u_x|>0 drops out; 1+z if x's own Lanczos sign is taken too). In AMPLITUDE evaluations it is ~z^2: sum_y z(y) = 18056 naive,
   8773 distinct 2-hop configs (one 8x8 config with z=134), vs 1+z for the Lanczos sign: factor ~60-125, consistent with the recorded 23 vs 0.5 H100-h (46x).
4. HOLDS WITH CORRECTION (cost: holds; content: two losses).
   (a) Lag error, exact: -(H_off psi_k)(x) = -(H_off psi_{k-1})(x) - alpha [H_off (E_L - E) psi_{k-1}](x) = ... - alpha [H_off (H-E) psi_{k-1}](x).
       Lagging drops the first-order term alpha [H_off (H-E) psi_{k-1}](x). It is first order only where |alpha(E_L(y)-E)| << 1 for all neighbours;
       next to a neighbour the Lanczos step flips (u(y)<0) the lagged rule uses the wrong neighbour sign: a zeroth-order error, exactly at the rows that matter.
       Toy: lagged vs current R1 disagree on 0.3%, 1.7%, 8.1% of rows (Born weight 0.3%, 2.6%, 10.7%) at alpha = -0.002, -0.01, -0.05.
   (b) Composition: if R1 is applied as a TOGGLE after the Lanczos toggle, both decided on E_L[psi_{k-1}](x), then whenever E + 1/|alpha| >= H_xx
       every Lanczos-flipped row is also R1-flipped and the two flips cancel (toy alpha=-0.05: 100% of u<0 rows). Specify lagged R1 as the absolute
       assignment S_k(x) = sign(-(H_off psi_{k-1})(x)), which then overrides the Lanczos sign entirely; the account must say which.
   (c) The energy guarantee of item 1 is for psi_{k-1}, not for psi_{k-1}|u_k| on which the sign is used.
Simultaneous flips (item 7 agrees): dE*<psi|psi> = -4 sum_{x in F, y notin F} psi_x H_xy psi_y = -4 sum_F a_x^2 B(x) + 8 sum_{bonds in F} psi_x H_xy psi_y.
   Not guaranteed down. Toy: flipping ALL R1 rows at once RAISED E from -1.068 to -0.922 (sum of single gains predicted -3.66); constructed pair with
   each single flip dE<0 (-2.8e-5, -2.1e-5) and joint flip dE=+6.9e-6. A real risk when R1 is applied to every row per round.
Where the account differs: items 1-3 match; item 7 matches my F formula (h_xy = psi_x H_xy psi_y). Missing from the account: the toggle cancellation (4b),
   the explicit lag term (4a) and its zeroth-order failure next to Lanczos-flipped neighbours, Re E_L for complex psi, the z^2 (not 1+z) amplitude cost,
   and that R1 is sign(-H_off psi), independent of the row's own sign.
Caveats ranked: (1) simultaneous flips can raise E (shown on toy, size at 8x8 unknown); (2) toggle composition cancels Lanczos flips; (3) lag error is
   largest exactly at rows next to Lanczos flips; (4) toy is 4x4 with a random-sign state, not a trained 8x8 network; lag fractions are toy numbers only.
