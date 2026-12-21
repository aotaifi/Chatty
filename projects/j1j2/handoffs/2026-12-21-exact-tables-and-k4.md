# 2026-12-21 Exact 6x6 tables and the K4 grade (amp lead)

## What was done
The questions that 8x8 sampling could not resolve were moved to exact 6x6 tables, with no sampling (FN-lead items 98f, 99, 102, 106).
Then the 8x8 grade of psi_3 with its Lanczos step attached (K4, item 100).

## Results
- **Fixed node at exact 6x6** (runs/j1j2/exact_tables_kept/fn6).
  - Attaching one Lanczos step to the projected pair product removes 0.75 of its own-amplitude FN error, or 0.81 with two strengths (J1, J2). That equals the variational share.
  - The FN error is 13% sign and 87% amplitude, for the pair product and for the attached step alike.
  - Recorded as SETTLED at the top of TRIED_IDEAS.md and as FOUNDATIONS F3.
- **Pieces for half of the lost part** (exact_tables/six).
  - 18 seed-frame bonds of 144 at 6x6, against 19-22 of 64 at 4x4: flat.
  - 8 seed-frame modes hold half. Doubles lower the count to 11.
- **Class-A backflow** (exact_tables/sixb).
  - 0.136 at 64 columns, against bond copies at 0.85. The 4x4 values of 0.3 were the small torus.
  - Not local. Closed (item 108).
- **Second round inside the attached-step form** (exact_tables/sixd): first-order stored share 0.584, against 0.470 for the plain pair product.
- **K4 at 8x8** (wsloop_8x8/k4): 2.8(0.8)e-5 above K, against psi_4 at 7.7(1.6)e-5, so 2.1 sigma lower.
  - Known case: strength zero reproduces psi_3 block by block.
  - The new table kernel (ansatz/code/k4) is 9.7x faster than X1.

## Rejected and why
- More sampled 8x8 regressions: held R2 is about 0 on 30-50k rows for 2000+ columns.
- 8x8 refit scatter: about 850 core-h, and no decision depended on it.
- 6x6 full refits over several rounds: about 1400 core-h. The first-order share settled the question.
- A 3-sigma extension of K4: no decision depended on it.

## Three things to understand
1. Near a trained sign the FN error is amplitude, so sign-only ideas are capped at about 13%.
2. The missing piece is the joint two-site exchange, the 2x2 minor. Bond copies, or an attached Lanczos step, hold it; a local backflow rule does not.
3. Next is the PI's choice: a refit under the attached step at 8x8 (round 5 as the kept factor), or the transfer to the best network. Each best-network round is estimated at 10^2-10^3 H100-h-eq, i.e. weeks.
