# New results for the talk, 2026-12-15 (results lead)

All energies are fixed-node energies per site, re-gated by me with tools/quotable.py on 12-15. Relative error is measured against
E_K = -0.4989409(41), the trained network with one Lanczos step and fixed node. Deck: artifact GzUnLPRb3tEiAR7vd8E2JW v25.
Figures: docs/deck_slides/plots_talk.py (t8_cheap, t8_wsloop).
PLAN_results.md is archived (archive/PLAN_results.md), so this file holds the talk grid's updates.

| cell / result | numbers (relative to E_K) | source | slide |
|---|---|---|---|
| Whole state stored, start = 31-parameter pair product (poor sign and amplitude) | start 3.20(5)e-3; stored rounds 5.57e-4, 2.74e-4, 1.94e-4. Per-site energies: -0.498663(11), 8 chains; -0.498804(7), 8 chains; -0.498844(10), 5 chains. Round 3 minus round 2: 3.3 sigma. Kept share 0.99, 0.85, ~0.25 (variational). | runs/j1j2/wsloop_8x8/r{1,2,3}/grade/grade/ST_*/E_mix.npy; start from r1/grade/ANALYSIS_BRIEF.md (not re-derived) | wsloop8 (14) |
| Good sign, poor amplitude (cheap network, rb8_prod step 100) | start 1.048e-3; exact signed round 1 2.90e-4; stored round 1 3.63e-4, keeping 0.905(29) of it; stored round 2 kept 0.24 of the step and was not graded | runs/j1j2/r8x8_poor/grade/P0F/report.txt (8 chains each); round2: FN-lead 12-10 23:12 | cheap8 (13) |
| Bad sign, poor amplitude (Marshall sign times the cheap amplitude) | start 6.43e-3; one exact round 2.49e-3. Stored rounds not run. | runs/j1j2/r8x8_poor/m0/grade/{P0M,X1M}, 8 chains each: -0.495731(21), -0.497697(16) | starts8 row 4 |
| Symmetry projection of the trained network, no training | PK - K = -4.23(1.21)e-5 relative (-2.113(60)e-5/site), 3.5 sigma; PK -0.498962(5) | runs/j1j2/symK_8x8/prod/gate_output.txt | worth (15) |

Caveats that must stay with these numbers:
- The whole-state loop has not been compared with plain training at equal compute. Do not show it as "beats training".
- The stored form stalls by round 3: the step shrinks to the size of the fit error.
- On disk, r3/grade/gate_output.txt is the stale 10:36 FAIL; the five-chain number comes from my own re-gate (the amp lead's 12:26 re-gate gives the same).
- The old X1 grade (signed round, 8 chains) is NOT QUOTABLE because its chains disagree. The slide uses P0U, the exact signed round of the P0F grade, instead.
