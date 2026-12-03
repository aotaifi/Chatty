# Goal parts G1-G3: what the records already answer (amp lead, 2026-12-02; records only, no run)
Sources: TRIED_IDEAS.md rows, docs/reports/2026-11-12_stored_sign_loop_vs_sr.md, docs/theory/2026-11-26_resting_energy.md, PLAN_sign.md, STORAGE_PROBLEM.md, rb8_prod/train.json. Energies per site; "rel" = relative to E0.

## G1 SIGN (bad sign, amplitude fixed, sign stored)
| result | size | start | per-round energies | control | seeds | row / path |
|---|---|---|---|---|---|---|
| exact loop, current-sign recursion (sign AND amplitude exact) | 4x4, 20, 6x6 (to 36) | Marshall | 6x6: 1.0e-6 rel at it 100, no stall | none | n/a (exact) | C1; STATUS.md 09-28 |
| one Krylov sign step | 20 sites, 6x6 | Marshall | 6x6 w_s 2.0e-2 -> 1.1e-3 -> 2.3e-4 | none | exact | A1 |
| stored sign net + one exact hop | 8x8 | Marshall | closes 98.5% of the Marshall->ViT-sign gap (one round) | exact K1 88% | 1 | A13; results/signs_8x8 |
| stored Lanczos-sign loop (T-BAD), CNN 64x6, amp |M1| fixed, FN c=0 | 8x8 | Marshall -0.495522(23) | -0.498158(17), -0.498658(9), -0.498709(10); ref sgn(M1)|M1| -0.498754 | SR same CNN, 7.7 A40-h: -0.497651(15) (loop wins by 1.06e-3, 59 sigma) | 1 (2 chains per grade) | A50; report 2026-11-12; runs/j1j2/sign_bad/r1..r3, ctrlC |
| T-BAD round 4 | 8x8 | round 3 | g_4 = -0.7(1.9)e-5 (zero) | none | 1 | PLAN_sign grade4; runs/j1j2/sign_bad/r4/grade4 |
| T-BAD10 round 1, amp |ViT| fixed | 10x10 | Marshall | g_1 = 1.94(10)e-3; capped at round 1 | none | 1 | PLAN_sign T-BAD10; runs/j1j2/sign_bad10/r1 |
| exact-gated labels vs stored sign | 8x8 | T-BAD-type stored sign | -2.57(41)e-5 (12/12 pairs): about half the 4.5e-5 stall | paired | 12 pairs | S131 |
| sign step from A_2 vs A_6 | 6x6 exact | Marshall | 4.177e-3 vs 4.160e-3 | oracle amplitude | exact | S88 |
| 6x6 exact cycles: sign of the Lanczos step / R1 / no flip, from s2 (good start) | 6x6 exact | chi_6, s2 | arm A 0.951/0.603/0.452/0.373; R1 0.946/0.594/0.448/0.368; regated 0.359; no flip 0.958 (1e-6 rel) | no-flip arm B | exact | resting_energy.md cycle1, cycle5_r1 |
VERDICT G1: partly. 8x8 from Marshall, three stored rounds with an SR control, is done (A50). Missing:
- a second seed;
- the cause of the second half of the 4.5e-5 stall above sgn(M1). Storage, measured as exact-gated labels (S131), explains half.
The 6x6 table now running (fixed-amplitude Lanczos-sign map from Marshall) tests one candidate cause, the map's own fixed point. No record answers it: C1 moves the amplitude too.

## G2 AMPLITUDE (good sign, poor amplitude, amplitude stored)
| result | size | start | per-round energies | control | seeds | row / path |
|---|---|---|---|---|---|---|
| fitted loop O2b (own net, walker-producible target), sign s2 | 6x6 | rpT1_pp final (GOOD amplitude) | E_FN rel 2.37e-5 -> 1.41e-5 -> 1.09e-5 -> 9.26e-6 -> 9.25e-6 -> 8.42e-6; fixed point ~9e-6 set by a copy tax of 5.7-6.4e-6 per round | plain VMC/SR of the same net: no resolvable gain (C11) | 1 | C9, C11; experiments/compress_6x6/README 'O2b' |
| exact amplitude rounds (stored nothing) | 6x6 | chi_6 (good) | arm B (sign fixed s2) 1.375/1.098/1.021/0.958e-6 rel | none | exact | resting_energy.md cycle1 |
| stored amplitude copies, round 6 | 6x6 | chi chain | copies keep 95-98% of the T_6 gain | none | exact | S88 |
| learning ladder, sampled loop | 4x4 | — | stable 150 iterations, error ~N^-0.75 | none | 1 | B38 |
| one exact round, no copy (P0 -> K) | 8x8 | sgn(M1)|M1| | P0 -0.498753(14) -> K -0.4989409(41): 1.88e-4 in one round (amplitude + flip) | none | 4 / 8 chains | STORAGE 'K AND P0', 'K BASELINE 8x8: RESULT' |
| stored copy at 8x8 (S1_PP one added PP term) | 8x8 | M1 | fit barely learns: held-out 2.038e-2 -> 2.010e-2 | none | 1 | S159 area; r8x8_stage1/S1_PP |
VERDICT G2: partly at 6x6, nothing at 8x8.
- 6x6: the stored amplitude loop gains round after round down to a copy-set floor (~9e-6), with a VMC control. But it starts from a good amplitude, not a poor one.
- 8x8: no stored amplitude round has ever run. The accumulation demonstration (W39) was never run: rounds 2-3 were unaffordable exactly.
- Poor-amplitude starts exist on disk: rb8_prod checkpoints every 100 steps, 6x6 rpT1/rpT3 checkpoints every 50 steps. Their energies under sgn(M1) are unmeasured.

## G3 BOTH (bad sign and bad amplitude, full loop)
| result | size | start | per-round energies | control | seeds | row / path |
|---|---|---|---|---|---|---|
| exact loop | 4x4, 20, 6x6 | Marshall | 6x6 1.0e-6 rel at it 100 | Anderson variant (unsafe from bad starts) | exact | C1, C2 |
| exact loop from bad states | 4x4, 20 | excited state, other sectors | in-sector content -> GS (down to weight 1e-8); other sectors trapped | none | exact | A18, C19 |
| SR training of M1 itself (VMC control curve) | 8x8 | random init | step 100 -0.497878, 200 -0.498520, 1000 -0.498590, 4500 -0.498671(3); 3.05 s per step on an H100 | is the control | 1 | /scratch/a/A.Otaifi/rbmpp8/rb8_prod/train.json |
VERDICT G3: partly, exact only. The exact map converges from Marshall at 6x6 and from bad in-sector states at 4x4/20. No stored loop from a bad sign and a bad amplitude has run at any size; that loop would be compared against the recorded rb8_prod SR curve.

## Equal cost: rb8_prod training curve vs one 8x8 loop round (FN-lead's request; records only)
Training curve: train.json, VMC energy, mean of the 20 steps before each step. H100-h is the cumulative t_step, 3.80 H100-h in total, equal to the wall span.
| step | E_VMC | H100-h | gain rate to the next row (per H100-h) |
|---|---|---|---|
| 100 | -0.497908 | 0.085 | 7.3e-3 |
| 200 | -0.498524 | 0.170 | 9.2e-5 |
| 500 | -0.498547 | 0.423 | 1.0e-4 |
| 1000 | -0.498591 | 0.845 | 5.4e-5 |
| 2000 | -0.498637 | 1.690 | 3e-6 |
| 3000 | -0.498639 | 2.534 | 1.7e-5 |
| 4500 | -0.498661 | 3.801 | |
- The step-to-step rates are noisy because each training-step E has its own error. Over steps 1000->4500: 7.0e-5 in 2.96 H100-h = 2.4e-5 per H100-h.
One 8x8 loop round, estimated from measured rates (STORAGE l.3249, 11-30): targets ~0.5 H100-h + PP fit ~1.7 H100-h = ~2.2 H100-h of algorithm.
- Grades are measurement, not algorithm: (2..4) x 1.3 H100-h. With grades a round is 6-15 H100-h.
- Measured rates behind this: two-swap 6.8 s per block on an H100 (K run), and the S1_PP fit at 70.6 s per step on an A40 (job 18330712).
- No stored round at 8x8 has a measured gain. The exact one-round reference is P0 -> K = 1.88e-4 (amplitude + flip, from M1 final).
CORRECTION (amp lead, same day): the earlier break-even multiplied a local training rate by 2.2 H100-h; training slows inside that window.
Read off the curve instead (trailing 100-step mean of train.json; training gain over the next 2.2 H100-h from snapshot k, divided by the exact round 1.88e-4):
  break-even kept share q* = 1.19 (step 200), 0.61 (300), 0.55 (500-750), 0.28 (1000), 0.26 (1500); 0.19 / 0.14 / 0.23 (2000 / 2500 / 3000, extrapolated past the curve's end at -2.0e-5 per H100-h).
  So a stored round keeping >= ~55% wins at equal cost from step ~300; one keeping ~25% wins only from step ~1000. 6x6 stored rounds kept 16-98% (round- and copy-dependent).
  Caveat: grade both arms the same way (Lanczos step + FN); on M1 the grading alone gains 2.7e-4. The round gain from a less-trained snapshot is unmeasured.

## One round vs training at the same point: 8x8 and 10x10 (amp lead, 2026-12-04; records only, no run)
Ratio R = (one round's gain) / (round cost x training gain per H100-h at that point). R > 1: the round beats training at equal compute.

| size, start | the round (kind) | gain/site | algorithm cost, H100-h | training rate there, /H100-h | R |
|---|---|---|---|---|---|
| 8x8, M1 (step 4500) | round 1 stored, S1 (PSI1 vs P0) | 1.14(10)e-4 | ~2.2 [est] | ~2e-5 (rb8_prod 3000-4500) | ~2.6 |
| 8x8, M1 | round 2, exact, pool estimate | ~4.7e-5 [conj] | >= 2.2 | ~2e-5 | ~1 |
| 8x8, M1 | round 2, stored S1 class | ~0.7e-5 on pool; -2.5e-2 deployed (S168) | ~2.2 | ~2e-5 | < 0.2 |
| 8x8, Marshall sign, \|M1\| fixed | sign rounds 1/2/3, stored CNN (A50) | 2.6e-3 / 5.0e-4 / 5.1e-5 | ~1 per round (3 A40-h) | SR of the same CNN at 7.7 A40-h ended 1.06e-3 above the loop | won at equal cost |
| 8x8, snapshots 100/200/1000 | no round measured | — | ~2.2 | 7.3e-3 / ~1e-4 / ~2.4e-5 | — |
| 10x10, Marshall sign, \|ViT\| fixed | sign round 1, stored CNN (T-BAD10) | 1.94(10)e-3 | ~5 (15 A40-h) | SR control not run | — |
| 10x10, ViT | FN p=0 only, no Lanczos round | 5(6)e-6 | — | — | — |
| 10x10, rbL10 RBM+PP (stopped, -0.497267) | no round measured | — | ~1.5 [derived] | 2.2e-5 (500-1000), 1.2e-5 (1000-2000), ~7e-6 (2000-4150); rbmppL/prod/rbL10_prod/train.json | break-even gain ~1e-5 |

Cost of one 10x10 amplitude round with the rbL10 guide [derived, unvalidated]:
- targets E_L[B] on a ~450k pool: ~0.2 H100-h (8x8 0.06 x 2.5-4 for the larger lemma);
- fit: ~1 H100-h;
- grading at ~1e-5 with a K-type guide: ~10-20 H100-h (8x8 6.8 s/block x 2.5-4, ~500 blocks x 8 chains). The grade, not the algorithm, dominates.
- With the ViT amplitude, a K-type grade is ~137x a plain FN step (8x8 factor) x 7.5 s/block (T-BAD10 FN M16): ~47 H100-h per 1e-5 grade [derived].

Reading:
- Late training at 10x10 is ~3x slower per H100-h than at 8x8 (7e-6 vs 2e-5). The bar a round must clear there is ~1e-5 per round, against a measured 1.14e-4 for an 8x8 stored round 1.
- If one 10x10 round is of the 8x8 order, R ~ 10 at 10x10. This is the size where the equal-cost claim is most likely to hold, but it is unmeasured: no 10x10 amplitude round exists.
- The 8x8 and 10x10 bad-sign rounds (1e-3 scale) dwarf any training rate on record, but they have no matched control at 10x10.
