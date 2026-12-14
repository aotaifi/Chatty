# Independent check of ROADMAP.md against the primary records (2026-12-14, read-only checker)

Verdicts: S = supported as written; N = supported only under narrower conditions; O = overstated / wrong; NF = not found.
T = TRIED_IDEAS.md row; PL = PLAN.md:line; RE = docs/theory/2026-11-26_resting_energy.md; DT = delta_today.md:line.
The drafts were used only as pointers. Note: draft_copy.md (item 8) says the 6x6 pair-product sums started from a TRAINED start;
PL:209 says the symmetric pair-product start. The drafts contradict each other there; the ROADMAP picks the correct one.

## What we understand
1. S. T C1: "6x6 from Marshall 1.0e-6 rel at it 100; iterations flat 16 -> 36 sites"; T A18: "WORKS in-sector; FAILS across
   sectors". Condition left implicit: in-sector bad starts only, exact loop, 16-36 sites.
2. N. "Copy error about constant" holds for 6x6 trained-start chains (T S103 "L_k 0.226 / 0.256 / 0.235 (flat)"; T C9 "tax 5.7-6.4e-6
   each round"). Last sentence wrong as written: a stored loop from a poorer start WAS measured at 6x6, the pair-product sums from the
   pure pair product (PL:345 "fixed T=5 keeps 1.00/0.99/0.85"), and there the fit loss grew each round (PL:322-323 "the fit loss rises
   (1.9e-7, 1.6e-4, 3.1e-4)"). True only as "never measured at 8x8 from a bad start".
3. S at 6x6. T S17 "WORKS (nothing needs to be learned inside a round; storage is a COST problem)"; T S18 98.1%/96.3%; T S40/S44
   0.056/0.057. Conditions: exact tables, oracle sign s2, trained base A_0, rounds 1-3 only (S18: "round 4 leaves the +-30% band").
4. N. 6x6 part supported (T S52 "round 2 needs inputs beyond length 2"; T S114 'all' q_k 0.731/0.958/0.778, "every q_k >= 0.75
   missed"). But the two 8x8 failures were in the ONE-HOP-input form, not the earlier-steps form the sentence just described:
   T S168 "psi_2 = B_0 exp(net_2(spins, B_0 one-hop ratios))"; handoffs/2026-12-10-stored-loop-8x8-round2.md:9 "same class".
   The earlier-steps form was never tried at 8x8. D1 round 2 was never graded (PL:365 "No grade").
5. O. The identity (T C12: "hop part has zero fidelity gradient at the VMC optimum") covers a SAME-CLASS refit at the optimum. It does
   not explain the frozen-base add-on failures (S40, S168), and a same-class refit from the trained start did gain at 8x8 (T P29:
   "bare c=0: E_1 -0.498803(32) vs B_0 -0.498755(39) (6.5 sigma)"). "Says nothing far from the minimum" is also too clean: at the
   cheaply trained step-1000 start the round target had "~0 share in the snapshot's own parameter directions (-0.015 / 0.017)" (PL:490).
6. S, start confirmed. PL:209 "both from the symmetric pair-product start"; PL:345 "fixed T=5 keeps 1.00/0.99/0.85"; growing
   PL:305/314 1.01, 0.994. Precision: 0.85 is "of the exact step from its own round-2 state (0.594 by norm)" (PL:320-321); growing
   arm by norm 1.000/0.945/0.864 (PL:316). Omitted: after round 3 the stored loop sits at the exact loop but 2x above Lanczos
   (PL:345 "FN 1.13e-4 after round 3 = exact loop, above Lanczos 5.7e-5"), and the class was optimiser-limited (PL:327-328).
7. N. Rounds and the training comparison supported: T A50 "-0.495522 -> -0.498158 -> -0.498658 -> -0.498709 ... loop beats SR by
   1.06e-3/site (59 sigma)". Caveats left out: "one SR setting ... still falling slowly" (docs/reports/2026-11-12_stored_sign_loop_vs_sr.md:12);
   matched compute counts labels + fits only (same file:7). "Rests a little above the trained sign": the rest was measured on the
   neighbour-sum branch CF_4 (T S146 "gap to sgn(M1) 6.1(1.6)e-5 after round 4"; PLAN_sign.md:2379 "The goal's class is CF"); A50's own
   round 4 "is unresolved, not a stall" (PL:29).
8. O (mixed). Null near a trained sign: S (T S164 "f = -0.055(57) ... KILL"). "One rule, two thresholds": S (PL:136 "R1 flips iff
   E_L(x) > H_xx, the Lanczos sign iff E_L(x) > E + 1/|alpha|"; PLAN_sign.md:1906-1907 R1 flips a strict subset, 38,959 of 181,330).
   "Fixed node marks the same configurations": not measured; with exact amplitudes the collapse gate did worse than R1 (PL:48-49:
   0.534 vs 0.368), so it does not mark the same set; PL:51 is a reading. "A spins-only network cannot store new flips": contradicted
   by A50, whose spins-input 64x6 CNN stored Lanczos-sign flips from Marshall for three gaining rounds (T A50). The record (T S135
   "held AUC 0.32-0.33"; PL:46 "copy route CLOSED (0.901)") is for held-out flips near a good sign at 6x6.
9. S at 6x6, for two networks. RE item 63: "amplitude part of the FN error ... 0.902 (A), 0.911 (PA)"; item 61 plus Astra: optimum at
   frozen signs = sign-constrained variational optimum. (The pure pair product in the same table gives 0.86, from 89.88 -> 12.57.)
10. N. "A third": T P29 "~1/3 of the bare gain survives", from a trained start, with the registered kill firing (2.7 sigma) and the
   caveat "R0 vs arm B 3.8 sigma (errors on heavy-tailed p=1 E_L)". "Lanczos gains more per round": from the pure pair product only;
   equal at round 1 by construction (PL:453); 6x6 FN loop/Lanczos 1.0, 1.33, 2.09, 3.44 (PL:461-462); 8x8 "+5.9(2.0)e-5, 3.0 sigma",
   loop arm "NOT QUOTABLE" (PL:309-310). Variationally it is exact (item 36, PL:189: "loop arm is >= the Lanczos arm at every p (exact)").

## Where our records contradict each other
- Copy-error location: S. T S68/S69 (bulk; dips/node patches killed) vs T B24 ("tail a^2<1e-9 holds the gain"); 8x8 T S166 "K's gain is
  mostly bulk reshaping" vs PL:343 "~5 held-out rows ... carry it all" and PL:385 "held-out residual carried by ~20 rows".
- Gain vs size: S. loop_convergence.md:233 "per-round Lanczos gain is ~1/N" (fixed safe step) vs RE:1126 "gains the same energy PER SITE";
  RE:1127-1129 the 10x10 check "on arrival".
- Yardstick: N. A written pass line DOES exist against training: PL:150 D3 "PASS: loop lower by > 3 sigma_diff AND two rounds lower than
  one"; PI 12-08/12-11 "decisive comparison is the final fixed-node energy at equal total computational cost" (PL:187, 377). What is
  missing is a line for Lanczos.
- Optimiser: O (understated). More than one record says the optimiser limits: T S70 (q_6 0.18 -> 0.46) AND PL:327-328 "at 6x6 a fixed short
  sum is limited by the optimiser, not by the class" and PL:323 "class optimum is being approached, not reached".
- 8x8 round 2 cause: S. PL:367 "structural reason" vs PL:381 "D1 cause reworded: not established".
- Stale claims: O for the first. The refuted law (T S19 "REFUTED as identity") is "tax/gain = eps^2 as an identity"; the plan's 1 - eps^2
  (PL:532) is supported as a predictor by the 12-07 audit (PL:176 "11 of 14 gaining rounds within 0.15 of 1 - eps^2"; Spearman 0.84,
  docs/audits/2026-12-07_copy_loss_law_6x6_records.md:7-9). Second half ("same network" = sign net, PL:9) S.

## What we never tested
- Bad start 8x8, round absorbed into all weights: S. DT:4503 "absorbed into a same-class refit of all weights was NOT run".
- Two graded stored rounds in a row at 8x8, amplitude stored: O. T S168 graded both stored rounds from M1 ("PSI1 -0.4988565(77);
  PSI2 -0.47417(510) ... KILL fires (pathological guide)"). True only as "two graded stored rounds that both gain".
- Sign and amplitude together from a start bad in both: N (true at 8x8; T W47 not run; DT:4427 exact round only). At 6x6 the signed
  pair-product sums stored sign and amplitude together from the pure pair product (PL:315 "signs 2.86e-5 vs exact loop 3.2e-5").
- Equal-cost with stored amplitude: N (true at 8x8). T C4 (4x4, stored residual ViT vs equal-cost VMC: "tie-ish") and T C7 (6x6, "loop
  not demonstrated better") are such comparisons, both no-win.
- 10x10 beyond one sign round: S. T H7/C18 cancelled; PL:486 10x10 stored round HELD; no stored amplitude row at 10x10.
- Where the copy error sits at 8x8: N. No 6x6-style patch split, but partial records exist: T P33 "linear map fails at the high-weight
  near-node rows"; PL:343 and PL:385 (rows carrying the held-out residual); T S166.
- "Eleven approved plans started and not finished": O. draft_goal part 6 has 11 bullets that bundle ~15 items, and at least five were
  never started: complete 8x8 loop (PL:55), 10x10 stored round (PL:486 "HELD"), G2/G3 ("PASS/KILL lines: not yet written", PL:30),
  queue items K=3/10x10 stage/W39. Say "approved, not completed (several never started)".

## Family list
N. Mostly supported. "Refit of a whole state ... blocked by statement 5" overstated: T P29 refit gained 6.5 sigma bare; its gain was
largely duplicated by the final Lanczos step, not blocked. "Train on FN energy directly": it WORKED at 4x4 (T C14 "direct E_FN 86%/75%")
and was closed by the PI for scaling cost. Families absent: symmetrising K (RE item 64, -4.23(1.21)e-5), signed cluster /
determinant constructions (items 38-53; invariant PPs closed at 0.46, PL:336-337), direct energy optimisation of a fixed class (queued, PL:394).

## Omissions about the goal (bad start, stored amplitude, 8x8+, equal cost)
1. The one stored amplitude round from a poor start at 8x8 worked: kept 0.905(29), gain 3.42(14)e-4/site, 24 sigma (handoffs/2026-12-10:5-7).
   Caveat also omitted: a one-hop-input copy costs per evaluation what the exact step costs (PL:486 HOLD 12-04), so round 1 is not compression.
2. 8x8 both-bad start: one exact round closes 61% of the gap to K, about the same share as the poor-amplitude start (DT:4427).
3. The 6x6 stored loop from the pure pair product (sign and amplitude together, bad-ish start) holds three rounds and ends at the exact
   loop but 2x above Lanczos (PL:345): there, the stored loop is Lanczos-limited, not copy-limited.
4. 8x8 pure pair product: sign disagreement falls x7 in round 1, x1.5 in round 2, vs x2.8 at exact 6x6 (PL:452, 469-470): the PI's
   "accumulates or saturates" question has a partial 8x8 answer.
5. The symmetric pair-product class at 8x8 failed to fit beyond T=1 (PL:342 "T=3 fit to K FAILED on held-out rows"; PL:353 "T>1 fits
   to K closed"): the 8x8 version of statement 6 is blocked at the fit, not merely "never run as a loop".
6. Step-1000 tangent check (PL:490): the cheap-start round target has ~0 share in the network's own directions; this is the existing
   evidence on statement 5 away from the optimum.
7. A50 control weaknesses: one SR setting, still falling; the 12-01 results audit asks for "a fair SR comparison for row 1" first
   (docs/reports/2026-12-01_what_we_can_report.md:53).
8. The copy-loss predictor 1 - eps^2 held on 11 of 14 6x6 rounds (PL:176): the ROADMAP's "loss = gain" picture has a quantitative law it does not name.

## The three corrections that matter most
1. Statement 2 (and "never tested" 3): a stored loop from a poorer start, with sign and amplitude stored together, WAS run at 6x6 (pure
   pair product, PL:305-345); it kept pace for three rounds and ended at the exact loop, 2x above Lanczos. Report it, not "never measured".
2. Statement 8: "a spins-only network cannot store new flips" is contradicted by A50 (spins-input CNN stored flips from Marshall at 8x8),
   and "fixed node marks the same configurations" is not measured (gate 0.534 vs R1 0.368 with exact amplitudes, PL:48-49).
3. Statement 7 / "never tested" 2: the 8x8 "rest" is the neighbour-sum branch (S146); A50's own round 4 is "unresolved, not a stall"
   (PL:29). And two graded stored amplitude rounds at 8x8 do exist (S168, trained start; round 2 pathological).
