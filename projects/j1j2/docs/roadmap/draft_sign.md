# How the sign of the stored state gets corrected in the loop (draft, 2026-12-14, read-only worker)

Sources: PLAN.md (PL), PLAN_sign.md (PS), STORAGE_PROBLEM.md (SP), TRIED_IDEAS.md rows (T:<id>), archive/DISCUSSION_sign_2026-11-08.md (D),
docs/theory/2026-12-08_copy_causes_map.md (CM). Paths are relative to projects/j1j2/. I did not re-open run folders.

## 1. The question
Fixed-node Monte Carlo gives the lowest energy allowed by the sign pattern of a guide wavefunction, so a wrong sign costs energy that no
amplitude can recover. The loop improves the guide by one Lanczos-type step, psi' = (1 + alpha(H - E)) psi, and then stores psi' in a
network again; the step can change signs wherever its factor u = 1 + alpha(E_L - E) is negative. The question is which rule should decide the
new signs, and whether those new signs survive being stored, so that repeated rounds repair a bad sign at 8x8 and larger.

## 2. The sign rules that were used
- **Neighbour sum (R1, "C-free").** Flip a configuration iff the summed weight of its sign-violating neighbour bonds exceeds that of its kept
  bonds (V > K). Used at 6x6 with exact tables, from the stored amplitude chi_6 and the bad sign s2, amplitude rounds exact (SP:1933-1950);
  at 4x4 from the Marshall sign with noisy exact amplitudes (SP:2033-2041); at 8x8 from the Marshall start with |M1| fixed, labels copied
  into a 64x6 CNN (T-BAD, PS:1559-1648); at 8x8 from a trained start as gated exact relabelling (S131, S136). Outcome: at 6x6 it reaches the
  exact-sign energy from a stored amplitude; at 8x8 from a bad start it closes the gap round by round but rests ~6e-5 above sgn(M1) (S146).
- **The Lanczos step itself (sgn u).** Flip where u < 0, i.e. where V - K > 1/|alpha| - (H_xx - E); only the threshold differs from R1, by a
  diagonal offset (D P4, PS:1903-1922). Used at 6x6 with exact amplitudes (rule table, PL:45-51), at 8x8 near a trained sign on the bare
  amplitude (S164, SP:3649-3665), and as the sign of the planned 8x8 loop (PL:44, SP:3272). Outcome: at 6x6 it matches R1 with exact
  amplitudes; on a stored 6x6 copy it needs a sign network and that route closed (PL:45-51); at 8x8 the flip alone gained nothing (f -0.06, S164).
- **Copy sign and amplitude together (signed copy, T-JOINT).** Store sign and amplitude in one signed pair-product sum, so the flips ride on the
  amplitude fit. Tested only in pieces: a 6x6 XL-CNN copy of one exact sign step passes (S134); the signed-copy loss law holds within 30% at
  6x6 (S167); the 8x8 round-2 stored class is pathological (S168). T-JOINT itself never ran (D P8, P11); whether the 8x8 signed copy stores
  the flips is untested (PL:44).
- Also tried: the collapse gate (flip where the fixed-node round collapses, f_J < -c) passes with exact-chain input and fails from a stored
  amplitude (Gchi KILL, SP:1880-1893); spin-input sign networks (BCE, IW, Huber, CF, tfield) never beat sgn(M1) at 8x8 (A48, S135).

## 3. What we understand
1. **R1 is the energy-lowering single flip at fixed amplitude, and it is a provable step only near the amplitude's fixed point.**
   Conditions: exact identity for E_var (SP:1994, R1a); E_FN falls provably only if the E_var drop beats the slack g (SP:2022, SW); ten Haaf
   form checked in code (SP:2017). Decisive check: 4x4 ED, one R1 pass lowers E_FN 3.5x, a broken rule raises it 18x (SP:2033-2041).
   Confidence: strong (exact at 4x4; the penalty bound is still underived, SP:2031).
2. **At 6x6, R1 computed from a stored amplitude gives the exact-sign result; a gate on the collapse magnitude does not.** Conditions: 6x6,
   exact amplitude rounds, sign from chi_6 only. Decisive: cycle5_r1, N_3 0.368 against 0.373 for the exact moving sign; Gchi flips inside the
   copy noise and fails (SP:1884-1893, 1933-1943). R1 reads only the sign of V - K, so magnitude noise does not enter. Confidence: strong.
   6x6 and exact amplitudes only; with stored amplitudes every round not shown (SP:1942).
3. **From a bad start at 8x8 the stored sign loop works and contracts the gap 2-6x per round, then rests.** Conditions: Marshall start, |M1|
   fixed, labels stored in a CNN. Decisive: T-BAD gaps fall over four rounds and beat SR of the same class at matched compute by 1.06e-3;
   SR moved only 1.6% of signs (Marshall trap) (A50, PS:1559-1648). Rest ~6e-5 above sgn(M1) (S146), read as a fixed point of label rule
   plus fit (PS STEP-BACK 7). Confidence: strong for the contraction; moderate for the cause of the rest.
4. **Near a trained sign at 8x8 the sign flip itself is worth nothing; the step's gain is in the amplitude factor |u|.** Conditions: 8x8,
   start sgn(M1) or s306, bare amplitude |B_0|. Decisive: SN vs P0, flip share f = -0.06(6) against 1.000 on the 6x6 bad-sign table (S164,
   SP:3658); three gated exact-sign tests gave no node gain (A49, A52, S136). Flips sit on 1.3e-4 of the Born weight (S166). Confidence:
   strong at 8x8 near a good sign; SP:3711 calls the node mechanism behind it "a weak link".
5. **Spin-input networks cannot store a sign change across a flip wall.** Conditions: 6x6 and 8x8, configuration-only inputs. Decisive:
   held-out AUC 0.32-0.33 across the wall (S135); cause: the sign rule needs neighbour amplitude ratios that a spin-input net cannot rebuild
   (PS STEP 7e, STEP 10, PS:2342). Confidence: strong. Hence the decision to carry the sign inside the amplitude copy (PS:2848, PL:44).
6. **The sign and the amplitude do not separate as targets.** Conditions: 6x6 exact. Decisive: TEST X (PL:585-589, corrected 10-30); with a
   fixed sign the Lanczos alpha dies once the sign's wrong weight is above ~0.3e-6, and the loop then only relaxes the amplitude (SP:1865-1869).
   Confidence: moderate (deterministic single runs, no rounds past 6).
7. **The exact sign map from Marshall at fixed amplitude has no fixed point above the reference and halves the gap each round.** Conditions:
   6x6 exact tables, A = |chi| or |psi0|. Decisive: N 4643 -> 124 (1e-6) over six rounds, rate set by the sign map not the amplitude
   (SP:3602-3612, S163); fixed alpha floors, anchored alpha helps (S165). Confidence: strong, 6x6 exact only.
8. **Re-flipping each round from the improved amplitude keeps finding wrong rows, with shrinking energy gain.** Conditions: 6x6, exact
   amplitudes. Decisive: R1r wrong weight falls 3.4x in two rounds, N_3 0.359 vs 0.368 (SP:1945-1950). Confidence: moderate; under copy
   noise not shown, and A27 (20 sites, noise sigma 0.3) warns iterated greedy flips fail (SP:2003-2006).

## 4. Contradictions
- PL:42 says the loop's sign rule is R1 every round on the stored amplitude; PL:44 says the 8x8 loop uses sgn u. Conditions differ: cost
  (~23 vs ~0.5 H100-h per round).
- 6x6 flip share 1.000 vs 8x8 -0.06 (S164). Conditions differ: bad-sign table vs near-trained sign; flip weight 1.76e-6 vs 6.6e-5.
- Second 6x6 sign step "loses" (step 0') vs "gains <0.5e-6" (T-SPLIT, A41). The loss was withdrawn as a Jacobi single-orbit artifact (A40).
- "Second sign step is second order" (Fable) vs large gains from a bad start (A1, C1, A13). Conditions differ: good vs bad start.
- "Flip gain >= 6e-5" at 8x8 (SP:3502) vs RETRACTION 12-02 (SP:3512): E1 has a |u| zero without a sign change; the number mixed both.
- "u crosses zero on 9% of configurations" vs 1.3e-4 of Born weight (S166): the 9% was withdrawn; "walkers spend 1e-4 of their time" was
  corrected to a count of evaluations (T-NODE).
- Withdrawn, same conditions: STEP 14 "4 sigma off" (STEP 16, panel sd 2.9e-5); 6.1e-5 used as a 6x6 floor (SP:1716); "far flips are
  a property of our Lanczos sign" (SP:3140 vs SP:3184: the exact sign also has them).
- A29 "ML sign near random" vs A11 learnable; resolved in the TRIED_IDEAS Contradictions list (different inputs and sizes).

## 5. Never tested (gaps for "the loop repairs a bad sign at 8x8 and larger")
- A complete 8x8 loop from a bad start with a sign step every round AND the amplitude stored every round; nothing at 8x8 beyond one stored
  round of the full loop (PL:52; CM G4 never-run list; poor-start loop registered, SP:3871-3931).
- Whether the signed pair-product copy actually stores the flips at 8x8 (PL:44); the current chain fits ln|u| at sgn(B_0) and drops them
  (SP:3904).
- R1 ungated at 8x8 (~30x the cost); T-JOINT as a whole; the both-bad start G3 (approved 12-08, not run); an FN-trained sign from a
  bad start (T-FNI: good parent only); 10x10 beyond round 1 (T-BAD10, PS:824-828).
- How the per-round sign gain scales with N (alpha ~ 1/N argument in T-SCALE; paper only), and whether 1e-5 is reached from any bad start
  at 8x8 (PL Q6).
- Iterated R1 under amplitude copy noise (only one pass under noise, 4x4, SP:2040).
- Equal-cost comparison against SR beyond the single A50 control.

## 6. Same idea, several names
- **Lanczos sign:** s_G, K1, one-step sign, sgn u, sgn psi', threshold label, K[n_r], Krylov sign step.
- **Neighbour sum:** R1, C-free, V > K, VA > SK, sgn Q, P4 rule, F' (deep variant), majority update, Ising single-spin descent
  (Westerhout 2207.10675). Name clash: "R1" also names the 8x8 amplitude refit B_1 (P29) and a complex-PP refit (SP:2002).
- **Collapse gate:** f_J gate, expelled set, KKT X_tau (A15), Kairon-Clark map.
- **Stored sign:** sign copy, sign net, shadow.
- **Copy sign and amplitude together:** T-JOINT, P5b, I2, signed copy, signed pair-product sum.
- **Bad start:** Marshall start, T-BAD.
- The R1 and sgn u rules are one rule with two thresholds; R1's flips are a strict subset of sgn u's (38,959 of 181,330, PS:1903-1922).
