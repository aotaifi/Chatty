# TRIED_IDEAS audit gaps, 2026-11-30 (companion to TRIED_IDEAS_audit_2026-11-30.md; ids S/W from there)
(a) Rows: Table S 147 (S1-S147), Table W 51 (W1-W51); 32 existing row ids listed under "Already indexed"; contradictions C-A..C-H.
(b) Ten ideas most likely re-proposed by someone who reads only PLAN.md (PLAN.md has no row for any of them):
 1. Spins-only add-on / bigger ViT head to store the round: S40, S43, S44 (PLAN l.28 holds the numbers only inside a status log).
 2. Truncate or subsample the inner sum of the step columns: S116 (PLAN l.836 "more truncation rules (same cancelling sum)", no number).
 3. Small learned stand-in network for the inner amplitude ratios: S117, S118, S121, W38.
 4. Wider or longer copy network: S105 (PLAN l.836 "width 128, 3x steps: no change", no number or path).
 5. Re-weight or re-norm the copy loss (violated-bond norm, D-norm, relative loss, asinh): S53, S66, S126, W25.
 6. Class floor: direct exact-E_FN minimum over a head: W26 (re-proposed on 11-30, PLAN l.839).
 7. Locality of E_L(y) - E_L(x) to cut cost: S122, W33 (PLAN l.839 "locality under the 6x6 sign").
 8. Shift, pre-correct or over-relax the copy target: S73, S75, S92, S106.
 9. Longer words / more exchanges as inputs (pooled or contraction): S51, S52, W34, W35, W36 (re-proposed on 11-30).
10. Gate or classify the sign from f_J collapse, soft shadow, per-bond targets, walker-law rows: S97, S133, S135, S139, W8, W20.
(c) PLAN.md statements of a rule or closure without its number or path:
 - l.17 "Closure (3) of the account is refuted; A, B stand" (number only in RE l.61-72; S89).
 - l.25-26 "1/B blow-up ... DERIVED, never to be re-tested by a run" (no block, no equation number; derivation is SP l.296, l.467).
 - l.87 "refit loop ... is closed: L8" (path, no number; TRIED_IDEAS C12 has it).
 - l.599 "If not: 10x10 not worth the spend" (conditional, no number).
 - l.675 "[KILLED by Test K 2026-10-29] Growing store" (only the registered prediction is given, no result number or path).
 - l.759 "hypothesis DEAD (TRIED_IDEAS P32)" (pointer, no number); l.781 "no candidate passes C1+C2" (pointer AR1-AR4, no number); l.782 "reuse no library" (nothing); l.790 "CLOSED" (no number).
 - l.836 "more truncation rules (same cancelling sum); larger copy network (width 128, 3x steps: no change)" (no number, no path; see S116, S105).
 - l.842 "round gains 0.35e-6 are below every copy loss" (contradicted by SP l.2572, l.2736; C-G); l.13 "4.65e-5 bare" (contradicted by l.855; C-C).
 - l.854 "Block: the stored network needs the earlier step sizes as inputs" (account pointer only); l.856 item (3) asks whether the ratnet chain ran to rounds 2-3 (answer is in SP l.1124-1129: old chain only).
 - Dead ends (l.793-822) lists none of the 11-17..11-30 closures (stand-in S117, truncation S116, locality S122, cost norm S126, class floor W26, cut (A) W27); Queue l.632-635 still lists K=3 round 6 although TRIED_IDEAS P31 has its result.
(d) Not classified or limited:
 - SP 'INSIGHT: ROUNDS ARE PROJECTIVE IMAGINARY-TIME STEPS' l.1090, 'STEP BACK' l.1234 and l.1373, 'METRIC' l.1314: models and rules, no test of their own; used inside S54, S58, S64, S70.
 - Paper-only blocks entered as S rows with verdict OPEN/CLOSED: S7, S10, S86, S125, S127, S129, S130, S140-S144; judge whether they belong in the index.
 - round3_approx/summary.json is gone from /scratch (DT l.3062): S54 rests on the record only.
 - Sign-angle STEP 16-25 are known only through SP, RE and DT (PLAN_sign.md not read); rows S131-S139, S145, S146 carry those pointers.
 - W34 (moments to length 4, job 18326005) and W29 (8x8 K, Paderborn 4513974) were running at the snapshot: no result seen. W44 is a registered run that TRIED_IDEAS P38 later records.
 - 'Test W' (walker labels, 10-29, PLAN.md l.402) is cited in RE l.55 and has no TRIED_IDEAS row (out of window; not added).
 - Ids S145-S147 are dated 11-26 and were added after the date-ordered pass.
Ranges covered: STORAGE_PROBLEM.md l.1-3164 in 13 chunks (1-300, 301-600, 601-880, 881-1140, 1141-1380, 1381-1610, 1611-1840, 1841-2070, 2071-2290, 2291-2490, 2491-2690, 2691-2930, 2931-3164);
 resting_energy.md l.1-563 (all '## ' sections); PLAN.md l.2-31, 478-514, 596-686, 793-870 (and the tail of l.28); delta_today.md l.2616-3133 (every non-VERDICT, non-submit line read; VERDICT lines read only from l.2900, l.2616-2900 VERDICT lines skipped as mechanical);
 TRIED_IDEAS.md l.1-20, 60-140, plus keyword greps over the whole file. Not read: PLAN_sign.md, PLAN_pfaffian.md, run directories (every number is copied from the four named sources).
