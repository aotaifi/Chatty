# What the records show about the GOAL, by condition (draft, read-only worker, 2026-12-14)
Scope: the goal and what is shown about it. The copy mechanism itself: docs/theory/2026-12-08_copy_causes_map.md (not repeated). Energies "relative" = to K (trained 8x8 network + one exact Lanczos step + fixed node, PLAN.md:31) unless said. "Exact loop" = rounds computed exactly, nothing stored; "stored loop" = each round copied into a network/sum and the copy used next round.

## 1. The goal and its sub-claims
In plain words the goal has five parts: (a) CONVERGENCE: from a start that is bad in its amplitude, its sign or both, repeated rounds lower the energy toward the ground state; (b) FLOOR: with a stored copy the rounds stop where one round's gain equals what the copy loses, and that floor is the copy's, not the method's; (c) EQUAL COST: at the same compute the loop ends lower than ordinary training (VMC/SR) of the same network; (d) SCALING: (a)-(c) keep holding as the lattice grows; (e) LANCZOS: plain Lanczos steps from the same start are the benchmark, but beating them is no longer required because their cost grows fast with size.
How the PI's wording moved (verbatim, pointers):
- Sep/Oct: "Find an exact or genuinely scalable way around the sign problem" (STATUS.md:8). 10-07 criteria: scale, cost "cheaper than brute-force NQS at equal accuracy", "FN/Krylov repairs the signs of bad or imperfect NQS guides" (RESEARCH_MAP.md:5-11).
- 10-26: "refocus on the add-on" (network + Lanczos + FN, no refit; PLAN_full_2026-12-02.md:152, TRIED C18). 11-04: the loop must "beat network + Lanczos steps + FN at equal cost at >= 8x8, usable on any trained NQS at 10x10-14x14" (PLAN_full:116-118).
- 12-02: "start with a good sign ... then show that the loop gets us better ampltidue ... then the final thing bad sign and bad ampltiude ... algorithm that convergees to ground state as possible as it gets ( limited bycopyiung error ...) that beats VMC trainign for same cost especially survues with sacling" (PLAN.md:26).
- 12-07 done-definition: "a workign loop demosntraied for bad satarts and undersaning iof how lth eloop works and when it will stall ... the cost quesion" (PLAN.md:141), formalised as D1-D4 (PLAN.md:147-152).
- 12-08: "our loop has the merit when we scale up at very large sizes plain training is very expensive" (PLAN.md:112); 18:08 "the decisive comparison is the final fixed-node energy at equal total computational cost" (PLAN.md:187); 18:22 "a self-consistent procedure that we can iterate until convergence ... Conventional Lanczos should remain our benchmark" (PLAN.md:192). 12-11: "The decisive benchmark remains performance at equal computational cost" (PLAN.md:377).
- 12-14: "beating lanczos is not necessarily the goal since at large sizes doing lanczos is epxesnive ... the copying of th emapltoiude so we can effectivley do loop roiunds that does not lose aas much as it gains" (PLAN.md:428).
FLAG: the benchmark moved from Lanczos (11-04, 12-08 18:22) to training (12-02, D3) and back away from Lanczos (12-14); D3's control is training only, and no record defines how Lanczos enters a pass/fail line now.

## 2. What has been shown, by condition
(a) Convergence.
- Exact loop, 4x4 to 36 sites, Marshall start: converges with no stall, round count flat with size; 6x6 reaches ~1e-6 (TRIED C1, :122). In-sector bad starts (excited states) reach the ground state at 4x4/20 sites; other symmetry sectors trap (A18, :43). Toy proof: converges for optimal step and perfect copy, 3000/3000 toys (docs/theory/2026-11-17_loop_convergence.md:8-11).
- Exact sign map at FIXED amplitude, 6x6 from Marshall: no floor, halves the gap per round (S163, :540).
- Exact loop from a pure pair product (bad sign and amplitude vs the ground state), 6x6, rounds 1-4: gains accumulate, no floor (PLAN.md:461-464).
- Stored, 6x6, sum of five symmetric pair products from the pure pair product, sampled fits graded exactly: three rounds kept 1.00/0.99/0.85 of each exact round; after round 3 equal to the exact loop (PLAN.md:320-324, 345). No 8x8 counterpart as a loop (only fits to K, which failed beyond one term, PLAN.md:342-353).
- Stored, 8x8, BAD SIGN only (Marshall), amplitude fixed at the trained |M1|, sign in a CNN: three rounds each lower the energy, contraction slows; round 4 unresolved (A50, :351; docs/reports/2026-11-12_stored_sign_loop_vs_sr.md).
- Stored, 8x8, POOR AMPLITUDE (training step 100, signs already good): stored round 1 keeps 0.905 of the exact round (handoffs/2026-12-10-stored-loop-8x8-round2.md:5-7); stored round 2 copy captures 0.24 of its step and was never graded; D1 "not done: round 2" (PLAN.md:362-367).
- 8x8, BAD SIGN AND POOR AMPLITUDE (Marshall x |B_0|): one EXACT round closes 61% of the gap to K; no stored round (delta_today.md:4427).
- 8x8, TRAINED start (M1): stored round 1 gains, stored round 2 pathological; pool estimate says gain ~ loss (S168, :545).
- 8x8, pure pair product: EXACT rounds 1-2 only (PLAN.md:450-453, 308-313).
- 10x10: one stored SIGN round from Marshall with |ViT| fixed, gain ~2e-3 per site, no control (docs/audits/2026-12-02_goal_parts_existing_data.md G1 table, T-BAD10). No amplitude round at 10x10.
(b) Floor set by the copy.
- Toy: rest level = copy error/(1 - contraction), matched to 4% (loop_convergence.md:209-218).
- 6x6 stored chains: 2-5 useful rounds then rest where gain = loss (PLAN.md:484, rows S39-S114, C9); copy-loss law "kept share = 1 - eps^2" holds on 11 of 14 rounds (docs/audits/2026-12-07_copy_loss_law_6x6_records.md:7-9). O2b rests near 9e-6 above E0 (C9, :130).
- 8x8: one measured case, trained start, rests after round 1 [conj, pool estimate] (S168). No 8x8 floor measured from a bad start.
(c) Equal cost against training.
- 4x4 exact sign table: "tie-ish", 3.3-7.2x withdrawn (C4, :125). 6x6: VMC continuation vs loop not shown better (C7, :128); 6x6 label-free loop "equal-cost not shown" (docs/reports/2026-10-31_label_free_loop_6x6.md, 'Not shown').
- 8x8 bad sign only: stored sign loop below SR training of the SAME SIGN CNN at matched compute by 1.06e-3/site (A50). Amplitude untouched in both arms.
- 8x8 trained start: one stored round beats the local training rate on paper (R ~2.6, records only), round 2 does not [conj] (audit 12-02, 'One round vs training'; PLAN.md:488).
- 8x8 from a cheaply trained network (step 1000), D3: designed and approved, only pool and constants computed (delta_today.md:4326, 4333). Not run.
(d) Scaling. No result. The exact round count is flat to 36 sites (C1). Per-site gain of ONE exact step is size-independent on paper for starts of this quality (resting_energy.md:1119-1129; the 10x10 check of its condition never arrived). Copy share vs size: weak leg, unmeasured (docs/theory/2026-12-02_cost_scaling_argument.md, L3). 10x10 constants NOT QUOTABLE, pilot incomplete (delta_today.md:4341, 4347).
(e) Lanczos. Exact 6x6, same pure pair-product start: Lanczos ahead of the loop at rounds 2-4, gap widening (PLAN.md:461-462). 8x8 round 2, same start: Lanczos ahead by 3.0 sigma, loop arm NOT QUOTABLE (PLAN.md:308-313). 6x6, trained start, same sign: two label-free stored rounds beat ONE Lanczos step (PLAN.md:546-548); two-PP loop beats one step, not two (docs/reports/2026-12-01_what_we_can_report.md row 7). 8x8 trained start: stored round + final Lanczos step not resolved over Lanczos alone, 1.4 sigma (PLAN.md:566-569).

## 3. What we understand about the goal
1. The exact loop converges from any in-sector bad start and its round count does not grow with size up to 36 sites. Decisive: exact loops from Marshall and excited starts (C1, A18) and the toy proof. Strong (small sizes only).
2. A stored loop rests where one round's gain equals the copy's loss, and the loss is predicted by the copy's relative error (kept share ~ 1 - eps^2). Conditions: 6x6 stored chains, toy; at 8x8 one pool estimate. Decisive: 2026-12-07 copy-loss audit. Moderate.
3. At 8x8 the first stored round works from a poor amplitude; the second does not compress in a one-hop-input class, because the round-2 target needs the base two exchanges out. Conditions: 8x8, poor and trained starts. Decisive: D1 round-2 fit (eps 0.87 vs 0.106) and S168. Moderate: Astra and PLAN.md:381 reword the cause as "not established" (class, fit or inherited error).
4. A sign-only stored loop repairs a BAD sign (Marshall) at 8x8 and beats SR training of the sign network, but cannot improve a trained sign: there the flip alone gains nothing (S164, f = -0.06) and the round is an amplitude step. Conditions: 8x8, amplitude fixed. Decisive: A50 + S164. Strong for the repair, strong for the null near a good sign.
5. One exact round removes a similar share of the gap (~60%) whether the start's signs or its amplitudes are bad. Conditions: 8x8, exact round 1, two starts. Decisive: P0M/X1M vs P0/X1 grades (delta_today.md:4427). Moderate (one round, one start each).
6. Per round, our loop gains less than conventional Lanczos from the same start, and the gap widens with rounds. Conditions: pure pair product, 6x6 exact and 8x8 round 2. Decisive: loop vs joint-Lanczos arms (PLAN.md:461, 308). Strong at 6x6, moderate at 8x8.
7. With a fixed-cost copy class whose stored and target state are the same kind of object, three stored rounds can keep pace with the exact loop. Conditions: 6x6 only, symmetric pair-product sums. Decisive: ppsum_6x6 FIXED/GROWING arms. Moderate (one size; the 8x8 version never ran as a loop).
8. Equal cost against training is shown only for the sign part from a bad sign at 8x8; nothing about amplitude rounds or scaling. Strong as a statement of absence.

## 4. Claims resting on a different condition than where they are used
- PLAN.md:17 (Q6) and the 12-02 goal block use "6x6: yes, about 1e-6" (exact loop, C1) next to 8x8 stored starts; PLAN.md:29 itself flags its A50 round-4 reading as "compares 6x6 exact with 8x8 stored".
- PLAN.md:9 (Q2) "beat plain training of the same network by 1.06e-3": the "network" is the sign CNN at fixed |M1| (A50), not ordinary VMC of the full network; the SR control is one setting (report 2026-11-12, "How this could be wrong"); the results audit asks for "a fair SR comparison" first (docs/reports/2026-12-01_what_we_can_report.md, Verdict 2).
- The "loop works at 8x8" reading of D1 round 1 uses a one-hop-input copy that costs per evaluation what the exact step costs (PLAN.md:486, 515): round 1 is not compression.
- Break-even shares for equal cost (audit 12-02) use the exact round measured on the FINAL network (1.88e-4) for earlier snapshots; D3's "L_eff ~0.45 L" carries a 6x6 ratio to 8x8 unvalidated (D3 design s.6).
- Step back 12-07 "every stored chain cuts its start x2-3 in 2-4 rounds then rests" (PLAN.md:64) rests mostly on 6x6 chains; at 8x8 only A50 (sign) and S168 (trained start).
- Cost argument compares an 8x8 loop round with 10x10 ViT training: "indicative only" (cost_scaling_argument.md, item 2).
- DISAGREE: step size vs size. "per-round Lanczos gain is ~1/N" (loop_convergence.md:233, fixed safe step) and "a Lanczos step is not size-consistent [from memory]" (PLAN.md:75) and "open risk ... step size ~1/N" (PLAN.md:117) vs item 24 "gains the same energy PER SITE at every size we can reach" (resting_energy.md:1125). Different conditions (fixed vs optimal step); condition at 10x10 unchecked.
- DISAGREE: D1 round-2 cause "structural reason" (handoffs/2026-12-10, PLAN.md:367) vs "NOT ESTABLISHED" (PLAN.md:381, 386).
- STALE: Cockpit (PLAN.md:745-748) lists the 6x6 copy test and the 8x8 round 2 as next; both reported 12-09/12-10.
Withdrawn or corrected: "3.3-7.2x at equal CPU-h" (C4; RESEARCH_MAP.md:26); "4.65e-5 bare" as an 8x8 amplitude round (PLAN.md:711, contradiction C-C); "below P0 in 3 rounds" (PLAN.md:29); "u crosses zero on 9%" (S166); "flip worth 0.7e-4 on top of |u|" (PLAN.md:32); "no loop beyond published practice" (12-04, corrected PLAN.md:485); poor start "9.6e-4 -> 5.8e-4" corrected to 1.05e-3 -> 6.7e-4 (PLAN.md:17); "kind of error" explanation of stored-round failures (PLAN.md:269); counting prediction 1/N per added term and "T^-3" (PLAN.md:307, 346); Wang-He-Lu "stored loop that ended high" (cost_scaling_argument.md, CORRECTION); flip-on ">= 1.8e-4 lower" (delta_today.md:4236).

## 5. Never tested (gaps between shown and goal)
- At 8x8 from a bad start, a round absorbed into all weights of a capable network (delta_today.md:4503; closest P29/P30 from a trained start, C12 closed).
- Any GRADED stored round 2 at 8x8 from any start; two consecutive stored rounds at 8x8 with amplitude storage.
- A stored round from the both-bad 8x8 start (Marshall x |B_0|); stored sign and stored amplitude together anywhere (W47).
- Any amplitude round at 10x10; any 10x10 control; a stored loop at any size > 8x8 beyond one sign round.
- Equal cost against ordinary VMC training of the full network (sign + amplitude) from any bad start, at any size; D3 itself.
- The floor at 8x8 from a bad start, and whether any 8x8 start reaches 1e-5 of K.
- The stored loop against Lanczos at equal COST (only per-round comparisons of the exact loop exist); Lanczos's cost growth with size measured against a loop's.
- Whether the copy keeps a fixed share as size grows (leg L3); the symmetric pair-product sum as a loop at 8x8.
- Second seeds for A50 and for the poor-start rounds; A50 round 4 resolved.

## 6. Approved or registered, not completed
- G1-G3 with SR control and two seeds per arm (PI 12-02, PLAN.md:28): G2/G3 lines never written; only A50 (older) stands for G1.
- Complete 8x8 loop, three rounds with R1, stopping rule (agreed 11-30, PLAN.md:55): never run.
- Experiment 1, equal cost from step 1000 (GO 12-03, PLAN.md:181): round-2 gate KILL 12-04; rounds 2-3 and controls never run.
- 10x10 one stored round vs training (PI "yes" 12-04, PLAN.md:487): HELD the same day (PLAN.md:486); not run.
- D1 poor-start stored loop (PI task 12-07): round 1 done, round 2 fitted, not graded (12-10).
- D3 equal cost (approved 12-08 17:0x, PLAN.md:167): pool + constants only (12-09).
- D4 / 10x10 poor start (PI task 12-07): constants NOT QUOTABLE, pilot incomplete (12-09).
- Bad-sign + poor-amplitude start (approved 12-08 16:44): exact round 1 graded 12-10; stored rounds wait.
- Pure pair-product task (PI 12-08 18:06): rounds 0-2 at 8x8; round 3 (stage B) and the cost account (c) not reported.
- Repeated-copy test at 4x4/6x6/8x8 (PI GO 12-08 18:59): 6x6 done; 4x4 cannot decide; 4x6 proxy "DECIDABLE FAIL" (delta_today.md:4428, job 18588189); 8x8 never run as a loop.
- Queue items approved earlier: K=3 at round 6 (11-09), 10x10 stage (11-11), W39 accumulation demo: not run.
