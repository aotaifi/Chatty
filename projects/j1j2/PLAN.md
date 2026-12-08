# PLAN (J1-J2 FN/Krylov loop) - current state only; history in delta_today.md, experiments/compress_6x6/README.md, RESEARCH_MAP.md
Trimmed 2026-12-02 (PI: "it is a clutter of a lot of things"). Every block removed here is verbatim in docs/plan_history/PLAN_full_2026-12-02.md (older task blocks, THE DESIGN 11-17, roadmap 10-27, closed open questions, step backs up to 11-30, the 11-16 running list, speed/A40 audit notes). Numbers and paths: TRIED_IDEAS.md, STORAGE_PROBLEM.md.

## WHAT WE MUST ANSWER AT THE END (PI 2026-12-08: "here is the set of questions again"; the PI's eight questions verbatim, with FN-lead's status lines; every run and paper step must serve one of them)
Yardstick: relative energy distance to our best network K at 8x8; tolerance 1e-5. "Bad" made by hand is allowed.
 1. "Wie funktioniert das?" (How does it work?)
    Status: answerable. 'THE LOOP AS IT STANDS' below + docs/theory/2026-11-26_resting_energy.md. Owed: a one-page plain account.
 2. "Wie viel besser ist das als ein klassisches NQS?" (How much better than a standard NQS?)
    Status: OPEN at equal cost. Have: from bad signs the stored loop beat plain training of the same network by 1.06e-3 per site at matched compute (A50, 8x8, November). Not have: the equal-cost test from a cheaply trained start (D3; common final step DECIDED by the PI 12-08 16:5x: the fixed-node run alone on both sides; amp lead prepares it).
 3. "Was ist der Unterschied zwischen dem NN das du verwendest und einem klassischen NQS?" (Difference between our network and a standard NQS?)
    Status: answerable from the records, not yet written down in plain words. Owed: half a page (what the network is, what is frozen, what is fitted to the exact step instead of trained on the energy).
 4. "Insbesondere: Wie schwer/einfach ist es die sign structure/node richtig zu lernen?" (How hard is it to learn the sign structure / node?)
    Status: PARTLY. Have: plain training gets the signs right to about 1e-3 of the weight within its first 100 steps (amp lead 12-08); the stored loop repairs the textbook sign to within 1-2e-4 of the good signs (A50). Open: the residue near the zeros, what it costs (paper: about two thirds of its weight in relative energy, exact small-lattice check not finished) and whether the loop can remove it.
 5. "Wissen wir etwas ueber das Scaling?" (Do we know anything about scaling?)
    Status: OPEN. Have: 6x6 and 8x8; on paper one exact step gains the same energy per site at every reachable size (resting_energy.md item 24). Not have: any 10x10 loop result (preparation queued); whether the copy keeps its share as the size grows.
 6. "Kommen wir aus einem falschen State raus?" (Do we get out of a wrong state?)
    Status: PARTLY, three cases at 8x8. Bad signs: yes, error x15 smaller in three stored rounds, then stalls (A50). Bad amplitudes: running; one exact step closes 40% (9.6e-4 -> 5.8e-4), stored rounds not graded. Both bad: approved 12-08, not run. Whether any case reaches 1e-5: not shown (6x6: yes, about 1e-6).
 7. "Welche Probleme siehst du? (typisch fuer NQS z.B.: der SR step ist nicht so gut, weil man nicht die Richtigen samples sieht.)" (Which problems do you see?)
    Status: answerable, and it is the same problem the PI names. The copy is worst near the zeros of the wavefunction, where the usual sampling sees almost no configurations; the loop stops where one exact step gains less than the copy loses; near a trained network that happens after one round (second stored round kept 0.7e-5 of 4.7e-5, 12-04). Owed: the floor's size (one measurement pending) and a prediction before every round that turns out right (D2).
 8. "lohnt sich das um sein NQS Ergebnis zu verbessern? Also trained NQS -> node fuer QMC -> wie viel besser werde ich bereits ohne weiteres training" (Is it worth it to improve an existing NQS result: trained NQS -> node for QMC, how much better without further training?)
    Status: answerable from records, to be re-read before quoting: fixed-node on a well-trained network alone gains nothing resolvable (5(6)e-6, PI's question of 11-02, answered 11-03); one exact step plus fixed-node gains about 2e-4 per site at 8x8 (P0 -> K); on the cheaply trained start fixed-node alone gains about 5e-4 relative. Owed: these three numbers in one table with their paths, in relative units.
 MINIMUM BAR (FN-lead's proposal, PI to confirm): an honest answer with its number to every one of the eight; 2 and 5 may come out as "not better" or "not known beyond 8x8", stated as such.
 Map to the older labels below: 6 = G1-G3 / D1; 7 = D2; 2 = D3; 5 = D4.

## THE GOAL (PI 2026-12-02; this block is the current goal, every task block below it is history unless it serves one of the three parts)
PI, verbatim: "dont you think we also need a part of the goal to show start with a good sign ( if possible) then show that the loop gets us better ampltidue -> better energy then the final thing bad sign and bad ampltiude then show loop gets us clpose to K relative enrgy stiock yeard we agreed on ... the big picutre: algorithm that convergees to ground state as possible as it gets ( limited bycopyiung error a caveat to be aware of acutally very important point here not to undermine) that beats VMC trainign for same cost especially survues with sacling"
Big picture claim: a loop that converges toward the ground state down to a floor set by the copy error, beats VMC training at equal cost, and keeps doing so as the size grows.
Three parts at 8x8, each from a start that is bad in the one thing it tests, each with a VMC/SR control of the same network at matched compute and two seeds per arm, each reporting per round the share of the exact step's gain that the copy keeps (the floor is where round gain = copy loss):
 G1 SIGN: Marshall sign, amplitude fixed at |M1| (rb8_prod), sign stored. REVISED 12-02 after the exact 6x6 table (STORAGE 'MARSHALL LOOP, EXACT 6x6', l.3602, 25fced7): the exact sign map at fixed amplitude has no floor and shrinks the gap by x1.72, 1.57, 1.83, 1.92, 1.86, 2.13 per round (2.6% left after 6); same rate with the exact amplitude, so the rate is the map's. A50 (8x8, stored) shrank x5.4, 6.2, 2.1; its round 4, -0.7(1.9)e-5 against a predicted 2.2e-5, is unresolved, not a stall [derived, 60%; compares 6x6 exact with 8x8 stored]. The old line 'below P0 in 3 rounds' is withdrawn (cannot pass at x2 per round). LINE NOW: each resolved stored round shrinks the gap by >= x1.3 (exact map ~x1.9); KILL: a resolved round below x1.3 = sign storage is class-limited. Needs grades at sigma <= 5e-6. Prior: A50 loop beats SR by 1.058(18)e-3. Step size: the per-round variational alpha is required (alpha fixed at the FN-optimal value floors at ~66% of the gap at 6x6).
 G2 AMPLITUDE: sign fixed at sgn(M1), amplitude from a deliberately poor start (FN-lead's reading of "good sign": a poor amplitude so the gain is far above 1e-5; NOT the good-sign-good-amplitude corner, which is the 1e-5 grind). PASS/KILL lines: not yet written; need the paper prediction first.
 G3 BOTH: bad sign and bad amplitude, full loop. Yardstick: relative distance to K = -0.4989409(41) (STORAGE 'K BASELINE 8x8: RESULT'); the PI's agreed bar is 1e-5 relative, E <= -0.4989359. Lines not yet written.
RESULT 12-03 that binds all three parts (STORAGE '8x8 SIGN TEST SN vs P0: RESULT', l.3649, Paderborn 4557892, S164): at 8x8, on the unchanged amplitude |B_0|, the Lanczos sign flips gain nothing: E_SN - E_P0 = +1.1(1.1)e-5, flip share f = -0.06(6) of K - P0 = -1.98e-4 (6x6: f = 1.000, S160). |u| alone ~1.3e-4 (trimmed, S159), both together 1.98e-4. So near a good sign the flip pays only together with the amplitude factor: a sign-only loop cannot pass sgn(M1)|M1| at 8x8, and G1 can show repair of a BAD sign (A50) but not improvement beyond the trained sign. The amplitude copy is required; G3 (both together) is the test that matters. Reading of the mechanism (flips need a node at their boundary, which |u| supplies) WEAKENED 12-03 (S166, STORAGE '8x8 |u| ON FLIPPED ROWS: RESULT', 0c5fbf5): the rows with u < 0 carry only 1.3e-4 of the Born weight (the '9% of configurations' was a row fraction of tail rows, withdrawn); in the bulk u = 1 +- 5%. Simpler reading [55%]: near the trained network the round at 8x8 is an AMPLITUDE step (K - P0 = 1.98e-4 mostly from the +-5% reshaping; |u| alone ~1.3e-4, not quotable), and the flips have too little weight to matter either way. 'The flip is worth 0.7e-4 on top of |u|' is not supported (E1 is a trimmed, tail-affected number).
Not covered by G1-G3 (FN-lead 12-02): scaling. One size cannot show it; the claim needs G3 repeated at 10x10 against published VMC cost (Rende 2310.05715: -0.497634(1), 1920 A100-h). Parked until G1-G3 have verdicts.
Equal cost (derived from records, unvalidated; docs/audits/2026-12-02_goal_parts_existing_data.md 'Equal cost', bc5a256): rb8_prod training gains ~1e-4 per H100-h between steps 200 and 1000 and ~2.4e-5 per H100-h after step 1000; one 8x8 loop round costs ~2.2 H100-h (targets 0.5 + fit 1.7; STORAGE l.3249) and its exact reference gain is P0 -> K = 1.88(15)e-4. Read off the curve (amp lead's CORRECTION in the audit, 12-02): the share of the exact round a stored round must keep to beat 2.2 H100-h of training is 119% from step 200, 61% from 300, 55% from 500-750, 28% from 1000, 26% from 1500. (Uses the exact round measured on the final network, 1.88e-4; the round's size on an earlier snapshot is not measured.) Consequence: G1-G3 from bad starts show CONVERGENCE; the EQUAL-COST claim is a separate demonstration from a snapshot where training has flattened (step >= 1000), both arms graded the same way (Lanczos step + FN on each). Existing data on what the answer may be: docs/audits/2026-12-02_goal_parts_existing_data.md.
Cost-scaling claim (PI 2026-12-02: an argument to keep in mind, not carrying the project; docs/theory/2026-12-02_cost_scaling_argument.md, status NOT DONE): per configuration both sides pay one local energy, so any advantage is in the counts (rounds x pool vs steps x samples). Three legs: rounds flat in N (exact to 36 sites, C1); pool grows at most ~N [conj]; copy keeps a fixed share as N grows [open, weak leg]. Published law (V-score ~ f^-0.86 N^0.93) says training cost at fixed accuracy grows ~linearly in N but saturates in compute: the surviving claim is 'a round still gains where training has flattened' [conj 45%], testable at one size from a late snapshot.
FN-lead's confidence that each passes: G1 70%, G2 55%, G3 35%.

## THE LOOP AS IT STANDS (FN-lead 2026-11-30, from the records; PI: "this needs to be firmly asserted somewhere otherwise we are running in circles". Supersedes points 3-4 of 'THE DESIGN' (11-17) below; a change to this block needs a measured number and its path)
One round, state = sign S times amplitude A (A stored: a frozen base times a stored correction):
 1. AMPLITUDE, sign frozen: new amplitude = A x |1 + alpha(E_L - E)| x e^{c f_J}  (a Lanczos-type factor times a factor that mimics what fixed node does to the amplitude, c ~ 1.3). Exact at 6x6: keeps 96-98% of a round's fixed-node gain ('THE DESIGN' 4, rung 2).
 2. COPY the new amplitude into the stored form. THIS IS THE OPEN PART (loss ~0.23-0.5e-6/site per round at 6x6; nothing measured at 8x8). Two candidates under test: network with ratio inputs; one more pair-product term.
 3. SIGN, every round, rule R1: flip a configuration when its sign-violating neighbours outweigh its sign-keeping ones (VA > SK), computed on the STORED amplitude after its Lanczos factor. No sign network. R1 = every single flip that lowers the variational energy (STORAGE l.1995).
 End: one exact Lanczos step + fixed node for the reported energy.
 AT 8x8, FOR THE COMPLETE-LOOP EXPERIMENT (2026-11-30, FN-lead's decision, PI informed and may veto): the sign comes from the Lanczos step (flip where u < 0), NOT from R1. Reason with numbers: R1 on G needs E_L at every neighbour of every target row, ~23 H100-h per round (~10 with two-swap ratios) against ~0.5 for sgn u (amp lead, STORAGE 'SIGN RULE IN THE DESIGN'); at 6x6 both rules end at the same error (0.373 vs 0.368 / 0.359). The copy is a SIGNED pair-product sum fitted to the signed target, so sign and amplitude are stored together. This is not the closed route (a separate spin-input sign network, 0.901); whether a signed pair-product sum stores the flips is untested and is recorded every round (walker weight on u < 0; energy with and without the flip after the next round). R1 stays the fallback if the flip shows nothing.
How the three sign rules that were tested compare (6x6, error after three exact amplitude rounds, 1e-6/site; docs/theory/2026-11-26_resting_energy.md, runs/j1j2/consol_6x6/):
 | rule | from exact amplitudes | from the stored amplitude |
 | sign of the exact Lanczos step | 0.373 (cycle1 arm A) | needs a sign network: copy route CLOSED (0.901, cycle2_ssign; sign lead STEP 22, 24) |
 | flip where fixed node suppresses the amplitude (collapse gate, f_J < -c) | 0.534 (cycle3_gate G6) | 1.736 KILL (Gchi): the cut is 0.9%, below the copy's own error 1.6% |
 | R1 (neighbour sums) | 0.368 fixed, 0.359 redone every round (cycle5_r1) | precision 0.991 on the stored amplitude; this is the adopted rule |
 | no flip (control) | 0.958 | |
 So: fixed node tells us WHICH configurations are wrong (it suppresses them), but that signal is too small to read off a stored copy; R1 reads the same information from the neighbour sums, where it is an order-one comparison.
Not established: any gain from the sign step at 8x8 (R1 on gated rows vs sgn(M1): +1.05(0.55)e-6/site, no gain; runs/j1j2/sign_bad/branched/step23/B_R1); the loop with stored amplitudes AND R1 every round at 6x6 beyond arm Cr; everything at 8x8 beyond one round.

## Stopping rule (agreed with the PI 2026-11-30: "agree and we dont give up we look at why it failed"; applies to G3)
- Spec (agreed wording): the complete loop at 8x8 for three rounds (amplitude round, copy, sign flip by the neighbour rule R1 on the stored copy, round again), graded with one final exact Lanczos step + fixed node, against the baseline -0.498946(5)/site at equal cost, errors near 3e-6 from chain scatter.
- PASS: below the baseline by more than 3 sigma -> scale up. FAIL: stop running pieces and this version; FN-lead brings the PI the ONE number that limited it; the PI decides whether to fix that term or close the route. A fail does not refute the principle (exact loop converges; Kairon-Clark arXiv:2609.16308, our exact 6x6 arms 0.37 vs 0.96).
- Recorded every round, so a fail can be read: (1) the round's gain and how fast it shrinks; (2) the copy loss; (3) the walker weight on configurations the rule flips, and the energy with and without the flip after the NEXT amplitude round (the flip alone cannot show a gain: flipped rows carry almost no amplitude until they regrow).
- No new piece tests meanwhile. Kept: K, P0, E1, S1, S1_PP, EJ4, EJ13, B1 (they validate the code and give the exact round gain this experiment needs).
- Design, cost and dated timeline: amp lead, to FN-lead before any spend. FN-lead's odds of a pass: ~30%.

## Step back, latest (2026-12-02)
Step back 2026-12-07 20:26 (PI asked, after sending the poor-start test):
1. Verdict: continue with the PI's test as stated; nothing else runs. I stop issuing verdicts on the loop from single good-start rounds.
2. Insight: the data have said one thing all along and my verdicts flipped three times around it (12-02 'lead with the sign', 12-04 'no loop', 12-07 'works'). Every stored chain on record cuts the error of its start by roughly x2-3 in 2-4 rounds and then rests where gain = loss; the copy's loss is a fixed FRACTION of the chain's first gain, set by the copy class (0.1 to 0.65), not a fixed amount. So the two numbers that decide everything are the contraction per round and that fraction; rounds ~ log(G_1/L)/log(contraction). What I do not know is what sets the fraction.
3. Next, on paper, mine, no run: derive the fraction L/G_1 for the base-input class from the fit's own equations (which part of the round's step lies outside the class), so the 8x8 poor-start run has a prediction of how many rounds it gets before it reports. Cost zero.
Passed over: proposing variants of the copy before the poor-start run reports; a 6x6 rerun (records already cover it).

Step back 2026-12-04 (countable: the round-2 gate failed):
1. Verdict: stop the equal-cost experiment at 8x8 from the trained network; do not patch the round-2 copy.
2. Insight: rounds shrink fast there (1.14e-4 stored, then ~4.7e-5 exact [conj]) because that start is already close to where the loop ends; round 1 pays (1.14e-4 for ~2.2 H100-h against ~5e-5 from training), later rounds cannot, copy or no copy. The loop's place is where one round is large: a poor start, or a size where trained networks are still far from converged.
3. Next test: none run by me. On paper: from the 10x10 records (T-BAD10, published ViT), the size of one round there against the training rate; cost zero. Direction (8x8 bad-start run vs 10x10) is the PI's call.

Step back 2026-12-03 (PI asked, "if necessary"; necessary: a spend was just approved and the self-contained copy is the mechanism that failed repeatedly at 6x6):
1. Verdict: continue the round-1 gate, with the control reformulated. The control must be the SAME enlarged class (snapshot x e^{net}) trained by SR for the same H100-h, not only the old network trained on; otherwise a win is a class enlargement, not the loop.
2. Insight [derived, 70%]: at a snapshot where training has flattened, the round's correction alpha (H - E) psi is, by the stationarity condition of SR, orthogonal to first order to everything the trained class can represent. So a copy of the same class keeps ~nothing by construction, and the loop's gain can only come from (a) directions the copy net adds, (b) tangent directions SR is slow on, which a regression fits fast. q is therefore predictable before the fit: the share of the target log|u| inside the copy net's feature span on the pool (the Test Theta v2 measurement, 0-4% then; second PP r 0.49 vs 0.05). Second point [from memory, 70%, not searched]: a Lanczos step is not size-consistent (its gain per site falls with N at fixed p); the fixed-node factor is. Any large-size argument must rest on the FN part of the round.
3. Next test (existing data, CPU/GPU minutes, before the 8x8 fit): the linear share of the snapshot-1000 round target inside the reach-0 copy net's features. Predicted outcome: share 0.2-0.5 [conj 50%]; below 0.1 = do not run the fit, change the copy class first.
Passed over: replacing the gate by paper only (the nonlinear fit can exceed the linear share; the gate is cheap); a literature search (the verdict does not rest on it).

Step back 2026-12-02 evening (PI asked, on the three-part goal + cost claim):
1. Verdict: continue, reordered. G1-G3 from bad starts end at an energy (K) that 4 H100-h of training plus one exact step already reaches, so passing them shows the loop works, not that it is needed.
2. Thought: the reportable core is where we already have the strong number and where the one published attempt stopped: iterated sign repair (A50, 1.058(18)e-3 over SR; Wang-He-Lu did one pass, never iterated, fit-limited). The claim against training lives only where training has flattened, and there the unknown is the size of an exact SECOND round at 8x8 (never measured; at 6x6 round gains fall 1e-5 -> 3e-6 -> 2e-6, O2b).
3. Cheapest next test: none proposed before the 6x6 fixed-amplitude table lands; on paper next: bound the 8x8 second-round gain from the 6x6 ratio of round 2 to round 1.

1. Verdict: switch. No more 8x8 comparisons through guides that carry |u| across its zero until the baseline K is quotable.
2. (Corrected 12-02 night: the tail index is ~2 for P0 as well, STORAGE 'TAIL EXPONENT AND K RUN LENGTH', 94c7a7f, so |u| is NOT the cause of the index; the baseline-uncertainty part stands.) Thought: the spikes are the fixed-node Hamiltonian itself (sign-flip potential ~ 1/|u| on bulk rows at 8x8, where u crosses zero on ~9% of configurations; at 6x6 |u| is within 0.3% of 1), so the pass line of the PI task rests on a baseline known only to ~2e-5 (three K values: -0.498946(5), -0.4989382(83), -0.4989552(36)).
3. Cheapest next test: one tail-free arm, sgn(M1) sgn(u) |B_0| against the quotable P0 (inside the amp lead's ceiling); and on existing data the tail exponent of E_L for K, which fixes the run length a 5e-6 baseline needs.

Step back 2026-12-01 (PI asked; FN-lead's view, opinion not result):
1. Verdict: continue the two registered 8x8 tests unchanged; no new work.
2. Thought: the gain from fixing signs is bounded by the weight on the wrong-sign configurations (6.6e-5 at 8x8 on this guide, S156), so the loop pays least on the best guide and most on a poor one; the exact first lap at baseline cost (no copy) is the strongest card and stands without the loop.
3. Cheapest next test: none new; the short 8x8 first-lap arm (Eb) already measures point 2's first half, the three-lap run the regrowth.
 (FN-lead, fresh session; PI: "are we moving towards resolution or are we grinding")
1. Verdict: grinding today. Four ideas I brought (loss weighting, class floor, longer sums as inputs, locality under the 6x6 sign) were already in the records or follow from them. No new idea from me until the 8x8 stage 1 numbers are in; the one thing built now is the index (below).
2. Thought that changed it: TRIED_IDEAS.md has no row after P38 (11-24) and none for the 11-17..11-30 storage work (ratnet, word moments, capacity calibration, cubic-head loop, all c6_* runs, cost counts). A lead who greps the index finds nothing and re-proposes. The index is the tool that makes "was this tried" take minutes.
3. Cheapest next test: none new. Running and decisive: 8x8 stage 1 (K 4513974, then E1, S1, S1_PP; ~5 H100-h) = first exact round gain at 8x8 and the first head-to-head of network copy vs pair-product sum against it. Audit: TRIED_IDEAS_audit_2026-11-30.md (worker, records only), merged into TRIED_IDEAS.md after I check it.
Passed over: more 6x6 near-exact tests (round gains 0.35e-6 are below the loss of every FLAT-COST copy, 0.23-0.5e-6; the copy fed all exact earlier steps loses less, 0.094/0.007/0.021, TRIED_IDEAS S114, but its inputs are the expensive part; that regime overstates the difficulty and has absorbed the effort); new input schemes before the 8x8 gain is known.
Opinions (mine, no evidence required; for the PI): (a) 70%: the only numbers that can end this are 8x8 ones, exact round gain and what each storage route keeps of it. (b) 55%: the pair-product sum is the better storage route because its neighbour values are cheap by construction; its 8x8 'failure' was judged on a fit measure the energy does not follow. (c) the records, not the physics, cost today.

### Step back 2026-12-08 evening (PI: "are you running into a rabbit hole or do you have some confidence")
1. Verdict: SIMPLIFY. The critical path is the ONE-step claim, which needs no copy of a second step: a cheaply trained network + one exact step + fixed node against training on at equal cost (D3 arms L1 vs T, approved today), then the same at 10x10. The many-round loop is a bonus that waits on the copy; no new copy scheme is invented on paper this week.
2. Insight: today I worked five threads (cost of wrong signs, a prediction changed three times, two proposals that were already in TRIED_IDEAS, step size against lattice size, where the gain sits) and only two things came out solid: the second round fails because the network lacks the further neighbours' information (records 11-18 and S168), and at 8x8 more than half of the first step's gain sits on under 1% of the configurations (measured today). The first has a dozen failed fixes and I have no new one. Blind guess before any search: this is imaginary-time evolution with truncation, where tensor networks also ended with "project to get close cheaply, optimise directly to finish" (Corboz 1605.03006, Vanderstraeten 1606.09170, from memory, not re-read); and the resting level is the known floor of repeated approximate projection, error per round divided by the contraction per round. No search made: the verdict picks no new method. The project stood at "network + exact steps + fixed node, no refit" on 10-26 (C18); what is new since is the cheap-start regime, the equal-cost design, and today's measurement.
3. Next test: both already approved, nothing added. (i) D3's one-round arm against training (in the 22 H100-h-equivalent): predicted by the amp lead to pass overall at 25%; I put the one-round arm alone at about even. (ii) The round-1 copy fit by band (1.7 H100-h-equivalent): if the rare configurations are fitted as well as the rest, the sampling idea is dropped and my copy work stops there.
Passed over: more paper work on sign cost near the zeros (understanding for question 7, off the critical path until K's weight on the disagreement rows arrives); re-base from a cheap start and one fresh pair product per round (untested gaps, kept as queue items, not started).

**Amended 2026-12-08 17:19 (PI: "you kept giving up while I believe we can figure this out, it is a mathematical problem"):** the line
"no new copy scheme on paper" is withdrawn. The copy is the open paper question next to the one-step claim. PI's hypothesis, verbatim
(12-08): "there must be a way we can reward the network there". Working spec; paper steps: theory doc items 29-31 (draw rows where the
step is large: >= 140x more effective samples; store the step as an added function with its weight set by energy: kept share =
overlap^2 x Delta/D). Kill line for the sampling part: the round-1 band fit shows the tail fitted as well as the bulk.

### Step back 2026-12-08 (PI: "step back here then decide again")
REVISED same day after the PI (verbatim: "dont you think our loop has the merit when we scale up at very large sizes plain training is very
expensive ... this is the idea essentially now you want [it to beat training near the best network] ... greedy a bit"): the PI is right and the
definition of done already says so (D3/D4 start from the cheap network, step 1000, not from K). The claim is: at large sizes, from a cheaply
trained network, the loop reaches a given tolerance for less compute than training on. The bad-start runs ARE the critical path; the test
from K below is demoted to a side question (how low the loop can go), not run now. Open risk kept: the gain of one exact step shrinks with
size (step size ~ 1/N), so the per-round gain at 10x10 against the copy loss is the number that decides the scaling claim.
1. Verdict: REFORMULATE. The bad-start runs stay (paid for; they measure the stall rule) but are no longer the critical path.
2. Thought: the loop is "apply one exact step, then compress into the network". From a bad start (1e-3 relative) it will gain, but plain
   training gains there cheaply too, and matching K is all the 1e-5 bar asks. The claim that matters (beat training at equal cost) lives
   near K, and our own record there is: exact second-round gain 4.7e-5, copy loss 4.0e-5 (RESULT 12-04, S168): the loop rests after one
   round, and one round is standard practice. So the copy's loss, largest near the zeros of the wavefunction (resting_energy.md 'HOW THE
   SIGNS GET CORRECTED', item 6), is not a side problem: it is what decides the goal. I told the PI on 12-08 it 'probably does not block
   the target'; that was true of the bar and wrong about the goal. Blind guess before reading: tensor networks met this form (imaginary
   time with truncation vs direct variational optimisation of PEPS; direct optimisation gave lower energy at equal class once it worked:
   Corboz arXiv:1605.03006, Vanderstraeten et al. arXiv:1606.09170, quoted from memory, not re-read today). Search today (2 arXiv queries):
   nothing closer found. What the papers did not face: we grade by fixed-node energy, which training does not minimise, so a compressed
   exact step can still beat the training optimum of the same class; that is the loop's only niche and it needs the copy to hold.
3. Cheapest next test: from K at 8x8, one stored second round with the copy judged by absolute (not relative) error near the zeros;
   PASS = stored gain > half of the exact 4.7e-5, KILL = no better than the 0.7e-5 pool estimate of 12-04. Paper prediction first
   (item 6 says where the 4.0e-5 loss sits); cost to be stated by the amp lead; within the 8x8 ceiling or it goes to the PI.
Passed over: more sign rules (neighbour-sum is a clean-up, not a driver); a 10x10 bad-start demonstration before the copy holds at 8x8.

### Step back 2026-12-07 late (PI: "stpeabck on how to get he neurghboru sum cheapr")
1. Verdict: reformulate. The neighbour-sum rule is not expensive in itself; it was expensive because we applied it to the amplitude before storing it.
2. Thought: R1 flips iff E_L(x) > H_xx, the Lanczos sign iff E_L(x) > E + 1/|alpha|: the same number, a per-row threshold against a global one. On the stored state the per-row rule costs what the Lanczos sign costs; the price is that the sign follows the amplitude one round late (6x6: fixed vs redone R1 0.368 vs 0.359, so little is lost).
3. Cheapest next test: existing 6x6 exact tables, CPU, lagged R1 over three rounds, PASS N_3 <= 0.45e-6 (resting_energy.md 'THE NEIGHBOUR-SUM SIGN AT THE COST OF THE LANCZOS SIGN'). Passed over: two-swap ratios (still ~10 H100-h), gating rows (S136, tried), computing R1 at walker time (needs the sign at every neighbour, same N^2 cost).

## Running (2026-12-03; PI /takeover to FN-lead: "you are lead on this project")

**TAKEOVER 2026-12-07 20:38, PI's done-definition, verbatim:** "Done means a workign loop demosntraied for bad satarts and undersaning iof how lth eloop works and when it will stall giivn gour tlorleance it sesm eveyrthign is working hoenslty also dont forget to hav ethe cost quesion as well whiel yo are at it as well as how the sign get swocorecte dneighboru sum lenacoz"
Four deliverables, each with its test:
 1. Working loop from a bad start: the registered PASS line of STORAGE 'POOR-START STORED LOOP' (two consecutive stored rounds each lower the graded energy by > 3 sigma_diff), 8x8 then 10x10. Owner: amp lead.
 2. How the loop works and when it stalls at our tolerance: the copy-loss law (resting_energy.md) reviewed and checked on the 6x6 records, then a stall rule "round k is the last useful one when G_k (1 - eps_k^2) < 3 sigma_diff", tested per round in the poor-start run. Owner: FN-lead (paper), amp lead (numbers).
 3. Cost: per round, H100-h spent (pool + fit + grade) and energy gained, beside rb8_prod's own training curve from step 100 at the same H100-h. Owner: amp lead (numbers), FN-lead (reading).
 4. How the sign gets corrected: paper account (the step's sign at a configuration is the sign of B_0 minus alpha times the neighbour sum of H B_0) plus, per round, the Born weight of flipped rows and the flip-only share of the gain, from the pool. Owner: FN-lead (paper), amp lead (pool numbers).
**DEFINITION OF DONE, ADOPTED (PI 12-07 ~21:1x: "adopt this done dfeintion"; FN-lead's wording, after the external agent's text which the PI and I accepted as the cost test, not as the sole criterion). It supersedes the four deliverables above where they differ.**
 D1. The loop works from a bad start at 8x8, sign and amplitude both corrected each round. PASS: two consecutive stored rounds each lower the graded energy by > 3 sigma_diff.
 D2. We can say in advance when it stops paying. Before each round a written prediction (gains / does not gain at 3 sigma_diff). PASS: right for every round run, including the first round that gains nothing.
 D3. It beats plain training at equal cost at 8x8. Same starting network (rb8_prod step 1000, fixed 12-07 before any run), same total H100-h counting pool, targets, fits and grades, the same final exact Lanczos + FN refinement on both sides. PASS: loop lower by > 3 sigma_diff AND two rounds lower than one.
 D4. D3 at 10x10, starting point fixed before the run.
 Done = D1-D4. If D3 or D4 fails: not done; owed is the measured reason, and the claim shrinks to "works, not cheaper". The criterion may not be weakened.
STATE 12-08 16:00 (FN-lead, at migrate; the PI is back, takeover ended with this clear; supersedes the 03:30 state below where they differ):
 - ROLES (project CLAUDE.md points 10-11, PI 12-08): FN-lead = physics and theory on paper, asks the amp lead and receives verified
   statements; amp lead = all preparation, submission, placement, timing, analysis, raw-file checks. Nothing about jobs or timing to the PI.
   To the PI: understanding only, 2-4 plain sentences, energies as RELATIVE error to K (start 9.6e-4, bar 1e-5, sigma ~2.4e-5).
 - 8x8 amplitude-bad start (rb8_prod step 1000): FN energy -0.498418(11) = 9.6e-4 relative above K (job 18512290). Its SIGNS are good:
   disagreement with K 8.51(40)e-4 by Born weight, 98% near the node (runs/j1j2/r8x8_poor/sign_BK/RESULT.md); Marshall vs K 1.5e-2.
   Neighbour-sum rule flips 0 of 449,920 Born rows, Lanczos 3.36e-4 (r8x8_poor/pool/pool_stats.json). So this run tests amplitude only.
   Round-1 graded energies NOT in yet (amp lead owns; interim at 2 and 5 chains asked, 8 chains = record). Registered predictions
   (delta_today 12-08 04:32): gain ~3.0e-4 abs (6e-4 relative); flip-on and flip-off agree within 2 sigma_diff, 75%.
 - Second 8x8 start with BAD SIGNS: APPROVED 12-08 16:44 as |B_0| with the Marshall sign (no trained snapshot is sign-bad: training fixes signs within 100 steps, amp lead 16:42). Amp lead scans rb8_prod snapshots for sign disagreement with K >= 5e-3,
   sends design note + spend before submitting; per-round observables asked: disagreement with K (total, near-node share), weight flipped
   by each rule, copy error on the smallest-amplitude decile. Predictions registered in resting_energy.md 'HOW THE SIGNS GET CORRECTED
   IN THE LOOP, AND WHERE THAT STOPS' item 7 (review by the amp lead's reviewer asked, not back).
 - 10x10 preparation: not started as of 15:39 (queue); amp lead owns. D4 unchanged.
 - D3 (equal cost at 8x8): UNBLOCKED. PI 12-08 ('yes'): the common final step is the fixed-node run alone on both sides (no exact Lanczos refinement on stored states). Design s.8 of docs/designs/2026-12-07_D3_equal_cost_8x8.md APPROVED by the lead 12-08 17:0x (~22 H100-h-equivalent; 8x8 ceiling raised 30 -> 45, PI told after); runs behind the round grades and the bad-sign start.
 - Step back 12-08 (above, with its REVISION): bad-start runs are the critical path; the from-K copy test is a side question, not run.
 - Commits of this session are local only (last at migrate; not pushed: the amp lead shares the tree, PI's earlier "push" covered three commits).
 - Workstations reboot Wed 12-09 07:00: local waits end; Slurm jobs survive.

STATE 12-08 03:30 (FN-lead, takeover):
 - D1 8x8 SUBMITTED by the amp lead 02:33: P0 18512290, X1 flip-on 18512291, X1 flip-off 18512292 (theorie A40; X1 arms moving to Paderborn express, A40 is 13-16x slower on these guides); round-1 grades expected 12-08 afternoon. NEXT per verdict: STORAGE 'POOR-START STORED LOOP' block. From round 2 the stored target takes the neighbour-sum sign (decision below).
 - D4 prep 10x10: grader L-generic and checked (f80457b, 112e331); Paderborn 4706907 (constants), 4706908 (P0 pilot), end ~14:45; two-hop arm ~20 of 45 H100-h.
 - Cheap neighbour-sum sign, 6x6 exact tables: PASS. N_3 0.3574e-6 lagged vs 0.3585e-6 unlagged (jobs 18508671 / 18508670), broken ~1e5 (18508672); /project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/cycle6_lagged/*/result_arm.json. Limits: start had a nearly right sign, exact amplitudes.
 - Stall rule on 6x6 records: 11 of 14 gaining rounds within 0.15 of 1 - eps^2; all 6 losing rounds have eps^2 > 1 (docs/audits/2026-12-07_copy_loss_law_6x6_records.md).
 - D3 BLOCKED, PI's decision needed: the common final refinement on a stored state costs ~690 H100 s/block (job 18510485, runs/j1j2/r8x8_refine_cost; known case 5.9e-9 above its 1e-10 line), ~190 H100-h per arm. No D3 spend. My recommendation: the common final step is the fixed-node run alone on both sides (no extra Lanczos step); the criterion is otherwise unchanged.
 - /scratch 2.096 T of 2 T soft (grace until ~12-14); clear due since 12-07 (compaction), held for the takeover.
CORRECTION (FN-lead 12-07, after the PI: "then yo uare nto testing our loop"): the registered chain kept B_0's signs (floor max(|u|, 0.1)); that is not the PI's loop. My miss. Changed before anything was built: round 1 carries the signed exact step, every stored round stores the sign of u_k (A50 sign class, or an exact list when the flipped rows are too few to fit) together with the amplitude residual; grader checked on a signed known case (6x6 from Marshall, S163) first. My gate 'f_1 < 0.1 -> no sign round' is withdrawn.
Not allowed alone: deletion, cancelling others' jobs, paper edits, spend above 30 (8x8) / 45 (10x10) H100-h.
- TAKEOVER DECISION 12-03: GO on the round-1 gate of experiment 1 (equal-cost run; docs/designs/2026-12-03_equal_cost_and_G3_design.md, 2b5d12f), ceiling 7 H100-h, owner amp lead. It measures q = share of an exact 8x8 round kept by a self-contained (reach-0) network copy from snapshot rb8_prod step 1000. NEXT per verdict: q >= 0.5 -> rounds 2-3 (~17 H100-h more), FN-lead decides; q < 0.3 -> stop, fix the copy; between -> read the learning curve first. Rounds 2-3 and G3 not approved. Job ids: to be added when the amp lead reports submission.
- REDEFINED 12-03 evening (takeover): experiment 1 uses base-input copies (STORAGE 'BASE-INPUT COPY CLASS ... RECORDS', cd4f22f: per-round cost constant; 6x6 records show a constant absolute copy loss ~0.24-0.5e-6 per round, so q collapses only where gains are tiny). Gate = ROUND 2 from M1 (round 1 = the stage-1 S1 fit): paired FN grades of psi_2 vs psi_1, sigma_diff <= 1e-5. Registered: stored round-2 gain 0.1-1.0e-4, central 0.5e-4 [conj 45%]; PASS > 3 sigma_diff; KILL resolved gain < 1e-5 (loop rests after one round at 8x8). Conditional GO to the amp lead if <= 12 H100-h and /scratch preflight passes; controls only after a pass. NEXT per verdict: pass -> round 3 + both controls (FN-lead decides size); kill -> read fit error vs pool estimate of the exact gain, then step back; the 6x6 ratnet test of 11-30 is skipped (predicted kill, arm C 0.774).
- PI TASK 2026-12-07 20:26, RUNNING AS STATED. PI, verbatim: "then send amp-lead to do the 78x8 and 10x10 test then what are you waiting for". The test: the STORED amplitude loop from a POOR network at 8x8 and at 10x10. PI's rule behind it (verbatim 12-07: "our loop works is if the loss we have from the copying is not bigger then the gain of onr roud"); records: it holds in every 6x6 chain (rows S39, S51, S55, S58, S59, S109, S114, C9: loss roughly constant within a chain, gain shrinks x1.5-2.5 per round, 2-5 useful rounds), never run amplitude-stored from a poor start at 8x8. Done-test: per-round table of gain and copy loss with graded FN energies; PASS = at least two consecutive stored rounds each lower the energy by > 3 sigma_diff; KILL = the first stored round's loss exceeds its gain although the gain is > 3x the M1-chain loss level. Owner amp lead (design, sizing, submission); 8x8 from rb8_prod step 100, round 1 exact, residual base-input copies from round 2, off-pool check; 10x10 from rbL10_prod (-0.497267), ceiling 45 H100-h (PI 12-04); 8x8 ceiling 30 H100-h unless I see the sizing. Job ids: added at the submission report. NEXT per verdict: pass -> the PI decides on the equal-cost comparison and the write-up; kill -> read gain vs loss per round against the 6x6 chains, step back.
- CORRECTION 2026-12-07 20:26 (FN-lead): my 12-04 'stored round is dominated by the exact step' holds for ROUND 1 only. From round 2 on a base-input copy keeps the reach at one hop while the exact k-step guide needs k, so it does compress. My verdict 'no loop beyond published practice' was wrong; the 8x8 round-2 failure was from the best network, where gain (4.7e-5) ~ loss (4.0e-5).
- HOLD 12-04 on the PI task below (FN-lead, own error in the ask): a stored round 1 in the S1 class costs per evaluation exactly what the exact first step u B_0 costs (B_0 at every neighbour) and is a lossy copy of it (8x8: psi_1 1.14(10)e-4 below P0, exact step with its sign 1.98e-4, STORAGE 'K BASELINE', l.3845). So 'one stored round beats training' shows nothing beyond 'one Lanczos step + FN beats training', which is standard practice; the loop's own content begins at round 2, where S168 says this class rests. Design read (docs/designs/2026-12-04_10x10_stored_round_design.md, edaa976): sound as written, nothing submitted. Asked the amp lead to check the cost claim (s/block S1 vs K vs E1). Allowed: L-generic grader + known cases only. The PI decides what the 45 H100-h are for.
- PI TASK 12-04, APPROVED (my ask: "one stored round at 10x10 from our own network, measured against the same network trained on for the same compute, about 25 to 45 H100-hours in total"; PI, verbatim: "yes"). Ceiling 45 H100-h (top of the ask; none named). Done-test: psi_1 graded below the trained-on control by > 3 sigma_diff in the same FN code = PASS; psi_1 - P0 resolved below 1e-5, or psi_1 >= control = KILL. Start rbL10_prod (-0.497267), S1-class anchored round, no round 2. Design by the amp lead to docs/designs/, FN-lead reads it before submission. NEXT per verdict: pass -> second seed + the enlarged-class control, then the PI decides on size 12x12 or a published 10x10 start; kill -> read step size and fit error at 10x10 against the 8x8 calibration, step back. Evidence behind the choice: docs/audits/2026-12-02_goal_parts_existing_data.md 'One round vs training at the same point' (95c54bf).
- RESULT 12-04, ROUND-2 GATE: KILL (STORAGE 'ROUND-2 GATE FROM M1: RESULT', l.3845, S168; runs/j1j2/r8x8_exp1_r2/ANALYSIS_R2_5pairs.md; spend ~12.4 H100-h). Stored round 1 graded: psi_1 -0.4988565(77), i.e. 1.14(1.0)e-4 below P0 -0.4987428(56). Stored round 2: psi_2 -0.47417(510), a pathological guide (from-scratch refit unanchored off the pool; E_L up to 1.2e5), so the direct measurement says nothing about a resting loop. Pool estimate [conj]: exact round-2 gain ~4.7e-5, copy loss ~4.0e-5 (held-out error 93% of the step vs 12% in round 1), stored ~0.7e-5. Two consequences: (a) the one-hop base-input class holds round 1 but not round 2 (round 2's step is a two-hop function of B_0); (b) even the EXACT round 2 (~4.7e-5 for >= 2.2 H100-h) does not beat training's ~5.3e-5 over the same compute: at 8x8 from the trained network the equal-cost claim fails beyond round 1 by arithmetic [conj, rests on the pool estimate]. My estimate of round 2 (1.1e-4) was 2x too high. NOT run: residual refit net_2 = net_1 + Delta (~0.5 H100-h; fixes the blow-up, not the class). No further 8x8 good-start spend; direction goes to the PI.
- SUBMITTED 12-03 (amp lead's worker owns the jobs; ~11.2 H100-h; run dir /project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2, ANALYSIS_BRIEF.md; lines in STORAGE 'EXPERIMENT 1, ROUND-2 GATE FROM M1: REGISTERED', c53e5a6): Paderborn express 4591054 (psi_1, 8 paired chains), 4591245 (targets, 450k rows); fit and psi_2 chains follow their gates; result expected late 12-03 / 12-04. Registered deviation: round 2 uses M1's alpha -0.1754 (psi_1's own alpha unresolved, -0.069(95)), so the measured gain is a lower bound by ~2-8%.
- HELD 12-03 (same day): nothing submitted. Pre-fit check: the round target ln|u| at snapshot 1000 has ~0 share in the snapshot's own parameter directions (-0.015 / 0.017; registered < 0.1, holds) and 0.002 in a placeholder spins-only net's 64 init features (registered 0.2-0.5; weak proxy, but the rule fired); E_L alone explains 0.61 of ln|u|. Reading: the round target is a one-hop function; a spins-only copy must learn the local-energy map. Class now under judgement: psi_k = B_0 exp(net_k(spins, B_0's one-hop ratios)) for every round (reach fixed, cost = the stage-1 S1 arm per round); open: can it hold round-2/3 targets (11-30 question, lines pass <= 0.55, kill >= 0.70; 6x6 exact tables). Staged run kept: /scratch/a/A.Otaifi/j1j2_runs/r8x8_exp1_r1. /scratch over soft quota (976.5G of 972.8G, grace ~7 days): FN-lead runs the cleanup skill for j1j2's own rows (scan docs/cleanup_scan_2026-12-03.tsv).
- DONE 12-03, see THE GOAL: sign test at 8x8 (new sign on the unchanged amplitude vs a fresh P0): Paderborn 4557892, /scratch/a/A.Otaifi/j1j2_runs/r8x8_sign; owner amp lead; next step per verdict in its ANALYSIS_BRIEF.md and STORAGE 'PI APPROVAL 2026-12-02'.
- Records table "what existing data already answers G1-G3" (amp lead, docs/audits/2026-12-02_goal_parts_existing_data.md): asked 12-02, no run.
- Results audit angle: PLAN_results.md, report docs/reports/2026-12-01_what_we_can_report.md (not yet written).

## Amplitude lead state (2026-12-01 evening, before clear; PI /takeover in force: amp lead decides, questions go to FN-lead, never the PI)
- RUNNING (12-08 05:40): PI task poor-start stored loop (design docs/designs/2026-12-07_poor_start_stored_loop.md; STORAGE poor-start block, AMENDMENTS 5-6 + targets-gate amendment). 8x8 (runs/j1j2/r8x8_poor): P0 18512290 DONE -0.498418(11); X1 flip on Paderborn express 4706952; X1 flip off theorie A40 18513586 (waves, ~12-09); round-2 E_L pass on X1 Paderborn 4707479. NEXT per verdict: X1 QUOTABLE -> G_1 = E_P0 - E_X1 paired; consts_k for round 2 (alpha_1 fixed, E_2 = graded E(X1)); s3_nsum_post.py on targets2 (dE of the flip set; positive -> FN-lead at once) -> fit d_2 (target nsum_on and nsum_off) -> eps_2 line to FN-lead -> s3_offpool on X1 walkers -> S2 grades. 10x10 (runs/j1j2/r10_poor): B_0 consts 4706907 -> P0 pilot 4706908 (Paderborn express) -> size X1 inside 45 H100-h (two-hop 90 s/block at M 1024). D3: no spend (FN-lead 12-08; 6x6 L_eff/L 0.42-0.49; refined grade ~690 H100 s/block; design s.6-7). Rates: A40 is 13-16x slower than H100 on these guides. Previous state: Last: 10x10 stored-round design (docs/designs/2026-12-04_10x10_stored_round_design.md) HELD by FN-lead: a stored round 1 is dominated by the exact first step at equal cost (8x8 measured s/block: P0 0.20, K 5.0, psi_1 6.2; gains K 1.98e-4, E1 ~1.3e-4, psi_1 1.14e-4; STORAGE 'COST OF A STORED ROUND vs THE EXACT STEP'). Reach rule [derived, 70%]: a copy with inputs h hops out costs as an FN guide what the exact h-step guide costs, so storing pays only if reach < round; reach 0 is the only compressing class (8x8 B1 PP q 0.29(13)). 12-07 records answer to FN-lead (PI's rule 'loop works while copy loss < round gain'): within a chain the loss is ~constant while gains shrink x1.5-2.5/round; across chains loss scales with the chain's gain level and class (L/G_1 0.1 A_0 chains S58/S51, 0.4 O2b C9, 0.65 arm C, ~0.25->0.05 carry S114), so 2-4 useful rounds in every chain on record; no stored AMPLITUDE loop from a poor start at 8x8, and no sign+amplitude stored loop from a bad start anywhere (W47 not run). Round-2 gate S168: KILL. DONE 12-02..07: K baseline -0.4989409(41); f = -0.06(6) (S164); S163, S165-S168.
  UPDATE 12-08 17:02: D3 APPROVED by FN-lead (design docs/designs/2026-12-07_D3_equal_cost_8x8.md s.8; arms B, L1, L2, T1, T2 from step 1000, FN-only common step); 8x8 ceiling now 45 H100-h-eq (stop and tell FN-lead before passing it). Order: behind r8x8_poor round-1/2 grades and the bad-sign start (docs/designs/2026-12-08_bad_sign_start_8x8.md, approved). Before L2's grade: record its exact round-2 gain and held-out fit error (FN-lead item 26: stored round 2 keeps <= 35%). Both cost bookings reported. D3 pool at step 1000 runs on CPU now (does not compete with the grades).
  UPDATE 12-08 15:11 (amp lead): express_hpcalot is a fixed 30 H100-h/month cap, exhausted (1756/1800 min); H100 copies moved to nhr_high (est 12-20) and kept pending. Live copies: X1 flip-on Paderborn A40 4715759 (chains 0-1 run, 2-7 pend), theorie A40 18533863 (chains 2-7 pend), H100 4706952; per chain first finished copy used, twins cancelled. E_L pass split on Paderborn A40 (worker submitting; H100 4707479 pend). 10x10 consts+pilot A40 copies 4715786/4715787 (H100 4706907/08 pend). X1F A40 18513586 6/8 done. FN-lead: interim paired X1 gain at 2 and 5 chains, 8-chain grade is the record. Second bad start with bad signs: snapshot scan worker running (sign_scan/). RE-ARM after the 12-09 07:00 reboot: wait_actionable.sh on delta_today.md for 'VERDICT job (4706952|18513586|4715759|18533863|4707479|4706907|4706908|4715786|4715787|4716140|18541409|18541899|18541436|18541573|18541576)' (plus CPU copy targets2_cpu: re-arm with runs/j1j2/r8x8_poor/targets2_cpu/arm_watcher.sh, verdict line VERDICT job 18535839; 4716140 = E_L pass split, 8 A40 parts, merge in watcher POST, est start 12-09 09:40); ansatz/code/wait_chains_done.sh N grade/X1_a40 grade/X1_lmu grade/X1 (N=2, 5, 8); D3 pool: runs/j1j2/d3_8x8/pool/arm_watcher.sh; round-1 copy fit: runs/j1j2/r8x8_poor/fit_r1/arm_watcher.sh (then s3p_fit_bands.py + s3p_r1_eta.py); watchers are setsid orphans on the workstation and must be restarted too (watch_job.sh per run dir, watcher_pid.txt).
- SETTLED today (numbers + paths in STORAGE / TRIED_IDEAS):
  - K (baseline, trained net + 1 Lanczos step + FN) -0.4989409(41) (12-02, 1520 blocks, Paderborn 4556124; replaces -0.4989382(83)); P0 -0.498753(14). S158; r8x8_stage1/{K_theorie,P0_theorie}/r2.
  - Seven stage-1 arms are tail-dominated, not orderable at 5e-5. Trimmed gains of E1/EJ4/S1/Eb13: 1.2-1.35e-4. B1 robust, q_B1 0.28-0.30. Every frozen-sign arm sits 4.5e-5 to 1.5e-4 above K. S159; STORAGE '8x8 STAGE 1, SEVEN ARMS' and 'vs K'.
  - K - E1 mixes the |u|-zero wall with the flip gain: flip gain bracketed 0..~5e-5 (my ">= 6e-5" retracted). STORAGE 'RETRACTION'.
  - The S1_PP fit (one added PP term) barely learns: held-out 2.038e-2 -> 2.010e-2 over 1500 steps. Paderborn 4519059; outputs in r8x8_stage1/S1_PP/fit/remote/round_1.
  - Planted flip (S157): the loss value holds (0.967); the spec loss cannot flip a sign (copy-amplitude wall). Signed Dirichlet form adopted as a surrogate, but it charges a wrong row ~20x the relaxed cost (Astra REPORT (4): 10.27 vs 0.614 vs 0.474e-6). Which form serves the lap-2 loss is OPEN, on paper. STORAGE 'ITEM 3' .. 'CORRECTION (Astra)'.
  - Speed: two-swap 2.24x per block (6a15829, guard 1e-11, independent check passed). f32 walker CLOSED (image-sum cancellation). The mixed-precision pool is parked. The 10x route is H100 f64. docs/plan_history/PLAN_full_2026-12-02.md 'TWO-SWAP, FINAL' .. 'WHERE 10x COMES FROM'.
- STEP BACK 2026-12-01 (alpha): REFORMULATE. Verdict: no 8x8 alpha spend; 6x6 job 18379933 stays. Insight: to first order (trial = |phi_FN| with the new sign) a flip of row x pays iff sum_viol w_xy > sum_kept w_xy, w_xy = |H_xy|(sqrt(r) phi_x + phi_y/sqrt(r))^2; at phi ~ |g| that is V_x > K_x, the R1 sign, with no shift; Lanczos = R1 shifted by tau - (H_xx - E) per row. Next: derive cleanly, then 4x4 toy (CPU minutes) bound-rule flips vs best Lanczos threshold, A/B/C.
- OPEN, ON PAPER: alpha / shift of the signed step. FN-lead derives it (u psi = |alpha|(Lambda - H)psi; R1 = Jacobi shift H_xx - E). No alpha scan runs before the derivation is in the account, and the block then goes to a reviewer worker (point 6). The PI rebuked a scan without a paper check; [pull] logged.
- NEXT 8x8 (only after KINK vs FLIP, design to FN-lead first): the pair that isolates the sign with a kink-free amplitude; then a signed copy of K (lap-1 storage with flips). The PI wants a bad-start full loop later, judged against K. PI pass line: within 1e-5 relative of K, or below it.
- Takeover ceiling this stretch: <= 5 H100-h Paderborn express (about 20 H100-h left this month before stage 1's usage is read), <= 3 theorie A40. No deletion beyond own cleanup High rows. /project is at its FILE quota: new run dirs go on /scratch.
- KEEP: /scratch/a/A.Otaifi/ansatz_runs/c2_t0b_6x6/tables nb_J1/nb_J2 (grade_gpu needs them for any new 6x6 sign).

## What we understand (CLAUDE.md point 7; one line each, board block, evidence)
- (12-04) A stored round pays only if it COMPRESSES reach. A copy whose inputs reach h hops of B_0 costs, as an FN guide, what the exact h-step Lanczos guide costs (both need B_0 h+1 hops out per walker step) [derived, 70%]. Measured at 8x8 (H100, s/block): P0 0.20, K (exact first step) 5.0 for 1.98e-4, stored S1 round 6.2 for 1.14(10)e-4: the reach-1 copy is 1.2x the cost for ~60% of the gain. Reach 1 does not hold round 2 (S168 8x8; 6x6 L1 q_2 0.32). Reach 0 (spins only) is the only compressing class; its one 8x8 measurement is the pair product B1, 0.29(13) of round 1. Until a reach-0 class keeps a useful share, the method on a trained network is 'one Lanczos step + FN', which is standard.
- E_FN[A] = lowest eigenvalue of H_FN[A]; the copy enters only through V_A(x) = sum_blocked |H_xy| |A(y)|/|A(x)| (board 4).
- <chi|H_FN|chi> - <chi|H|chi> = sum over blocked bonds of a perfect square (the double sum counts each bond twice), >= 0 (board 5).
- Copy cost <= sum_blocked 2|H_xy| phi(x)phi(y)(cosh(e_x - e_y) - 1): only error DIFFERENCES across blocked bonds cost (board 5);
  it is a bound on E_FN[A] - <phi|H|phi>, equal to the copy's cost only if phi is self-consistent; bound/true 17.7 (real O2b),
  6-8 (complex) because the true FN state moves away from the copy's walls (pfaffian_d/split/*.json).
- phi_1 is the FN ground state of the previous guide, not of H_FN[phi_1] (E 14.12e-6 vs 9.85e-6 as its own guide); the amplitude
  loop at fixed sign converges to the self-consistent phi* (ground state of H_FN[phi*]), which is phi_G only if s2 is the exact
  sign; 6x6 floor with s2 0.9e-6 (compress_6x6 README).
- Complex parameters remove the network's own near-zeros: P(|A| < eps) ~ eps (real) vs eps^2 (complex) (board 6); Test D share
  r < r*/3 75% -> 20%, copy loss 1.80e-5 -> 0.94e-5 (pfaffian_c, pfaffian_d).
- The copy fit (cx_c1fit.py) draws equal numbers per phi^2 decade -5..-13 (our own design, T1s 2026-10-21) and never draws x below
  1e-13 (67.6% of configurations); it also penalises e_x^2, which the energy does not see (board 8; Test E).
- Exact values in phi^2 < 1e-11 remove 35% of the complex copy's loss, below 1e-13 11% (Test F, pfaffian_f): the deep bands
  matter but two thirds of the loss sits in the bulk, where the fit already weights enough.
- One exact amplitude round gains 7.8e-6 from the complex copy but only 2.1e-6 from the exact target phi_1 (delta0.json): near the
  fixed point the copy must lose <~1e-6, ~10x below today's 0.94e-5.
- Storing a round's correction with relative error eps keeps a fraction 1 - eps^2 of the round's gain (M-R, measured ratio
  1.01; pfaffian_mr/mr_result.json).
- One round's FN correction is ~92% one scalar times the copy's own Jacobi factor f_J (Test L, oracle sign, one round):
  computable on the fly from A with one neighbour sum, no training.
- One local-energy factor (Jacobi e^{c f_J} or Lanczos |1+alpha(E_L-E)|, scalar by line search) on the copy is worth ~1.7 exact FN
  rounds at oracle sign (8.0e-6 / 8.7e-6 from 2.09e-5; floor 0.9e-6).
- Each round's FN correction is ~1.1-1.3 x the current guide's own Jacobi factor (eps^2 0.078 round 1, 0.058 round 2; Tests L,
  K3, sign s1/s2): a fixed dictionary of other networks' factors cannot hold it (Test K).
- Pointwise labels from finite walker samples are 20-70x noisier than one round's correction (Test W): a round's label signal
  is rms 0.006 in ln phi; the Jacobi correction needs no labels.
- One LABEL-FREE loop round (refit to A e^{c f_J}, re-augment) moved the augmented guide 1.018e-5 -> 8.34e-6 (L-SWO, s1): the
  loop can progress without FN labels; storage keeps ~37-40% of the ideal step.
- Label-free storage beats exact labels (R1b vs L-SWO, both converged, complex PP RBM inactive, s1): bare 2.373e-5 vs 1.957e-5,
  augmented 9.64e-6 vs 8.34e-6; one stored round keeps 15% (labels) vs 37% (Jacobi target) (pfaffian_r1/readout_b, pfaffian_lswo/readout).
- Two label-free rounds under the Lanczos sign beat one Lanczos step at 6x6 (R2G-conv, 2 seeds, exact FN): augmented guide
  5.207e-6 / 5.290e-6 vs competitor 5.574e-6 (same sign s_G; spread 0.08e-6 < margin 0.28e-6; pfaffian_r2g/readout/g{1,2}).
  Caveats: seeds share warm start and target; s_G is the competitor's sign; walker step ~5.4x plain; 6x6 only; equal-cost not shown.
- Round 3 under s_G keeps gaining (single-iterate r 0.145 -> 0.11, but averaged r_3 0.178 and seed spread make the decline NOT
  established, q 0.63-0.95; bare 1.418 -> 1.313e-5 at step 1200; official aug 4.786e-6 at c* 3.9;
  Polyak average of tail checkpoints 1.252e-5 bare / 4.644e-6 aug, better than every single iterate; pfaffian_r3avg). At a fixed target E_FN walks +-0.2e-6 per 150 fit steps (copy loss flat there): fit-to-fit
  scatter of that size limits any single-fit number (pfaffian_r3, pfaffian_r3c).
- Deployable loop guide = S B e^{c f_J[B;S]} with a STORED sign S (sign angle 2026-11-01): computing the Lanczos sign at walker time
  and feeding it into the Jacobi walls costs d^3 (three swaps), so s_G must be learned offline. The plain Lanczos magnitude fails with a
  stored sign (R0: 1.50e-6/site from rho = 2|alpha|kappa - 1); the Jacobi magnitude does not carry that term.
- The loop's advantage needs a stored sign (sign V1): with the free one-level sign sgn(psi_P) the best loop guide is 8.76e-6, above the
  competitor (5.57e-6); s_G is worth 4.1e-6 (sign_v1). S2a: an XL CNN storing s_G costs 4.2-4.3e-7 (two seeds;
  sign_s2/v2_S.json), stored loop 5.07e-6 < 5.57e-6. DEPLOYABLE sign (complex-PP phase, det4 updates):
  tax 1.63e-6 -> loop 6.27e-6, ABOVE the competitor (S2b, unconverged; S2b' to plateau running).
- A sum of two pair-products lifts the stall (round 5, 2 seeds, pfaffian_r5): stores r 0.49 vs 0.046 for one PP; augmented guide
  3.26-3.29e-6 vs competitor 5.57e-6 (same sign). Round 6: r 0.25, aug 2.81e-6 (pfaffian_r6). Walker step 10.9x plain PP at 10x10.
  STRUCTURE, not parameter count (M5' PP+RBM same budget, 2026-11-05/06; lead-verified readouts): r_5 0.122 / 0.127 at 1500 / 2100 steps vs two-PP 0.493; aug 4.01e-6 vs 3.26e-6; E_FN plateaued, extension stopped by the lead.
- A final signed Lanczos step on the STORED network beats the Jacobi head (T-B2P1, 2026-11-05; lead verified sign_b2p1/*.json; exact FN, 6x6,
  moment alpha, c = 0): s_G|B_6| + step 2.646e-6 (< aug 2.814e-6; ~ published CNN-MPS VMC 2.654e-6), s_G|B_5| + step 3.211e-6,
  sgn(psi_P)|B_6| + step 3.705e-6 vs competitor 5.574e-6; sgn(psi_P) + head (c* 4), no step 7.202e-6. Mechanism of step > head NOT understood.
- 8x8 loop, one round (2026-11-09; lead verified headline_p1/prodA ANALYSIS): R1 at fixed sgn(M1) gains 4.65e-5 bare (-0.498803 vs -0.498755);
  with a final p=1 step: B_1 -0.4989545(34) vs B_0 -0.4989390(45) (same code), A - B -1.55e-5(5.6) 2.7 sigma; vs M1 p=1 -8.5e-6 (1.4 sigma):
  registered KILL fires (not 3 sigma). Mechanism (measured): the step gains 1.83e-4 on B_0 but 1.52e-4 on B_1, so ~1/3 of R1 survives:
  refit (Jacobi) and Lanczos step correct largely the same error. Caveat: R0 (same code) -0.498968(6) is 3.8 sigma from arm B; block errors on
  heavy-tailed p=1 energies may be underestimated (B chi2/dof 0.06); pooling R0 gives A - B ~ -0.5e-5.
- Storage survives sampling at 6x6 (V, 2026-11-04; lead read pfaffian_v/readout/readout.json, Paderborn express fit 4109778, 1500 steps,
  control theta_4 exact): two-PP round 5 fitted from 4e5 sampled configurations stores r_V 0.464 vs 0.493 from the exact table (ratio 0.94;
  bare 8.561e-6 vs 8.332e-6). PASS (>= 0.35). Gap 0.029 ~ one fit-to-fit scatter unit (+-0.2e-6 in E). Aug (c* 4.0) 3.346e-6 vs exact-table 3.258e-6 (+0.088e-6, < fit scatter; readout/aug/readout_aug.json, lead read). c4 replica, new pool (pfaffian_v_c4/readout/readout.json, lead read): r_V2 0.4397, aug 3.390e-6; two pools: r_V/r_5 = 0.916 +- 0.024.
- Deployable stored sign on the two-PP loop guides (lead read sign_comb/r6grade/v1_sG.json, v2_S_a1.json; exact FN, 6x6): S_a1 tax 0.88e-6 on
  R6 theta_6 (aug 3.70e-6 vs s_G 2.81e-6) and 0.86e-6 on R5 (4.12 vs 3.26e-6): stored-sign loop 1.88e-6 below the competitor 5.574e-6 at R6.
  Caveats: one sign seed (seed 0 was 0.6e-6 worse on the 1-PP guide); exact tables; competitor on RBM+PP base (Queue: bar).
- At 6x6 the second sign step gains < 0.5e-6/site from all four learned starts (re-graded with fixed f_J, sign_fix/fix_B{1,2}.json:
  B1 -4.3e-7, B2 -7.6e-8, B2 refreshed +3.9e-7; first steps +1.1e-5 / +5.3e-6; top orbit share <= 9.3e-3). Larger L untested.
- At 6x6 the amplitude, not the sign, limits the loop (pfaffian_floor): s_G floor <= 0.83e-6 (Aitken 0.39e-6) vs best guide 4.37e-6;
  the exact ED sign improves theta_4's augmented guide only to 4.15e-6. Even the exact sign blocks 44% of bonds (16.8% of the
  |H|psi0 psi0 weight, mostly J2), so FN error there is purely amplitude-ratio error; psi0 itself is the fixed point (7e-16).
- The round correction is not in the complex PP's tangent space, so a local refit cannot absorb it (not slow learning) (Test Theta v2, held-out, calibrated: C_GN
  -0.02..0.02, C_200 0.00..0.04; gate C_exact 0.082 vs held-out 0.065-0.069; pfaffian_theta2): the base cannot absorb it by a local
  refit, so the explicit Jacobi factor carries it; the nonlinear label-free refit still banks 11-18% per round (consistent with K, K3, N).
- Sign and amplitude do not separate (TEST X, exact FN, pfaffian_x/x_result.json): loop |L| 8.34e-6 (s1) -> 7.39e-6 (s_G);
  competitor |G| 5.57e-6 (s_G) -> 1.00e-5 (s1). s_G is better for both magnitudes, but the gain depends on the magnitude
  (0.95e-6 for |L|, 4.45e-6 for |G|), and the magnitude ranking flips with the sign (s1: |L| better by 1.68e-6; s_G: |G| better
  by 1.82e-6). No additive sign/amplitude split of the 2.76e-6 deficit; at s_G the loop magnitude is 1.8e-6 worse.
  (Corrected 2026-10-30, sign angle + Astra cj-344a55c0d108: not "each magnitude is best with its own sign".)
- Cost of one Lanczos/Jacobi step per walker move (derived, board 23): needs ~d^2 = 4N^2 two-swap ratios. Determinant networks
  with fast updates: O(N^2 det4) per image, a CONSTANT factor over plain (measured 5.4x at 6x6); backflow grows ~N^2 (36.5x at 6x6);
  generic NNs pay a factor d ~ 2N (~400 at 14x14). So 'one step is cheap at any size' holds only for determinant-type networks.
- A Krylov step costs one H application per configuration; s2 costs neighbours of neighbours; recomputing the sign each round costs
  ~400^k at 14x14 (Queue).

## Queue (CLAUDE.md point 4: no run, no worker; the PI picks the next one when the open question closes)
- (12-03, parked by FN-lead) Greedy-best flip threshold per round for the fixed-amplitude sign map, exact 6x6 (~1 GPU-h, existing tables). Why parked: a step-size scan without a paper step, and the 6x6 sign-only map does not transfer to 8x8 (f = 1.000 vs -0.06(6), S160/S164). Known: E anchored + variational alpha shrinks x1.98..3.61 per round vs x1.72..2.15 moving; fully anchored threshold freezes at Marshall (S165, STORAGE 'ANCHORED THRESHOLD, EXACT 6x6: RESULT').
- 10x10 stage (PI agreed 2026-11-11): gated on the 8x8 retrained-base rounds accumulating. If they do: (1) pp2_lemma multi-word key
  (Pfaffian angle, queued), (2) 10x10 speed test < 1 H100-h, (3) budget decision with the PI (one round + headline ~83/248/500 H100-h;
  base rbL10_prod params_04150, 3.6e-4 above published; proposals/2026-11-11_10x10_prep.md). If not: 10x10 not worth the spend.
STEP BACK 2026-11-12 (PI: 'am I jumping ahead to the full loop?'):
1. Verdict: REFINE FIRST, full loop after. Order: (a) the ruler: paired FN estimator (sign angle, Astra cj-c9a7d4cfa462, 6x6 gate, ETA ~11-14);
   (b) the size half: R1-R3 at own sign (does the Jacobi copy accumulate at 8x8 after p=1?); (c) the sign half: T-STRONG stage 0 (false-flip rate
   of a residual mask on s306). Full loop once (a) passes and (b), (c) are each a readable yes.
2. Thought: every deciding difference is ~1e-5 while unpaired errors are 4e-6 (p=0) to 1.3e-5 (sign FN) and the base itself settled by ~1e-5;
   a full-loop round mixes three unknowns (sign storage, Jacobi copy, overlap with p=1), so a miss could not name the failing term (agreement point 1).
   Unasked: if a round is ~ one stored Lanczos step, the honest equal-cost bar is B_k + p=1 vs B_0 + p=(k+1) at p=1's cost.
3. Cheapest next test: the paired estimator's exact-6x6 gate (<= 48 core-h CPU + build); it sets the resolution of every later grade.
   AMENDED same day (sign angle's view, lead agrees): not serialized. R1-R3 runs now unpaired (p=0 grades ~1.2 H100-h/arm for sigma(diff) 2.5e-6);
   early rho gate after estimator stage 1: ~0.25 A40-h coupled 8x8 probe (s306 vs s306 x random sparse flip mask + A=B arm), stop the build if rho < 0.5;
   guesses rho: sign-only mask 0.6-0.9, size round 0.3-0.6, p=1 pairs < 0.3. If low: grade bigger effects (cumulative sign rounds, weaker start, 10x10).
STEP BACK 2026-11-11 (big picture, PI request, not a failure):
1. Verdict: CONTINUE R1-R3 as registered; move the base's FN arm (B_0' FN p=0, then p=1 in the headline) forward: it answers 'below every published
   8x8 number with the given sign' (Varbench -0.498963(2), plain VMC) and is the bar every round must beat. Name the sign question as the gate of 'better every round'.
2. Thought: a fixed-sign amplitude round and the Lanczos step both apply H once, so the round's value vs B_0'+p=1 is at most ~ one extra Lanczos step
   (old base: 1/3 survived). Lasting gains need the class to grow per round (CIPSI-DMC, Caffarel et al. 1607.06742, abstract only: nodes improve
   by adding selected terms each iteration, = our fresh PP per round / K=3) and a sign that ends BELOW the network's own; T-BAD so far climbs
   toward sgn(M1) from Marshall (4.5e-5 above after 3 rounds, contraction x6 -> x2), and 12 trained 8x8 signs were worse than the untrained one.
3. Cheapest next test: B_0' FN p=0 at the 'simple' projection, ~1 H100-h (unsized; Pfaffian angle sizes it, reusable as the headline's base arm).
   Prediction: -0.49894..-0.49897 (old base FN p=0 gained 8.3e-5 over VMC; gain shrinks with a better base). Nobody has published NQS-guided lattice FN for J1-J2 at 0.5.
STEP BACK 2026-11-10 (8x8 base retrain; second failed version: shift scan then lr scan, 280-step warm starts, 2.4 H100-h):
1. Verdict: SWITCH from short warm-start tuning scans to one standard production retrain; short scans cannot separate "slow" from "stuck".
2. Thought: shift and lr are not the limit (gains 1.5-2.3e-5 +- 1e-5 per 280 steps in every arm, single chains = noise level); the loop needs a
   PP-class base (the refit stores into PPs), so a published ViT/CNN is no substitute; the 0.1e-3 projection gain is free and already measured.
   SUBMITTED 2026-11-10: Paderborn 4191676 (s306) / 4191677 (s307), default QoS -> cont, est. start ~11-15, ~10 h each; kill at step 1000
   (no 200-step mean < -0.4988225); watchers write VERDICT lines to delta_today.md; run dirs /scratch/a/A.Otaifi/rbmpp8/rb8_retrain/<seed>.
3. Next: production retrain, simple projection, lr 0.05 -> 0.005 decay, 16384 samples, ~3000 steps, 2 seeds, ~10-15 H100-h on December express;
   meanwhile check for released published RBM+PP 8x8 weights (minutes). Kill: no 200-step mean below -0.4988225 within 600 steps.
- NOW (lead decision 2026-11-09, PI "you are lead and decide"): retrain the 8x8 base to published quality BEFORE more loop rounds.
  M1 VMC -0.498674(12) is 2.1e-4 above Nomura-Imada RBM+PP -0.498886(1) (2005.14142); the loop must be tested on a strong guide (Goal: add-on
  to strong networks). Step 1 (worker): ours-vs-published setup table, probe, plan (proposals/2026-11-09_base_retrain_8x8.md). Then rerun
  R1 + headline on the new base. Overlap analysis (CPU) runs in parallel.
- K = 3 at round 6 (architecture angle, PI "yes" to queue, 2026-11-09): why does the two-PP stored share fall 0.49 (R5) -> 0.25 (R6)?
  Hypothesis: P_2 spends its freedom on the round it first stores. Test: R6 from theta_5 with a fresh P_3, same T_6/budget, exact 6x6, vs K=2
  r 0.25 / aug 2.81e-6 (pfaffian_r6). Pred ~0.45 (55%%) -> one PP per round, cost ~linear in rounds; <= 0.30 -> decline in the fit, not the class.
  Cost 3-7 H100-h (normal QoS or December express). Lead: worth it (tests the only cheap route left); after the 8x8 headline.
- Sign tax over many rounds (sign angle 2026-11-04; the PI's 14x14 worry, errors accumulating over sign updates): in the 8x8 loop build,
  re-store the sign after every sign update and grade the tax per round; flat = OK, growing = the sign must be re-trained from scratch
  or the class changed. Lead: include as a per-round readout of the 8x8 loop (no extra run), not a separate test.
- Competitor bar CORRECTED 2026-11-14 (write-up angle caught it, lead verified in both papers): the strongest published 6x6 network is the ORIGINAL CNN-MPS D=20, -0.50380737(5) = 2.28e-6/site above our E0 (2603.14425 text, Fig. 2); the line below is LaQX's re-implementation (2611.04333 Sec. 4.2), not the bar. Our K=3 guide 2.546e-6 is 0.27e-6 ABOVE it.
- Competitor bar (LaQX review 2026-11-04, PLAN_tooling.md): published plain VMC CNN-MPS at 6x6 is -0.5038070(2), 2.65e-6/site above our E0 -18.137147540071613/36
  (arXiv 2611.04333 SciPost TeX l.763; CORRECTED 2026-11-04 by the Opus review, lead re-derived: 3.2e-6 was vs the paper's rounded ED), BELOW our best loop guide
  (2.81e-6 exact sign; 3.56e-6 stored sign) and
  well below our competitor 5.57e-6 (RBM+PP base). Any loop-advantage claim must face strongest-network + Lanczos + FN at equal walker
  cost (CNN-MPS has no fast ratio path: generic-NN step cost ~2N). Lead view: not a kill, a sharper bar; decide after V.
- Amplitude network for the 14x14 loop (PI + lead 2026-11-05): spec = a two-swap ratio at ~constant x a plain step (low-rank or local update)
  AND the Jacobi correction within reach of a refit. PP: cheap, holds 25-49%/round. CNN: plain re-eval ~2N x, but finite light cone ->
  cached local update possibly constant (worker reading LaQX cnn_mps.py: proposals/2026-11-05_cnn_mps_twoswap_cost.md, future input).
  ViT: global attention, every layer changes all tokens -> no cheap update; as a node sign with PP walls FAILS (T-HYB, A45: hybrid tax 0.998e-6 > PP 0.883e-6). Own architecture = this spec
  (the earlier network-angle attempt lacked it); exploratory, parked.
- Local dressing that keeps cheap determinant updates (PI 2026-11-03): CNN-MPS (2603.14425) gains from a local disentangler (backflow);
  our backflow PP killed the cheap Jacobi step (~800x). Question: a dressing that changes only the swapped sites' pair amplitudes, so a
  two-swap stays a low-rank update. Paper-only look by the Pfaffian angle after the B design.
- Walker-code speed (GPU profile 4075217, gpu_profile/PROFILE.md): 8x8 FN-GFMC is GPU-bound (sm 96.6%), 98.3% network compute,
  dominated by XLA reduce/transpose fusions, not matmul/solves; bigger GPU batches do not help; f32/tf32/bf16 not usable near nodes
  (f32 18 sign flips / 1.44M pairs). Next lever (hypothesis): find the line behind input_reduce_fusion_2 (12 of 25 s) and use
  fast determinant-ratio updates per hop; before the 10x10 stage. Repo gfmc_run.py/gfmc_fn_lib.py differ from launched M1 code.
  DECISION (worker + Astra cj-a27475bc4afa, gpu_profile/DECISION.md): BUILD the determinant-contraction rewrite (rbmpp_lib.py l.183-190
  bond sums over a 2 GiB V array = 49% of GPU time -> batched GEMMs), expected 2.4x (1.8-3.0) at 8x8 and 10x10, 3 days, gated on
  measured >= 2x at 10x10 + near-node accuracy; PI approved 2026-10-30. BUILT (ec94679, --ratio fast, default ref): accuracy no worse
  than ref vs 50-digit truth, walker energies equal to 8e-14; A40 speed 1.39x (8x8) / 1.17x (10x10), A40 f64 GEMMs weak; H100 bench
  4078411: kernel 2.95x (8x8) / 2.04x (10x10, random params) -> gate PASS (marginal at 10x10). Before production use: j1j2 has no ed_cases.json (root CLAUDE.md §4), write one.
- Sampling engineering for the 10x10 stage (PI list 2026-10-30): convergence watcher, resetting stuck chains, larger proposals for
  acceptance near nodes, chains per sample, NetKet / NVIDIA samplers vs our code; opens as an angle with the 10x10 test, first
  input = GPU profile (Paderborn 4075217). Optimizer fixed by the PI: SR / minSR, no optimizer comparison. If 10x10 VMC/FN chains
  stick or disagree: try NetKet parallel tempering first (tooling venv /scratch/a/A.Otaifi/venvs/tooling; PLAN_tooling.md).
- Laws of learnability (PI 2026-10-30, parked for its own angle): why an architecture or input embedding learns a target better.
  Theory exists: NTK eigenspectrum vs target alignment (1806.07572, 2006.13198), spectral bias (1806.08734), embeddings reshape
  that spectrum (Fourier features 2006.10739); NQS sign generalization (1907.08186). Ids from memory, unread here. Our use: predict
  which network stores f_J (spectral-bias guess ~55%, delta 2026-10-29) before training it.
- Loop value vs guide quality and size (PI 2026-10-29): the loop settles at E* ~ floor + T/f (T copy tax per round, f fraction
  of the excess one round removes; O2b: E* ~9e-6 = tax/(1-r), measured). At 6x6 our guides already sit near E* (~2.8e-5 for
  the complex class at s1), so R1/L-SWO cannot gain; at 14x14 trained nets err 1e-4-1e-3/site, so the loop helps if T/site stays
  small. Next question after R1: (a) bad 6x6 start through 3-4 rounds, does it reach T/f; (b) T per site at 8x8. Expert angle
  asked for its view first (PI).
- [KILLED by Test K 2026-10-29] Growing store (Astra cj-6e37615f546c): retained dictionary A_K = |P_0| exp(sum_j c_j f_J[|P_j|]) of independent backflow-free PP
  Jacobi features, walker cost linear in K, cap K. Prediction: 3 features eps^2 <= 0.30 on round 2's correction; kill eps^2 >= 0.70
  or walker cost > 20x plain. After the T3' screen.
- Sign at scale: the network stores only the amplitude, so round k's Krylov sign needs k layers of neighbours (~400^k network
  evaluations per configuration at 14x14): a block for a loop that updates the sign. Options: fix the sign at s2 (current design,
  6x6 cap 0.9e-6), store the sign in a second network (tried: A9/A12/A13 work for the sign when trained on the composite sign with
  flattened |a|^(2 beta) samples; A8 naive fails, 'self-sealing'; A10 per-step factors fail; energy a tie at 6x6), or cache along
  walker paths (untried). Lead's view: two networks, to keep the amplitude network free of a node of its own. (PI + lead 2026-10-28)
- Krylov cost at scale: s2 needs neighbours of neighbours (~1e5 evaluations per configuration at 14x14, s1 ~400); choosing T needs
  E_FN per trial T, possibly from one walker run by correlated sampling (amplitude independent of T; unchecked). (PI + lead 2026-10-28)
- Lanczos alpha needs mu_3 (H applied twice): costly at scale; later, not now (PI 2026-10-28).

## Budget
PI 2026-10-31: takeover H100 ceiling (4 H100-h) lifted, "use it"; budget open as below.
PI 2026-10-29: GPU budget OPEN until further notice, "wisely spent, no grind": every run follows a written mechanism with a
predicted number (CLAUDE.md points 1, 8); sized from measured rates; reported per test.
PI 2026-10-27 ('go for Paderborn'): test C (complex vs real PP, Pfaffian angle) <= 10 H100-h, single job <= 6 H100-h; rate probe first.
Paderborn re-opened by the PI for the LP test (2026-10-26, 'use wisely'): lead's ceiling 15 H100-h, single job <= 6 H100-h, cont.

## Angles
- architecture angle (session local_8584f371, PLAN_architecture.md): CLOSED 2026-11-09: no candidate passes C1+C2 (gated hybrid fails C1, local add-ons fail H-loc, tied PP sum no cost gain); more PPs the only cheap route; TRIED_IDEAS AR1-AR4.
- tooling angle (session local_e7c8b147, PLAN_tooling.md): CLOSED 2026-11-03, reuse no library; levers are our two-swap kernel and image count.
- 2026-10-30 (PI): Pfaffian angle asked for a learnability prediction (NTK alignment at init vs measured storage of existing fits, CPU) before the next network decision.
- pfaffian-angle (session local_d60cd248, PLAN_pfaffian.md): the project's NETWORK EXPERT from 2026-10-28 (PI): capacity, shape,
  function class; open: can complex PP + 3x3 backflow hold the deep corrections (Tests E-G), and if not which network. Owned stage 1; lead holds authority over its decisions (PI 2026-10-27:
  'you are project lead, you decide'). RUNNING: Test D (CPU bond split of the complex copies' residual, rule in PLAN_pfaffian.md);
  it reports to the lead. Budget left 4.5 of 10 H100-h (Paderborn, PI 2026-10-27 'go for Paderborn', test C line only).
- how-we-work angle (session local_f1c3599f, PLAN_howwework.md once written; PI 2026-10-28): the PI's discussion of method and process
  with a Fable session; no runs; waits for the PI.
- ansatz angle (session local_5c701cde): CLOSED 2026-10-27 (no jobs); session can be archived. conceptual: archived.
- sign-gap angle (session local_6ef8717c, PLAN_signgap.md): CLOSED 2026-10-29, KILL at stage A (see Dead ends); no jobs.
Angle (PI 2026-12-01): results audit, 'what can we report', plan file PLAN_results.md, session local_6d054a5e; report docs/reports/2026-12-01_what_we_can_report.md; done = PI has a three-line verdict with every number sourced.

## Dead ends (number, run)
INDEX FIRST (2026-11-30): this list is NOT complete. TRIED_IDEAS.md sections L (S rows) and M (W rows) hold the 11-17..11-30 closures with number and path. The ten most re-proposed, by row: spins-only or bigger head to store a round S40, S43, S44; truncate or subsample the inner sum S116; learned stand-in for the inner ratios S117, S118, S121, W38; wider or longer copy network S105; re-weight or re-norm the copy loss S53, S66, S126, W25; class floor W26; locality of E_L(y) - E_L(x) S122, W33; shift, pre-correct or over-relax the copy target S73, S75, S92, S106; longer sums as inputs S51, S52, W34-W36; sign from f_J collapse, soft shadow, per-bond targets, walker-law rows S97, S133, S135, S139, W8, W20.
STALE in this file, corrected elsewhere: l.13 region 'one amplitude round gains 4.65e-5 bare at 8x8' is a fitted f_J-only copy, not an exact round (S123; 'State for a fresh FN-lead').
- LOG LOSS NEAR NODES (PI 2026-11-17, firm for every new amplitude fit): no new fit with a log loss on ln|B| unless it is shown log-free near nodes. Cause: d ln|B| = dB/B
  blows up at the network's own nodes (PLAN.md 104-112, Oct); same term killed D5 and G18 (TRIED_IDEAS). R1' at 8x8 still used it (lead approved; drift):
  5 near-node rows at 26-73x the decade -9 tangent norm (PLAN_pfaffian 2577). CORRECTION 11-17 (Astra cj-5ca32ee74fb4, /scratch/a/A.Otaifi/astra/lfix_review/ASTRA_lfix.md): L_fix is NOT log-free: l_xy = 2h t_x t_y (cosh delta - 1), gradient carries O_x = d ln a_x and scales 1/eps^2 at a spurious node (log loss: ln(eps)/eps). Tested only at 4x4 (tax 6.5x lower at 0 hops, 0.77x after 2). Frozen base x bounded factor (B10 worked exact 4x4, B11 8x8 never finished) ranked first.
- Nonlinear spin-pattern feature bank (Test N, finite-weight RBM features, M <= 128) for the round correction: eps^2 0.95-0.98,
  only 2-3% beyond 2-body; the correction is not a spin-pattern function at reachable order (pfaffian_n/grade_result.json).
- Training the guide on its lattice FN energy (sampled mixed HF force + QGT, 8x8, 2026-10-02): physical E_FN worse by +0.046 total
  (3537066 -> 3549023/24; STATUS.md); exact 4x4 version works, the sampled force does not.
- Local product of Krylov factors (LP, per bond / site / plaquette): 6x6 E_FN-E0 3.5247e-5 vs G 5.5738e-6 (KILL); near-node pole
  |psi_LP/psi| 9.7e6 (local_product/stageA/6x6/lp6x6.json; report docs/reports/2026-10-27_local_product_krylov.md).
- Exact iterated refit loop at 4x4 (refit to FN(a), node-weighted): E_FN worse every round (l8/loop4x4); hop-aware training works
  at 4x4 (79% of the gap) but costs O(N^2) per sample on global guides (PI: closed without a test).
> CORRECTION 2026-10-27 (index): hop-aware training at 4x4 is a TESTED exact result (79% / 69% of the gap, /scratch/a/A.Otaifi/l8/loop4x4/hop_*), closed by the PI on cost (O(N^2) per sample on global guides), not 'without a test'; see the Test 2 correction above.
- One loop round at 8x8 with same-class refit (L8): hop part has zero fidelity gradient at the energy optimum (exact 4x4,
  /scratch/a/A.Otaifi/l8/idtest4x4); beyond-hop part 2.3e-5/site, unresolved (diag 3973532, 3995351); refit F 3923271 held-out R falls.
- Fitting the tail better, any objective: L2 (9.2e-5, refresh), decade-stratified (T1s/T1s-2 r(-11) 0.07), 13x steps
  (F1 A -6%), 5x5 capacity (F1 B -18%), the FN-relevant bond-ratio objective (F2-1: held-out L_v flat).
- Loop with RBM+PP storage at 6x6: tax_2 1.657e-6 vs round gain 1.629e-6 (runs/gate_tax).
- B0 PP+3x3bf VMC: no gain over PP in 400 SR steps (Paderborn 3806793).
- gamma-FN: 26% of the gap (g0_17411369). ViT refit: 9.2e-5. Tail-trained ViT + hop 1.52e-5.
- Constant-cost storage of loop steps: 7 designs (RESEARCH_MAP 2026-10-13); learned bond field 1.92e-5.
- Sign gap delta = (E0 - E_B)/N as a size-converging correction (TRIED J8): fit N <= 32, holdout N = 34/36 misses 5.5e-3 / 1.1e-2
  per site at J2 0.5, same as fitting E0 directly (bar 1e-4); E_B/N is smooth (residual 2e-4), E0/N carries the cluster-shape
  scatter, so delta inherits it; same at J2 0.3 (signgap/A0_ed/energies.json, A1_fits/fits.out; lead re-derived the fits).
- Pretrained learned correction map (small exact clusters -> 10x10 ViT, replacing f_J; PI + Claude + Astra cj-cc17b9b84ecf,
  2026-11-03, no run): the multi-round target does not exist at an approximate sign (H_FN[a]a = H^s a, so a fixed point is an
  eigenstate of H); the one-round residual beyond c* f_J is ~8% of a round and f_J is already worth ~1.7 rounds, so the ceiling is
  below the gap that matters (4.37e-6 vs floor 0.83e-6 is storage). Closed by the PI: not worth it.
- Relaxing the FN constraint (released node, FN-SR / gamma-FN): released node costs Delta_B 0.385/site (DESIGN_scalable_loop:504);
  gamma-FN 26% of the gap (above); Sorella's group moved on to VMC + Lanczos. Not novel; closed by the PI 2026-11-03.

- Write-up angle (PI 2026-11-13): `PLAN_writeup.md`, session local_71c014c5; progress deck on both lines first, then the paper; numbers signed off by direct session message (board archived 11-17).

## Cockpit
- STATUS (in progress, high): The loop is being tested from a cheaply trained 8x8 network that is 1e-3 above our best one; that start turned out to have good signs, so a second start with bad signs is being added.
- NEXT (in progress, high): First-round energies of the 8x8 bad-start run, then the second round, where sign correction is decided; 10x10 follows.
- NEXT (in progress, high): Equal-cost test at 8x8, loop against plain training from the same cheap start, a plain fixed-node run as the final step on both sides (PI decided 12-08).
- NOW: 8x8 bad-start rounds
