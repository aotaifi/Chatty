# Map of every recorded cause and remedy for the copy losing the Lanczos step

Built 2026-12-08 17:32 by a read-only worker (Opus) for the FN-lead, from TRIED_IDEAS.md, STORAGE_PROBLEM.md,
docs/theory/2026-11-26_resting_energy.md and PLAN.md. Numbers were NOT re-opened against their sources by the lead:
verify a row at its pointer before it reaches a decision. Read this before saying anything about the copy to the PI.

Map of every recorded cause and remedy for the copy losing the Lanczos step, from TRIED_IDEAS.md (T), STORAGE_PROBLEM.md (SP), docs/theory/2026-11-26_resting_energy.md (RE) and PLAN.md (PL); paths are under /project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/.

How it was built: seven parallel readers each read one line range in full, and I read T section M, the contradictions and PLAN's two sections myself. I did not re-open every row against its source, so verify any number before it reaches a decision.

Codes used in the tables:
- Kind: tr = trained network; ex = existing exact tables or data, no training; fit = cheap CPU fit (cubic, kNN or linear), no network; pa = paper; toy = small toy model.
- Terms: q = kept share per round; L = copy loss in 1e-6/site; N = FN grade in 1e-6/site at 6x6.
- In the S rows, S_n sits at T:(373+n) for n ≤ 154; later S rows are at T:524-545.

## G1 Which configurations the fit is trained on
| row | tested | size | kind | deciding number | verdict | pointer |
|---|---|---|---|---|---|---|
| S1 | is the copy loss psi^2-weighted? | 6x6 code | pa | equal draws per decade -5..-13 | REFUTED for our code | T:374, SP:515 |
| PL Test F | exact values in deep bands | 6x6 | ex | phi^2<1e-11 removes 35% of loss; 2/3 in bulk; fit never draws <1e-13 (67.6% of configs) | measured | PL:223-226 |
| B24, B29 | re-anchor to the tail; decade-stratified fit | 6x6 | tr | tail a^2<1e-9 holds gain; no arm <1e-5 | FAIL / inconclusive | T:102, T:107 |
| S4 | T-flat walker flattening | 4x4 | tr | crashed, table space | VOID | T:377 |
| S23 | add-on target structure | 6x6 | ex | 20% of orbits carry 1.9e-5 weight, 32% of variance | measurement | T:396 |
| S31 | 8x8 rows from \|B\|^2 + violating partners | 6x6 data → 8x8 | ex | (c) 7.6e7 rows for 10% (fails 1e5 line) | BETWEEN, (c) open | T:404, SP:568-605 |
| S41, S74 | loss spent on dips? gradient on rare rows? | 6x6 | ex | dips 22% of loss; gradient in bulk (97% of w) | both REFUTED | T:414, T:447 |
| S61 | copy-measure p_mix reweighting | 6x6 | fit | W5f 16.8 / 4.02 | FAIL, dropped | T:434, SP:1200-1225 |
| P26 | fit from 4e5 sampled rows vs exact table | 6x6 | tr | r_V 0.464 vs 0.493 (0.94) | PASS | T:347, PL:268 |
| S134-S135, S145 | sign copy: training-row law, walker+flip rows, walker vs Born | 6x6 / 8x8 | tr | held-out AUC 0.32-0.33; 8x8 had 130 flip roots | KILL | T:507-508, T:518 |
| RE 22, 23, 27, 29 | blurred measure; near-zero rows; 8x8 gain tail; draw rows from ((H-E)psi)^2 | 8x8 | pa / ex | 27: 58% of gain on 0.75% of rows; 29: Born ESS ≤0.7% | 23's 65% conjecture REFUTED by 27; 29 AMENDED "not new" | RE:1101-1224, RE:1246-1266 |
- SETTLED: at 6x6 the training-row law is not the limiting term. A sampled pool reproduces the exact table (P26), and the error and gradient sit in the bulk (S74, Test F). This holds for exact or decade-balanced pools, a fixed sign and a z-input copy.
- OPEN: "The 8x8 sampling claim stays open on (c)" (SP:605). RE first amendment: 8x8 pools are not purely Born; "tempered-row coverage of large-|d| rows is the count asked with item 27".
- NEVER RUN: W8 (walker rows at 8x8), W7 (T-flat in parameter space), W50 (shell-only flattening; zero-variance control variates), F1 (tail-steered walkers, T:185), W19, RE item 22 band fit (RE:1191).

## G2 Loss form
| row | tested | size | kind | deciding number | verdict | pointer |
|---|---|---|---|---|---|---|
| B13, B30, D7/B27 | edge loss; violated-bond objective; clipped Lanczos target | 4x4 / 6x6 | tr | 66% vs 46%; F2 does not generalise; retention 0.84→0.09 | PARTIAL / FAIL | T:91, T:108, T:105, T:152 |
| S2, S3, W5 | L_fix pair loss vs log | 4x4 | tr | tax_2 B/A 0.77; L_fix gradient ~1/eps^2 at a spurious node | BETWEEN; not log-free; 6x6 not submitted | T:375-376, T:554 |
| S8-S13, S24 | Jacobi labels, (a2) loss, B10 frozen-H_FN Rayleigh | toy / 6x6 | toy / tr | c≈4 gives a period-2 cycle; toy 31/40; 6x6 M_req 5.24e9 | (a2) REFUTED; B10 not trainable sampled | T:381-386, T:397 |
| S25 | why the 8x8 R1' log fit failed | 8x8 | ex | corr(ln kappa, ln\|grad ln B\|) = -0.93; cancellation of 256 images | CONFIRMED | T:398, SP:353-403 |
| S30 | plain vs relative square vs log near a cancelling row | — | pa | — | OPEN | T:403 |
| P34-P37 | asinh; saturating variable; linear-Jd bound; per-config trust region | 8x8 | pa / probe | bond f 0.046/0.061; f -0.021; kill test failed; 4/60 steps accepted | weak / rejected / fail / stall | T:365-368 |
| S35, S72 | first-order FN bound as the loss | 6x6 | ex | bound 4.3x loose; frozen-v bound 8-60x loose | keep squared loss; not usable | T:408, T:445 |
| S49, S53 | additive target; L_rel refit of the base | 4x4 / 6x6 | ex | spec P still has a moving 1/T; copy too small 1.8% / 10.9% | REFUTED as the lever | T:422, T:426, SP:1060-1105 |
| S66 | D-norm (bond-difference) loss | 6x6 | tr | eps_6 0.256 / 0.271 vs 0.296 | BETWEEN; "bulk bond error does not set N" | T:439 |
| S71 vs S106 | line test: is the copy's cost first order? | 6x6 | ex | f(-0.5) = -0.0598 (s2 copy) vs a/L 0.35 (S_R1 copy) | both stand (different copies) | T:444, T:479 |
| S73, S75, S80-S81 | shifted / pre-corrected targets; descent from the exact table | 6x6 | ex / tr | pre-corrected projection 0.88; floored step N 0.8164 vs T6 1.2937 | target shifting CLOSED (88% outside class reach) | T:446-454 |
| S19 | M-R law tax/gain = eps^2 | 6x6 | ex | ratios 4.7, 18.1, 7.4 | REFUTED as an identity | T:392 |
| RE 12-07 | copy-loss law after review | 4x4 / toy | pa | L/G ~ eta^2 = Q[e]/G, not eps^2 | corrected | RE:885-893, SP:3907 |
| S126, W25, W26 | fit in the energy's norm (K); class floor | toy / 6x6 | pa | K worse in 8/64 toys | REFUTED as a predictor; floor test WITHDRAWN | T:499, SP:2985-3032 |
| S157, S167 | lap-2 signed loss; D_kept - D_viol | 6x6 | tr / ex | planted fit fails both tests (node wall); 0.655 vs measured 0.474 | loss law holds, fit does not; PASS within 30% | T:534, T:544 |
- SETTLED: at 6x6 the loss form is not the limiting term for z-input copies. Shifted targets are closed (S75), and D-norm, L_rel, p_mix and K-norm do not move eps. At 8x8 the log loss is stiff because of cancellation among the 256 symmetry images (S25), and every non-log remedy tried there is weak or failed (P34-P37: counterfactuals and a 60-step probe, not full fits).
- OPEN: S30. RE second amendment: "no 8x8 fit of the VALUE of an added component recorded". "Loss choice for bad-start rounds: open" (RE:818). "Open, on paper: which form for the lap-2 loss" (SP:3511). Why the MSE copy errs uphill is "not derived" (SP:1412, 1424).
- NEVER RUN: W3 (arms P/C), W5, W9, W10, W13 (L_rel GPU refit), W49 (VMC control for B10), W1 (solve (I-P)r = f_J).

## G3 What information the inputs carry
| row | tested | size | kind | deciding number | verdict | pointer |
|---|---|---|---|---|---|---|
| B17, B19, B21 | one-hop inputs; spins-only tail net; frozen-base features | 6x6 | tr | 88.7% / 73.4%; spins-only 4-5%; 67% | spins-only FAIL | T:95-99 |
| S40, S43, S44 | arm H: spins-only ViT add-on on a frozen base | 6x6 | tr | retention_N 0.056 / 0.0571 | FAIL: cannot rebuild one-hop ratios | T:413-417 |
| S17, S38 | explicit formula l + c f_J (no learning) | 6x6 | ex | eps^2 0.0033, retention 0.985; one-hop 0.946 | "storage is a COST problem" | T:390, T:411 |
| S21 | sign-only node-geometry features | 6x6 | fit | r 0.849 | BETWEEN (~15% carried) | T:394 |
| S45, S46, S48 | ratnet on one-hop ratios: sum / lse / signed-linear pooling | 6x6 | tr | 0.717 / 0.844 / 0.894 | BETWEEN (round 1) | T:418-421 |
| S39, S51, S52, S55 | fixed one-hop inputs over rounds; word moments; ratnet round 2 | 6x6 | fit / tr | q_2: L1 0.32, L2 0.591, ratnet 0.563; cubic adequate on round 1 (0.949) | round 2 needs reach beyond length 2 | T:412, T:424-428 |
| S57, S58, S64 | stale / refreshed reference step as input | 6x6 | fit / tr | eps grows 0.209 → 0.373 | stalls at round 5 | T:430-431, T:437 |
| S67, S76-S79 | oracle inputs; visible gradient; where the unreachable part lives | 6x6 | tr / ex | O3 q_6 0.54; +c1 R2 0.60 | "limit is not (only) information"; error = the round's own step | T:440, T:449-452 |
| S82, S83 | exact step c1 as input; shadow step | 6x6 | tr | q_6 0.806 / 0.767; q_7 0.672 | PASS; BETWEEN | T:455-456 |
| S107-S111, S113-S114 | c2 input; nesting; carry earlier steps | 6x6 | tr / ex | L_0 0.226 → 0.094; carry q_2 0.958; carry-all N_3 0.448 vs last-only 0.593 | NESTING; memory is LONG | T:480-487 |
| S112, S116, S117 | cheap stand-ins for the inner sum | 6x6 | tr | shadow L_0 0.176; truncated 0.206-0.232; learned 0.337 vs shuffled 0.339 | BETWEEN / KILL / KILL | T:485, T:489-490 |
| S122, S148, S149 | locality of E_L(y) - E_L(x) | 6x6, 8x8 | ex | 8x8 \|alpha\| rms(far) 5.01 vs bar 0.066 | CLOSED at both sizes | T:495, T:524-525 |
| S150 | pooled moments to length 4 | 6x6 | fit | q_2 L4 0.750, L4+r1* 0.829 | BETWEEN; missing 0.17 = per-neighbour kink \|u(y)\|; ~1.7e7 evaluations at 8x8 | T:527, SP:3096-3226 |
| S152, S155 | Eb: both factors on the base, no copy | 6x6 (8x8 graded) | ex | 6x6 keeps 0.71-0.73; 8x8 Eb13 9.8(23)e-5 | 6x6 PASS at grid edge; 8x8 kill raw, unresolved trimmed | T:529, T:533, SP:3497 |
| Exp. 1 | reach-0 copy gate; 6x6 reach-0 vs reach-1 | 8x8 / 6x6 | ex / tr | linear share 0.002; held-out rms ratio 0.905 vs 0.946 | NO FIT (gate); TEST INVALID | SP:3732-3818 |
| RE 25 | round 2 needs two-hop information | 6x6 / 8x8 | records | 34% vs 1.3%; 93% at 8x8 | information limit | RE:1146-1155 |
- SETTLED: at 6x6 the copy error is mostly the round's own step evaluated at the neighbours (S79). Supplying it fixes the round (S82, S108), and carrying all earlier steps holds three rounds (S114). Each round extends reach by about one hop (S52, RE 25). Every cheap stand-in fails, and locality is closed at 6x6 and 8x8. Conditions: exact tables, fixed sign, cubic or MLP heads.
- OPEN: "The 6x6 class shape does not decide 8x8" (SP:3796). "No verdict on reach 0 vs reach 1" (SP:3817). The trained-error cost c_eff is "unmeasured at 8x8 and at a worse start" (T:494). The 8x8 tolerance is "derived, unvalidated" (SP:2865). Closing the stand-in route is "the PI's call" (SP:2808).
- NEVER RUN: W35 (contraction tables), W36 (joint tokens), W42 (reciprocal edge ratios), W37 (arm 2), W38 (stronger sigma), W40 (8x8 fixed-depth eps), W15 (width x4), W16, W27 (withdrawn).

## G4 Network class and reach
| row | tested | size | kind | deciding number | verdict | pointer |
|---|---|---|---|---|---|---|
| C8, C9, B31 | RBM+PP refit loop; capacity 3x3 vs 5x5 | 6x6 | tr | tax_2 = 1.02 x round gain; fixed point ~9e-6 | GATE SHUT; not capacity | T:129-130, T:109 |
| C12, C13 | 8x8 same-class refit; exact 4x4 iterated refit | 8x8, 4x4 | tr | hop part has zero fidelity gradient; E_FN rises every round | CLOSED | T:133-134 |
| G9, G19 | stored pre-image | 6x6 | tr | tax_2 7.40e-6 vs bar 1.657e-6 | INCONCLUSIVE (objective vs capacity) | T:206, T:216 |
| P2, P3 | complex PP, no own zeros | 6x6 | tr | tax_2 0.58x of real | PARTIAL | T:323-324 |
| P6, P11, P13, S16 | RBM residual; feature dictionary; RBM bank; RBM tangent share | 6x6 | tr / ex | tax/gain 0.95; eps^2 ≥0.97; share 0.021 (below random) | KILL | T:327, T:332, T:334, T:389 |
| P16 | Theta v2: tangent space of a single PP | 6x6 | tr | tangent holds 0-4% of the round | MISSING DIRECTION | T:337 |
| P12, P20 | label-free refit; round 4 | 6x6 | tr | 15-37% per round; q ~0.3-0.4 | stalls | T:333, T:341 |
| P22, P27, P24, P31 | second PP; parameter-matched control; round 6; fresh third PP | 6x6 | tr | r_5 0.49 vs 0.046; PP+RBM 0.122; r_6 0.25 → 0.4886 with a fresh PP | WORKS; STRUCTURE, not parameter count | T:343-348, T:362 |
| P32 | second-order directions | 6x6 | tr | shares ≤ +0.018 vs r 0.49 | KILL; mechanism NOT UNDERSTOOD | T:363 |
| P33, S143 | R1' two-PP at 8x8 | 8x8 | tr | f 0.145(19) vs 0.51-0.90 in reach; gain -1.20(23)e-5 | NOT UNDERSTOOD which term limits f | T:364, T:516, SP:3072-3087 |
| AR1-AR4 | gated hybrid; local add-on; tied PP sum; Pfaffian sums | 8x8 / 4x4 / pa | tr / pa | share 0.08-0.13 | all FAIL | T:355-358 |
| S63, S65, S85, S105 | bounded NN; width 128; planted copy; width and steps | 6x6 | tr | L 0.226 / 0.224 / 0.229; planted dN +0.009 | floor ~1.07 is representability; width and steps not the term | T:436, T:438, T:458, T:478 |
| S124, S159 | 8x8 S1 (reach-1) round-1 fit | 8x8 | tr | held-out ratio 0.125; q 1.03(25) | fit works; "no evidence of a copy loss" | T:497, T:536 |
| S168 | 8x8 round 2 from M1, same class | 8x8 | tr | held-out 0.0325 (93% of step); PSI2 -0.47417 | KILL; class rests after round 1 | T:545, SP:3798-3860 |
| B1, S1_PP | single PP (reach 0) copy; one fresh PP | 8x8 | tr | q 0.28-0.30(13); held-out -1.4% | weak | SP:3200-3210, SP:3926 |
| PL:212 | cost vs reach (stored round vs exact step) | 8x8 | measured | 1.2x the exact step's cost for ~60% of its gain | pays only if it compresses reach [70%] | PL:212, SP:3862-3869 |
- SETTLED: at 6x6 a local refit of one PP cannot absorb a round (P16, P6, P13). A second PP stores 0.49 by structure (P27), and a fresh component restores it (P31). For z-input copies, width, steps and the optimiser are not the term (S105, S85). At 8x8 the reach-1 class holds round 1 but not round 2 (S124, S168).
- OPEN: P32 "mechanism NOT UNDERSTOOD"; P33 "NOT UNDERSTOOD which term limits f"; the exact 8x8 gain of the R1' target was "never measured" (T:516). G9/G19 remain INCONCLUSIVE. "Mechanism of step > head NOT understood" (PL:262). S168: "Method or implementation: both" (SP:3855).
- NEVER RUN: W41 (grow a sum of PPs; first leg S1_PP gave -1.4%), W51 (CNN head), W30 (8x8 stage 2), the complete 8x8 loop (SP:3228), net_2 = net_1 + Delta (SP:3858), the poor-start 8x8/10x10 loop (registered, SP:3871-3931).

## G5 Optimiser
| row | tested | size | kind | deciding number | verdict | pointer |
|---|---|---|---|---|---|---|
| B6, B12, B16, C11, C15 | Adam MLE; Adam overshoot; Adam write-back; SR noise; sampled E_FN force | 8x8 / 4x4 / 6x6 | tr | +0.046 total at 8x8 (C15) | FAIL | T:84, T:90, T:94, T:132, T:136 |
| P18, P19 | E_FN walk at a fixed target; Polyak averaging | 6x6 | tr | walk ±0.2e-6 per 150 steps; averaging 1.252e-5 | averaging removes the walk | T:339-340 |
| S37, S42, S44 | minSR ridge; Adam overfit; Adam on fresh rows | 6x6 | tr | 0.0571 vs GN 0.056 | "optimiser is not the block" | T:410, T:415, T:417 |
| S70 | converge the copy fit (cosine lr) | 6x6 | tr | q_6 0.25 → 0.46 | BETWEEN (prediction 2x optimistic) | T:443 |
| S85, S105 | planted copy; 240k steps | 6x6 | tr | dN +0.009 | not the optimiser | T:458, T:478 |
| P37 | per-config trust region | 8x8 | probe | 4/60 accepted | STALL | T:368 |
- SETTLED: for 6x6 arm H and the z-only copies the optimiser is not the limit (S44, S85, S105), but converging the fit nearly doubled q_6 (S70).
- OPEN: "the lead should state one optimizer rule or order a matched test" (contradiction 14, T:312-313). S65(b) was "optimisation-limited, not a capacity verdict" (SP:1299). At 8x8 only the P37 probe exists.
- NEVER RUN: a matched SR vs Adam test; an SR control on the same class at equal H100-h (SP:3761).

## G6 The target's new near-zeros, the node, the sign
| row | tested | size | kind | deciding number | verdict | pointer |
|---|---|---|---|---|---|---|
| D5, G18 | local product / rebuild of factors | 4x4, 6x6 | tr | pole 9.7e6 | KILL (log of a vanishing amplitude) | T:150, T:215 |
| S5, S6, P1, P4 | 6x6 bond split: the copy's own spurious deep dips | 6x6 | ex | 75% from r < r*/3; e_x mean -6.2 | the copy's own dips (real PP) | T:378-379, T:322, T:325 |
| S26, S27 | spurious near-zeros at 8x8; moving sign limits the add-on | 8x8 | ex | raw f_J in [-0.78, 0.55]; K/Vs 0.71-0.98 | KILL / REFUTED; deeper dips "not excluded" | T:399-400 |
| S36, S56, S60, S68, S69, S104 | dips, \|u\| kinks, spikes, dip patch, node patch, flipped rows | 6x6 | ex | dip patch 0.286; bulk patch 0.040; flipped rows 0.4% of L | the error is in the BULK | T:409, T:429-442, T:477 |
| S53 | where a full refit's residual sits | 6x6 | ex | copy too large 30.4% / 8.4%; too small 1.8% / 10.9% | "deciding property ... place the target's near-zeros" | T:426, SP:1099-1105 |
| S160, S166 | kink vs flip; where the 8x8 flips sit | 6x6 / 8x8 | ex | \|u\| zero costs 0.00003; 8x8 u<0 holds 1.3e-4 of Born weight | 6x6 gain is the flip; 8x8 gain mostly bulk reshaping | T:537, T:543 |
| S164 | sign-only flip at 8x8 | 8x8 | tr | f = -0.055(57) | KILL; must store amplitude with the sign | T:541 |
| S156 | reach of one added term on the flips | 8x8 | ex | shares 0 | WINDOW DEGENERATE | T:532 |
| P21 | sign vs amplitude as the limit | 6x6 | ex | exact sign gains 5% | the amplitude is the bottleneck | T:342, PL:276 |
| A48, P28, S131-S139, S146, A52 | stored 8x8 sign copies | 8x8 | tr | none beats sgn(M1) | KILL / closed | T:73, T:349, T:504-519 |
- SETTLED: at 6x6 the copy error is in the bulk, not on dips, nodes or flipped rows (S68, S69, S104, Test F). A complex PP removes the network's own zeros (P2). The 8x8 stiffness is image cancellation (S25), and a sign-only loop at 8x8 gains nothing (S164).
- OPEN: RE second amendment: "the open term is placing the step's new near-zeros"; "S53's check is 6x6 only; at 8x8 the same split ... of P33's and S1_PP's residual not computed" (RE:1268-1281). "The S164 node mechanism is now a weak link, not established" (SP:3711). The KINK vs FLIP result is "not size-matched to 8x8" (T:537). Lap-2 item 1 "stays OPEN" (SP:3420).
- NEVER RUN: W48 (clip the guide's Lanczos factor), the wall tied to S, \|B\| = \|B_smooth\| w(x) (SP:441-444), W24 (local power step), W23 (arm Cr), W22 (right-sign control), W47.

## G7 Error over rounds, and what the FN grade tolerates
| row | tested | size | kind | deciding number | verdict | pointer |
|---|---|---|---|---|---|---|
| S7 | monotone descent with a perfect copy | — | pa | the loop stalls where copy error = round gain | closed on paper | T:380 |
| S18, S20 | formula rounds 2-3; certificate | 6x6 | ex | kept 98% / 96%; margin ~5% | WORKS | T:391, T:393 |
| S50, S54 | contraction model; cumulative vs per-round share | 6x6 | ex / fit | model hit round 2 to 0.4%, broke at round 4; cumulative 0.89 flat | "the deciding number is eps" | T:423, T:427, SP:1121-1182 |
| PI metric | per-round kept share | 6x6 | tr | q_4 0.58, q_5 0.49, q_6 0.25, q_7 0.16 | below the bar every round | SP:1314 |
| S103, S109, S110 | stored loop with nothing exact inside | 6x6 | tr | L_k 0.226 / 0.256 / 0.235 (flat); N_3 0.774 / 0.770 | BETWEEN | T:476, T:482-483 |
| S118, S119, S121 | tolerance curve | 6x6 | ex | eps ~2-3e-3 at chi_0, ~0.06 at a worse start; trained errors ~54x cheaper than iid | measured | T:491-494 |
| S120, S151 | exact round on a stored copy; survival through the final step | 6x6 | ex | saturates after 1-2 rounds; s_FN 0.382; moment model FAILS | BETWEEN / FAILS | T:493, T:528 |
| P29 | 8x8 round + final p=1 step | 8x8 | tr | ~1/3 survives the step | KILL fires (2.7 sigma) | T:360 |
| S125, S129, S130, RE 24 | copy-loss scaling to 8x8; resting energy; stopping point; gain vs size | pa | pa | V_w O(1-3) [55%]; gain size-independent | OPEN | T:498, T:502-503, RE:1125 |
- SETTLED: at 6x6 the absolute copy error per round is roughly constant (~0.24e-6, SP:3818; ~0.5e-6 from the old start) while the round gain shrinks, so q_k falls. Carrying all earlier steps removes most of it (S114).
- OPEN: "No exact round has been evaluated at 8x8" (SP:2889). The later stage-1 exact grades are "TAIL-DOMINATED" and not quotable (T:536). The 8x8 round-2 exact gain is "~4.7e-5 [conj]" (SP:3852). RE item 14's number is pending.
- NEVER RUN: W29-W31, W39, the complete 8x8 loop, the poor-start loop at 8x8/10x10.

## (a) The five rows closest to "the limiting cause at 8x8"
1. **S168** (T:545, SP:3798-3860). The only multi-round stored test at 8x8: the reach-1 class rests after round 1. The copy loss is ~4.0e-5 against an exact round-2 gain of ~4.7e-5 [conj].
2. **P33 / S143** (T:364, T:516). The added PP stores f 0.145 where its tangent reach allows 0.51-0.90. The records' own "NOT UNDERSTOOD", and the term the RE first amendment says to derive.
3. **S25** (T:398). 8x8 log-loss stiffness comes from cancellation among the 256 images (corr -0.93). Every non-log remedy (P34-P37) is weak or failed, but none was a full trained fit.
4. **PL:212 + RE item 25** (PL:212, RE:1146). A stored round pays only if it compresses reach; reach 1 costs 1.2x the exact step for ~60% of its gain, and round 2 needs two-hop information (93% at 8x8). This is the 8x8 face of the 6x6 nesting result (S79, S114).
5. **S53 via the RE second amendment** (RE:1268-1281). The latest record names "placing the step's new near-zeros" as the open term, but the evidence is 6x6 only.

## (b) Contradictions (latest status first)
- **Bulk vs near-zeros (both 6x6, not reconciled).** S68, S69, S104 and Test F (PL:225) put the copy error in the bulk. S53 and the RE second amendment (latest, 12-08) name placing the near-zeros as the open term. S166 says the 8x8 gain is mostly bulk reshaping. At 8x8 the too-large/too-small split is not computed.
- **M-R law (C-A).** PL:229 still states that storing with error eps keeps 1 - eps^2. S19 refutes it as an identity, and RE:885 corrects it to L/G ~ eta^2. PLAN's "What we understand" is stale here.
- **8x8 "4.65e-5 bare" (C-C).** PL:263 still quotes it as a round gain; S123 / SP:2889 say it is a fitted f_J-only copy and that no exact 8x8 round existed then.
- **Verdict on copying (C-B).** "Capacity-limited at 6x6" is WITHDRAWN at SP:288 and restated at SP:316.
- **Line test (C-E).** S71 says the exact round is not a local minimum (s2 copy); S106 says T_1 sits near the minimum (S_R1 copy). Different copies; both stand.
- **Optimiser.** S44, S85 and S105 say it is not the block; S70 (convergence doubled q_6) and S65(b) "optimisation-limited" disagree. SR vs Adam is unresolved (T:312).
- **Inputs vs class.** S67 "not (only) information" and S75 "88% outside class reach", against S79/S82 "the lever is the inputs". SP:2346-2349 resolves this as "a REACH limit of the inputs".
- **8x8 round 1 vs round 2.** S159 finds "no evidence of a copy loss" in round 1, but S1's c1 is an exact function of its inputs (SP:2934), so round 1 does not test storage; S168 is round 2.
- **Frozen base x bounded head.** Ranked first in PL:411 Dead ends, yet S40 (6x6, spins-only) fails; the RE second amendment calls it "the present stored class" (S124 round 1 works).
- **Provenance.** The SP:10 header says "SAMPLED 8x8 FAILED 8e4 → 2.5e8 walkers"; SP:124 says those counts come from a 4x4 study.
- **Stand-in route (C-F).** Closed, withdrawn, restored; final state "the PI's call". 8x8 cost units are also unreconciled (70x vs 43x vs 47x, C-D).

## (c) The same idea under several names
- **Re-base / refit into the cheap class:** B21, B22, B27, C8, C12, C13, C16, P12, P15, P29, S53, S75 (RE item 26 amendment).
- **Frozen base x add-on:** "store the ratio", design B, B10/B11, a_new = a_k e^r, Option 1 (S29), arm H (S40), S124.
- **Spins-only add-on:** P6 (M-R), P16 (Theta v2), S16, AR2, S40/S44, B16, B19, W51.
- **The round's own step as input (reach-k information):** S57 (l_1), S58 (l'), S79/S82 (c1), S107/S108 (c2), S113/S114 (carry), S83 (shadow), S51/S150/W34 (moments), W35 (contraction tables), W36 (joint tokens).
- **Cheap stand-in for the inner sum:** S112, S116, S117, S118, S121, S141, W27, W37, W38, W40, and locality S122/S149/W33.
- **Weighting the loss toward violated bonds:** B13, B30, L_fix (S2), D-norm (S66), K-norm (S126/W25), Rayleigh/Dirichlet (S167, RE:779; = Astra W3, = S24), bound-as-loss (S35/W9), p_mix (S61), L_rel (S53).
- **Non-log losses:** S30, P34-P37, S49, S53, S29.
- **Target shifting / over-relaxation:** S73, S75, S80, S81, S92, S106.
- **Sampling near zeros:** issue 2, T-flat, F1, S31/W8, B29, P26, A48, RE items 22/29 (amendment: "not new").
- **Sum of pair products:** P22, P24, P31, W41, S1_PP/W32, B1, RE items 30/31 (amendment: already in records; item 31 withdrawn).
- **Patching dips or nodes:** S56, S60, S68, S69, S104, W24.
- **Width / capacity:** B31, S65, S105, W15.
