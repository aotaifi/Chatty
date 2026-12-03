# Equal-cost run and G3: design, cost, dates (amp lead, 2026-12-03; paper only, nothing staged)
Requested by FN-lead for the PI (PI task 11-30: "design, cost and dated timeline ... before any spend").

## Recommendation
Run experiment 1, round 1 only, first (~6 H100-h). Its one number, the kept share q of a REACH-0 copy at 8x8, decides both experiments:
- q >= 0.5: the equal-cost claim is winnable. Continue to rounds 2-3 and the training extension.
- q < 0.3: no loop at 8x8 beats training. Fix the copy before any further spend.
G3 waits for that number and for a sign-copy loss (open, S167).

## The constraint the 11-30 task did not price: reach
- S1 (q = 1.03(25), STORAGE l.3497) is a reach-1 copy: its inputs are B_0's one-hop ratios.
- Stacking such copies grows the reach by one hop per round: round 3's guide needs B_0 three hops out, and its final Lanczos + FN grade five hops. Cost ~ z^h/h!, unaffordable ('CARRIED COLUMNS AT 8x8' (a)).
- Three rounds therefore need a REACH-0 copy psi_{r+1} = psi_r e^{net_r(spins)}. Each round then costs what round 1 costs.
- The only 8x8 reach-0 copy measured is the November pair-product B1: q_B1 = 0.29(13) (STORAGE l.3497). S1_PP barely learned (S159).
- A reach-0 NETWORK copy (S1's net without the ratio inputs) is unmeasured. This is unknown #1.

## Experiment 1: equal cost, good sign, stored amplitude rounds
- **Start:** rb8_prod params_01000 (VMC -0.498591, 0.845 H100-h into training). The sign is frozen at the snapshot's own; flips are 1.3e-4 of the weight (S166).
- **Round r:** pool from psi_r. Target |u_r| = |1 + alpha_r (E_L[psi_r] - E_r)| (exact, sign frozen). Fit net_r (reach 0). psi_{r+1} = psi_r e^{net_r}. Three rounds.
- **Control:** the same snapshot trained on for the same H100-h.
  - The recorded curve covers steps 1000 -> 4500 (2.96 H100-h): M1 final, K grade -0.4989409(41) exists.
  - Beyond that, extend at lr_end for the remainder (~3.6 H100-h).
- **Scoring:** both arms get the same final Lanczos step + FN (K-type), at sigma <= 4e-6 (1520 blocks, as job 4556124).

Predicted exact round gains (bare FN of psi_r|u_r| against psi_r), mine:

| round | exact gain | source term [confidence] |
|---|---|---|
| 1 | ~1.5e-4 | E1 - P0 = 1.2-1.35e-4 at M1 final (S159, trimmed); larger from a less-trained start [derived, 60%] |
| 2 | ~0.7e-4 (0.4-1.1) | ratio round2/round1 = 0.28 (6x6 exact arm B, fixed sign) to 0.8 (6x6 O2b exact rounds) [conj, 40%]; FN-lead's 1.1e-4 is the top of this range |
| 3 | ~0.5e-4 | same ratios [conj, 35%] |

- **What the loop keeps:** q x 2.7e-4 over three rounds.
- **What training gains over the same 6.6 H100-h:** ~1.3e-4 in VMC (7e-5 recorded to step 4500, plus ~1.7e-5 per H100-h after). The K-grade gain on each arm is unknown.
- **On paper:** the loop wins if q >~ 0.5. The break-even read off the curve at step 1000 is q* = 0.28 per round (audit 'Equal cost').
- **PASS:** E_K[loop psi_3] below E_K[training arm] by > 3 sigma_diff (~1.7e-5).
- **KILL:** loop >= training, or round-1 q < 0.3. The round-1 gate stops everything before rounds 2-3.

| item | H100-h |
|---|---|
| per round: pool targets 0.3-0.5 + reach-0 fit ~1.7 (S1_PP fit 1.74 measured) | 2.2 |
| per round: kept-share grades, bare FN of psi_r\|u_r\| and psi_{r+1} at 1e-5 (~250 blocks each) | 1.0 |
| three rounds | 9.6 |
| training extension | 3.6 |
| final K-type grades: loop psi_3 (x1.3 for 3 nets), training arm, snapshot-1000 baseline | 4.4 + 3.4 + 3.4 = 11.2 |
| total | ~24 (round-1 gate alone: 2.2 + 1.0 + snapshot K grade 3.4 = ~6.6) |

## Experiment 2: G3 from rb8_prod step 100 (own sign, own amplitude)
- **What it can show:** convergence only. At equal cost training wins from step 100: the break-even share is > 100% before step 300 (audit). So its lines are about convergence, not cost.
- **Unknowns:**
  - the reach-0 copy (as above);
  - storage of the flips, which carry far more than 1.3e-4 of the weight at step 100. The signed-copy loss is open: lambda = 1 is not adopted (S167, R term unmeasured at 8x8). A50's CNN route works from Marshall but is class-limited.
- **Predicted:** round 1 exact gain ~3-5e-4. One Lanczos step removes ~47% of the 8x8 error; step 100 is ~7.5e-4 above M1 in VMC [conj, 40%]. Round gains then shrink by x~2 per round (S163) if storage keeps up.
- **PASS:** every resolved round gains > 5 sigma, and the gap to M1's K grade shrinks by >= x1.3 per round (FN-lead's G1 contraction line).
- **KILL:** a resolved round with contraction < x1.3.
- **Cost:** as experiment 1 plus sign labels/fit per round (~1 A40-h each, A50 rates), ~25-30 H100-h. Not before experiment 1's round-1 q and a loss decision.

## Dates (if the PI says go on 12-04; placement by finish time at submission)
- 12-04: reach-0 copy variant of the S1 fit (code + 6x6 known case: the reach-0 net reproduces lin_s1's held-out ratio on 6x6 tables within 2x). Snapshot-1000 pool targets.
- 12-05: round-1 fit + kept-share grades. Snapshot-1000 K grade (express has ~8.9 H100-h; normal QoS starts ~1.5 days out).
- 12-06/07: round-1 q, the go/stop gate.
- 12-08..12: rounds 2-3, training extension, final grades.
- 12-13: verdict.
- G3 from 12-14 at the earliest.

## Not covered
The K-grade gain of a better VMC state, i.e. whether the training arm also profits more from the final step. Walker-variance tails of stacked nets (a ~ 2 for every guide so far). Whether one pool per round suffices for the 8x8 fit.
