# The loop and its copy: what we understand, what we tried, what is open

Version 2, 2026-12-14 (FN-lead), after an independent check against the primary records (CHECK_roadmap.md: 9 statements
supported, 9 narrowed, 6 overstated; all folded in below) and two records answers (amp lead, results audit) of the same day.
Written in words on purpose. Evidence and pointers: draft_copy.md, draft_sign.md, draft_goal.md, CHECK_roadmap.md beside this file.

HOW TO USE (every session): read this first. Before proposing anything or reporting to the PI, name the open question it serves
and the statement it would change, and check the condition (size; trained or bad start; exact or stored; storage form) matches
the goal's. After a result, edit the statement here; do not only append a block to PLAN.md.

## STATE ON ONE PAGE (2026-12-20 20:23; read this first; items = docs/theory/2026-11-26_resting_energy.md, rows = TRIED_IDEAS.md)

GOAL (PI, 12-15 and 12-17): reach, then beat, the best network by successive stored rounds; a relative error of 1e-5 would be
great; before that, understand the difficulties and how they behave.

WHAT WORKS (measured, at 8x8, each with its control)
1. The stored loop: four rounds, each lowering the graded fixed-node energy. Gap to the reference 3.2e-3 -> 0.67e-4. (S179)
2. Growth by the derived rule: one round (the fourth), gain 6.5 sigma, of which the added pieces carry about two thirds
   (null with random pieces, and pieces dropped: both below half). Its grade is not touched by the later-seen tail. (items 87, 98d)
Nothing else on this page has moved the goal's number.

WHAT WE UNDERSTAND (exact or reviewed)
3. What a round loses: a Lanczos step adds, per bond, the state at the exchanged configuration; one pair product follows
   only the single-contraction part of it; the rest depends on the whole configuration through the inverse pairing matrix. (88-91)
4. In a symmetric state all single-exchange pieces collapse to the Lanczos step itself with two strengths (J1 and J2 part):
   two pieces at every size. Kept as a factor it holds the step exactly at entry and costs about one determinant. (91a-b, 99c)
5. That factor is not size-consistent in the limit, and at exact 4x4 its hold decays over rounds (1.00, 0.97, 0.87, 0.69; the
   form, not the optimiser: unchanged with 10x longer fits). But in its FIRST round it removes 0.67 -> 0.77 (one strength) and
   0.75 -> 0.81 (two) of the pair product's VARIATIONAL error from exact 4x4 to exact 6x6 (not like for like): no loss with
   size at the sizes we can check. Fixed-node shares at exact 6x6 are being computed. (91b, 102)
5b. A product of local exchange steps on a pair product is exactly an average over one sign per directed bond of pair
   products (checked on 3 sites): the size-consistent object is a sign-averaged determinant; one determinant cannot be it. (101b)
5c. Why storage stalls [exact]: the overlap of the Lanczos step with a parameter's derivative is the energy gradient, so at a
   trained state the step is, to first order, what the form cannot change. Not parameter count, not the optimiser. (statement 5 below)
6. One dressed determinant cannot be finite at the zeros, hold the lost part with free strengths, and give products for free,
   all three. [my conjecture, not reviewed] (94b)
7. The fixed-node-specific training direction adds about 2% beyond ordinary training at 6x6: no shortcut there. (S181)

WHAT WE DO NOT KNOW
8. Whether keeping the Lanczos factor sustains improvement over rounds beyond 4x4, and how what remains (double exchanges)
   grows with the lattice. THE ONE QUESTION: it decides between more rounds on the small network and the move to the best network.
9. Whether a backflow chosen from the lost part holds it: 8x8 sampled says no (noisy), exact 4x4 says yes, 5-10x above the
   in-sector null (but there nearby spins are all spins). Exact 6x6 decides; running. (S185, items 99a, 101)
10. Whether the later plain rounds move the state or scatter around it: reference not measured (850 core-h, not spent). (98a, 102d)
11. Anything about the best network: the transfer has not started.

WHAT FAILED (do not repeat without a new term)
Jastrow and product growth families; fixed spin-conditioned dressing (= Jastrow at first order, S182); dressing through the
inverse (singular, S184); propagator backflow as an add-on to our state (S186; says nothing about it trained from scratch);
walker estimate of the fixed-node slope (S180); reading shape statistics of the lost part without a reference (items 83, 97);
sampled 8x8 regressions on 30k rows (S187).

PARKED (ideas, no builds or runs until round 5 is in or the PI asks): sign-averaged determinant sampling (101d); constructs
beyond one determinant: fermionic tensor network, coupled-cluster form, hidden fermions (103).

CRITICAL PATH: (a) K4 = psi_3 with the step attached, graded at 8x8 (kernel being timed), and the kept factor's second round at
exact 6x6 (tangent share; running) -> (b) round 5 at 8x8 as
the two-strength kept factor on the stored state -> (c) the same on the best network. Side: (9) for the PI's hypothesis.

## The goal, as the PI states it (12-14)
The loop starts from a bad state (bad amplitude, bad sign, or both) and improves it. Beating Lanczos is not required, because
Lanczos becomes expensive at large sizes. The open issue is storing the amplitude so that a round does not lose as much as it gains.
The PI sees two knobs, the copy and the sign step, and asks whether they are connected.

## The loop in one paragraph
One round applies a Lanczos-type step to the current state. At each configuration the new value is the old value corrected by the
old values at all configurations one spin exchange away; where the correction is negative the sign flips. Done exactly, every round
multiplies the cost by the number of neighbours (about 130 at 8x8). So after each round the result must be stored in a state whose
cost does not grow, and the next round starts from that stored copy. The final energy is read with fixed node.

## What we understand
1. **Without storage the loop works.** Computed exactly, it converges from bad starts in the right symmetry sector, and the number
   of rounds needed does not grow with size. Up to 36 sites only. Sure.
2. **With storage the loop rests where one round's gain equals the copy's loss.** At 6x6 from trained starts the copy's error stays
   about the same size each round while the gains shrink. From a poorer start it was measured once, at 6x6 (statement 6): there the
   copy's loss grew each round. At 8x8 from a bad start it was never measured.
3. **What a round has to store is simple if the neighbour values are given, and hard otherwise.** A written-out formula that uses the
   neighbour values keeps nearly all of rounds one to three, so the difficulty is cost, not existence. A small correction network
   that sees only the spins keeps about 5%. 6x6, exact tables, trained start, given sign. Sure at 6x6.
4. **Each further round looks one move further out.** At 6x6 a correction fed the first-neighbour values stores round one and not
   round two; fed the earlier rounds' own steps, three rounds hold, at a cost that grows again; every cheap substitute failed.
   At 8x8 round two failed twice in the first-neighbour form (trained start: graded, pathological; poor start: fitted, never
   graded), with the cause not separated between form and fit. The earlier-steps form was never tried at 8x8.
5. **Refitting a network's own weights to the step is blocked exactly only at its energy minimum, and is hard elsewhere too.** At the
   minimum the neighbour part of the step has zero gradient (exact identity). This does not explain the failures of the
   correction-on-a-frozen-state form. Two facts cut both ways: a refit of all weights from a trained 8x8 start did gain before the
   final Lanczos step; and at a cheaply trained 8x8 start the round's target had almost no share in the network's own directions.
   So "far from the minimum the weights can follow" is not established.
6. **Refitting one whole state of fixed size kept pace for three rounds at 6x6, sign and amplitude together.** From a pure
   pair-product start, a fixed sum of symmetric pair products kept all of rounds one and two and 85% of round three and ended equal
   to the exact loop, which itself was twice as far from the answer as Lanczos after three rounds. Letting the sum grow kept all
   three. One size, one start, expensive to evaluate, limited by the optimiser, never run as a loop at 8x8.
7. **A bad sign was repaired by a stored loop at 8x8.** From the Marshall sign, with the amplitude held at a trained one, the sign of
   the Lanczos step was copied into a network that sees only spins; three rounds each lowered the energy. It ended far below one
   training run of that same sign network at matched compute. Limits of this result: one training setting, still slowly falling;
   training of the sign alone is not ordinary training; it recovers a sign we already had and does not beat it (a later variant
   with the neighbour-sum rule rests slightly above the trained sign; the first variant's fourth round is unresolved).
8. **Near a trained sign, flipping signs gains nothing at 8x8; the gain is in the amplitude.** The neighbour-sum rule and the sign of
   the Lanczos step are one test with two thresholds: both flip a configuration whose local energy is too high, the neighbour-sum
   rule only the clearest cases (about a fifth of the Lanczos flips). Using fixed node's squashing as the detector did worse even
   with exact amplitudes and failed from a stored copy. A network fed only spins stored the many flips of a bad sign (statement 7)
   but not the few remaining flips near a good sign (6x6).
9. **For our trained networks the fixed-node error is almost all amplitude error.** Exact at 6x6 for two networks: about nine
   tenths. The best amplitudes for given signs are exactly the best variational state with those signs (proved; Astra agrees).
   At 8x8 this is a bet.
10. **A stored round and a final Lanczos step repair partly the same thing.** At 8x8, trained start, about a third of a refit's gain
    survived the final step. From a pure pair-product start plain Lanczos gains more per round than our loop from round two on
    (sure at 6x6 exact; at 8x8 the loop arm was not good enough to quote).
11. **At 8x8 from a bad start, ordinary training is far cheaper than a loop round.** From the training curve of our network (records
    only, 12-02): early training gains in about five minutes more than one loop round gains in about two hours. So a bad start can
    show that the loop converges, not that it is cheaper. A cost advantage can only appear where training has flattened, which is
    where the copy must be most accurate. This is why most tests were on trained starts.

12. **The exact loop follows a principle; a stored loop follows it only for the Lanczos factor** (paper, 2026-12-14, theory doc items 65d-66; review
    by Astra pending). Exact loop: each round minimises an upper bound of the variational energy that touches it at the current state, so the
    variational energy can only fall (this is the Kairon-Clark monotonicity). Stored loop, Lanczos factor only: it is ordinary training in another
    form and rests where training rests. Stored loop with the fixed-node factor: that factor is the same downhill step with a step size per
    configuration, plus a drift that removes weight from configurations with few sign-keeping neighbours. Only this drift (and the mismatch between
    the step's weighting and the fit's) can make the stored loop rest anywhere else than training's endpoint; no quantity is known to fall
    monotonically there, and the literature has a case where such a projected loop makes the fixed-node energy worse (Caffarel et al.).
    Guarantee we do have: if a stored state's variational energy is below the previous fixed-node energy, its fixed-node energy has dropped.
    That guarantee can never apply at training's endpoint. Beyond it, the only lever is the true gradient of the fixed-node energy inside the form;
    how much that can give inside our forms is not known. Evidence both ways: the November 8x8 refit of a trained network to the fixed-node target
    lowered the bare fixed-node energy clearly; but in an exact 4x4 check by Astra (two crude forms) every loop with the fixed-node factor ended at a
    WORSE fixed-node energy than training, while minimising the fixed-node energy directly inside the same form went much lower (13-35% of the
    fixed-node error). So: the fixed-node factor is not a principle for the fixed-node energy; its effect depends on the form; and the best state
    for fixed node inside a form is a different state from the best variational one (theory doc item 67).
    Follow-up (item 68, exact 4x4, four forms): the same factor used as the WEIGHT in the true gradient of the fixed-node energy points the right
    way at the trained point (three richer forms), where using it as the fit target pointed the wrong way; followed alone it ends at wrong states,
    and I expect it to fade with size (same reason the December surrogate failed at 6x6). The 6x6 check on stored tables is with the amp lead.

## Are the two knobs connected?
Far from a good sign they separate: the sign was repaired with the amplitude held fixed (statement 7). Near a good sign they do
not: flips alone gain nothing (statement 8), and the sign test itself reads amplitude ratios, so a noisy stored amplitude disturbs
it. Like-for-like, the two sign thresholds were never compared at 8x8 from the same bad start.

## Where our records contradict each other
- **Where the copy's error sits.** Most 6x6 tests say ordinary configurations; two say very small amplitudes. At 8x8 a round's gain
  is mostly a gentle reshaping of ordinary configurations, yet the December fits failed on a few rare rows. Never reconciled.
- **Whether one step's gain shrinks with size.** "Like one over the number of sites" against "the same per site": different step
  sizes assumed; the 10x10 check never arrived.
- **What we compare against.** Lanczos (November, 8 December), training at equal cost (2 December), now "Lanczos is not the goal".
  Only the cheap-start equal-cost test has a written pass line, against training.
- **Is the optimiser a limit.** Several 6x6 tests say no; converging one fit doubled a late round's share, and the 6x6 pair-product
  sums were optimiser-limited. Never matched. Treat as open, leaning yes.
- **Why the second 8x8 round failed.** "Structural" in one place, "not established" in another. The second is right.
- **The copy-loss rule of thumb** (kept share is one minus the squared relative error): refuted as an exact law, yet it held on
  11 of 14 recorded 6x6 rounds. Usable as a guide, not as a prediction.
- **"Beats training of the same network"** in the plan is true only for the sign network at one setting.

## What we never tested, although the goal needs it
- From a bad start at 8x8: a round absorbed into all the weights of a capable network.
- From a bad start at 8x8: a second stored round that was graded; more than two stored rounds from any start.
- Sign and amplitude stored together at 8x8 (done at 6x6 only, statement 6).
- A fair comparison with ordinary training: proposed twice (1 and 2 December), never run; the cheap-start version was approved
  on 8 December and stopped at its preparation.
- Anything stored at 10x10 beyond one sign round.
- Where the copy's error sits at 8x8.
- Eleven approved plans were not finished; five of them never started (draft_goal.md part 6, CHECK_roadmap.md).

## What we tried, collapsed to families
- **Frozen state times a small correction**: fed spins only (fails); fed neighbour values (round one only, and then it costs what
  the exact step costs, so it is not yet compression); fed earlier steps (holds at 6x6, cost grows); cheap substitutes (all fail).
- **Refit of a whole state**: the same network (statement 5); sums of pair products (statement 6; at 8x8 only fits to our best
  network, which failed beyond one term).
- **A state that grows each round** (holds at 6x6; cost grows).
- **Changing the loss** (many variants; not the limit at 6x6; one known stiffness at 8x8).
- **Changing which configurations we train on** (tempering, balancing by amplitude, walkers: fixes seeing them, not holding them).
- **Sign rules and sign networks** (statements 7, 8).
- **Skipping storage**: training on the fixed-node energy directly worked at 4x4 and was closed for cost and noise; reading the
  correction off fixed node without walkers fails.
- **No storage at all**: network plus Lanczos steps plus fixed node. This works and is the benchmark.

## The open questions, in the order I would take them
1. **Where can the loop have an advantage at all?** Statement 11 says not from a bad start at 8x8 on cost. So either late, where the
   copy must be very accurate, or at larger sizes, where training is expensive and nothing is measured. This decides what a
   demonstration should be, and is the PI's to set.
2. **From a bad start at 8x8, how many stored rounds are useful, and why did round two fail: the storage form or the fit?**
3. **Which storage form:** a correction on a frozen state (meets the one-move-further problem each round) or a refit of the whole
   state (worked at 6x6 from a poor start; may amount to ordinary training; statement 5 is the caution).
4. **Sign and amplitude together at 8x8**, and which sign threshold.
5. **Size.** Nothing is known beyond 8x8.
6. **How much fixed-node energy can a form gain beyond its training endpoint?** (statement 12; exact 6x6 tables can answer it; asked after the review of item 66.)

## Hypotheses that failed today (2026-12-14)
- 'The Lanczos step and fixed node are the same projection': too loose; they share the first step only (item 65d).
- 'In a fixed form the loop ends where training ends': shown only for the Lanczos factor (item 66c).
- My first prediction of the kept share used half the right cost of a fit error on a step target (item 65b).
- 'At training's endpoint one round with the fixed-node factor lowers the fixed-node energy' (my bet, 65%): false in both forms of the exact 4x4 check; form-dependent (item 67).
- 'No fair comparison with training exists' stands; 'invest in bad starts for the cost claim' was wrong (statement 11).

## Running (2026-12-14)
'WHOLE-STATE LOOP 8x8' (PLAN; theory doc items 65-65d): pure pair-product start; round = Lanczos factor x fixed-node factor (steps chosen jointly),
control = Lanczos only; whole-state refit; fixed-node reading each round; predictions and stop lines registered. Astra consult on item 66 running
(docs/theory/astra_loop_principle_20261214/). Sign angle closed by the PI 2026-12-14.
RESULT 2026-12-15 (item 69): two stored rounds in a row lowered the fixed-node energy at 8x8 from a bad start: 3.2e-3 -> 5.6e-4 -> 2.8e-4 above
the best network (round 2: 10.9 sigma). The share stored falls per round (0.99, 0.85, ~0.25): reading, the Lanczos-only loop is nearing the
trained optimum of its storing form (statement 12), so more rounds in the same form add little. Round 3 graded: 1.9e-4 above the best network, a further gain of 8.1(2.4)e-5 (3.3 sigma).
AFTER THE MILESTONE (2026-12-15, items 69-71; Astra blind, exact 4x4): the stall is mostly the form (the step leaves what the form can hold;
fit effort explains at most a minor part; one 8x8 number pending). The fixed-node factor used as a copy target, with its strength chosen by
variational energy, does not lower the stored fixed-node energy (worse in both 4x4 forms). A copy target built from the true fixed-node
slope rests at the form's best fixed-node state; it needs the pure fixed-node density, not yet available at 8x8. Growth: score pieces by
the fixed-node slope, accept on the fixed-node energy, prefer local pieces (a fixed number of global pieces does not scale).

AFTER THE MILESTONE, SECOND PART (2026-12-15 17:51, items 73-76; 8x8 existing data, S174-S176): (1) FORM, NOT FIT, measured: the share of
the step the stored form can follow fell 0.70 -> 0.30 between rounds 2 and 3 while the fit was flat from half its length. (2) The
fixed-node factor as a copy target is closed at 8x8 too: stored state 1.18(39)e-4 worse, 3.0 sigma (S175). (3) The growth rule built on
the VARIATIONAL residual is killed: two-body Jastrow 0.004, environment-dressed pairing 0.03 (null 0.037), random products <= 0; 0.66 of
the unstored step sits on the tenth of rows where the stored state is smallest (S176). (4) REFORMULATED: rounds and growth are to follow
the slope of the fixed-node energy itself (a pure average of a local observable; 2 x mixed average to first order), in the same form
first, a new piece only if it holds that slope. UNTESTED: its 6x6 exact rung (three predicted numbers, item 75) is with the amp lead;
the reviewer's second pass is running. No fourth round has started: nothing has passed its score.

AFTER THE MILESTONE, THIRD PART (2026-12-17 11:10, items 77-86; runs/j1j2/wsloop_8x8/r4, ampstep_6x6/{fngrad,fnslope_pp,fnspecific}). GROWTH: the part of a step that a pair product cannot hold is exactly a combination of copies of that pair product with two sites of a bond exchanged (reviewed, item 78a); the copies enter with zero coefficient, so the stored state is kept. On existing 8x8 rows the best 16 of 256 copies hold 0.26-0.49 of the missing part, random pieces < 0.04 (S178). The fourth stored round with 16 copies added lowered the fixed-node energy by 1.35(22)e-4 (predicted 0.9-1.5e-4), gap to K 1.94e-4 -> 0.67e-4 (S179). Control (2026-12-17 18:23, item 87): the same refit with 16 random pieces gains 0.35(16)e-4, with the pieces dropped 0.45(19)e-4; grown minus control 0.98(26)e-4 (3.8 sigma), so the rule's pieces carry about 0.9e-4 of the round. Not yet shown: a second grown round. Condition: 8x8, small symmetric pair product, c = 0, one round. FIXED-NODE SLOPE: its direction in a form is obtained without walkers from one lazy Jacobi sweep used as a weight (cosine 0.99 at 6x6, networks and pair product; S177, S180); the walker estimate is unusable (1/psi^2 at zeros, tail index 3/2, item 84). What the fixed-node objective asks beyond ordinary training is about 2% of the fixed-node error per line step at 6x6 (S181); every state we hold is short of its own variational optimum, so 'in-form headroom' of 11-42% is mostly ordinary descent. Condition: 6x6 exact, one step; not measured at a variational optimum or at 8x8. The Jastrow is closed as a growth family for both targets (0.004, 0.03).

## The lead's reading (opinion)
The project sits in a squeeze: where the loop's gains are large (bad starts), ordinary training is cheaper at 8x8; where training
is slow (late), the loop needs a copy more accurate than any we have. The way out the PI has named is size. We have no data on it.
