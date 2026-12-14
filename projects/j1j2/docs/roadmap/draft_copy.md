# Storing a loop round (the copy): what we understand (draft, 2026-12-14, FN-lead)

Built on docs/theory/2026-12-08_copy_causes_map.md (CM; row ids as there, T = TRIED_IDEAS.md) plus the theory account items 54-64
(RE = docs/theory/2026-11-26_resting_energy.md) and Astra's two answers (docs/theory/astra_copyfail_20261211/). Pointers were NOT
re-opened by me for this draft; an independent reader checks each statement before it reaches the PI.

## 1. The question
One loop round turns the stored state into a better one: new value at a configuration = old value there, corrected by the old
values at all configurations one spin exchange away. Doing this exactly costs a factor of about the number of neighbours (130 at 8x8)
per round, so k rounds cost 130^k. Storing means: find a state whose evaluation cost does not grow with the round number and which
keeps most of each round's gain. The loop stalls where the copy loses as much as the round gains.

## 2. The forms of storage that were used (three families, many names)
- **Frozen state times a small correction.** The previous state is kept and multiplied by a small network. The network is fed either the
  spins only, or the frozen state's values at the neighbours ("one-hop inputs"). This is the form of all 8x8 bad-start work.
- **Whole-state refit.** All weights of one state of fixed size are refitted to the round's result (same network, or a sum of pair
  products). Mostly 6x6, from trained starts.
- **Growing state.** Each round adds a component (a further pair product). 6x6 only.
- A fourth thing is not storage at all: an explicit formula for the correction with the exact neighbour values as inputs. It serves as
  the reference for what a perfect copy would keep.

## 3. What we understand
1. **A round's correction is simple once the neighbour values are given; the difficulty is cost, not existence.** An explicit formula
   keeps 96-98% of a round. Conditions: 6x6, exact tables, trained start, fixed sign. (S17, S38, S18.) Strong.
2. **A small correction network fed spins only cannot store a round.** It keeps about 5%. It cannot rebuild the neighbour ratios from the
   spins. Conditions: 6x6, trained start, frozen base. (S40, S43, S44, B19.) Strong at 6x6; at 8x8 only indirect (AR2, local add-ons 8-13%).
3. **Each further round needs the starting state one move further out.** Fed the first-neighbour values, round 1 is stored and round 2
   is not; fed the earlier rounds' own steps as extra inputs, three rounds hold; every cheap substitute for those inner sums failed, and
   the needed quantity is not local. Conditions: 6x6 exact tables for the positive part; locality closed at 6x6 and 8x8.
   (S52, S79, S82, S108, S114; S112, S116, S117; S122, S148, S149; RE item 25.) Strong at 6x6.
4. **At 8x8 the frozen-state-times-correction form holds round 1 and fails round 2, twice.** From a trained start (S168, 12-04) and from a
   poor start (D1 round 2, 12-10: the fit recovers about a third on fresh configurations; not graded). Round 1's success is not evidence
   about storage: its target is an exact function of the inputs. (S124, S159, S168; PLAN D1 DECISION; RE items 58-59.) Strong that it
   fails; the cause is NOT established (class, fit, or inherited error were not separated: one width, one seed).
5. **In that form, round 2's target is a near-cancellation.** Written in the frozen state's neighbour values it is the small difference
   of two large terms (4.3 to 1 at 8x8, poor start). This makes the fit sensitive; Astra showed it is not a proof that it must fail.
   (RE 59a, item 62.) Measured ratio: strong; as the cause: open.
6. **One pair product cannot absorb a round by moving its weights; a second, fresh one can store about half.** It is the structure, not
   the parameter count. Conditions: 6x6, trained start. At 8x8 the added pair product stores far less than its reach allows, and that is
   recorded as not understood. (P16, P22, P27, P31; P33, S143.) Strong at 6x6; open at 8x8.
7. **A network sitting at its own energy minimum cannot follow the step to first order.** Exact identity: the part of the step that needs
   the neighbours has zero gradient for a same-class refit at the trained optimum. Conditions: 8x8, trained start. (C12; also C8 at 6x6:
   copy loss equals round gain.) Strong. It says nothing about a state far from its minimum (bad start).
8. **A whole-state refit at fixed size keeps the first rounds and then slips; letting the state grow keeps them.** Symmetric pair-product
   sums at 6x6: fixed size keeps 1.00, 0.99, 0.85; growing keeps about 1 each round. Cost per term is high (36 times a plain projected
   pair product at 6x6). Conditions: 6x6, trained start, exact grading. (PLAN 12-10 6x6 closing statement; runs/j1j2/ppsum_6x6.) Moderate
   (one start; the class optimum was not converged).
9. **The absolute copy error per round stays about constant while the round's gain shrinks.** So the kept share falls round by round and
   the loop rests where the two meet. Conditions: 6x6, trained start, several forms. (S7 on paper; S103, S109, S110; PI metric SP:1314.)
   Strong at 6x6. Not measured from a bad start, where gains are much larger than the copy error for more rounds.
10. **Where the copy error sits is not settled.** 6x6 says bulk (not dips, nodes or flipped configurations: S68, S69, S104, Test F), yet
    two 6x6 records put the gain or the open term at very small amplitudes (B24; S53 with the RE amendment). 8x8 says a round's gain is
    mostly a gentle reshaping of ordinary configurations (S166), yet the December fits failed on a few rare small-amplitude or
    broadened-sampling rows (RE items 54c, 58). Different forms, starts and sizes; never reconciled.
11. **Which rows are sampled is not the limit at 6x6; at 8x8 it is open.** A sampled pool reproduces the exact-table fit at 6x6 (P26).
    Astra's analysis: for a fit to a state on that state's own samples, the loss is fine but its estimate from finite samples is ruined
    by rare rows; established only for the three-term fit to our best network. (CM G1; ANSWER_mechanism.md.)
12. **Loss form and optimiser: not the limit at 6x6, with two caveats.** Many loss variants did not move the result; at 8x8 the log loss
    is stiff because the symmetry images cancel (S25). Converging the fit doubled one late-round share (S70), and SR against Adam was
    never matched. (CM G2, G5.) Moderate.
13. **A stored round and a final exact step repair partly the same thing.** At 8x8 only a third of a refit's gain survived the final
    Lanczos step (P29); symmetrising our best network gained little for the same reason, checked (RE item 64: the step removes 88% of
    the non-symmetric part). Strong for these two cases.
14. **For our trained networks the fixed-node error is almost all amplitude error at already-good signs.** Exact at 6x6 for three
    states: about 90%; and the best amplitudes at frozen signs are exactly the best variational state with those signs (proved; found
    independently by Astra). Conditions: 6x6 exact, trained states. At 8x8 a bet. (RE items 61-63; P21.) Strong at 6x6.
15. **Reading the needed amplitude change off the fixed-node projection without walkers fails.** Under 1% at 6x6; the true direction
    needs the converged projection. (RE item 63.) Strong.

## 4. Contradictions (unresolved unless said)
- Bulk or small amplitudes (statement 10).
- "Optimiser is not the block" against "converging the fit doubled the share" (statement 12).
- "The limit is the inputs" against "88% of the missing part is outside what the class can reach" (S79/S82 vs S67/S75); the records
  resolve it as a reach limit of the inputs (SP:2346).
- 8x8 round 1 "no evidence of a copy loss" (S159) is not a storage test (statement 4).
- The old law "error eps keeps 1 - eps^2" is refuted (S19) but still quoted in PLAN 'What we understand'.
- My own December statements, corrected in the account: "second-round failure is structural" (cause not established); "the loss is
  singular at the zeros" (the estimator is, not the loss); "0.46 at best" (not a bound).

## 5. Never tested
- At 8x8, from a bad start, a round absorbed into all the weights of a network family known to be capable (amp lead, 12-14: not run;
  closest P29, trained start).
- A complete 8x8 loop with storage every round, beyond round 2; anything stored at 10x10 beyond round 1.
- The same round-2 fit with more width and several seeds (RE 59b), which would separate class from fit.
- A fit that also samples where the fitted state itself is large (Astra's envelope; the PI's first suggestion of 12-11).
- Energy optimisation of the stored class from the same start at equal cost, as the control for any stored loop.
- Where the copy error sits at 8x8 (the split of statement 10 was computed at 6x6 only).

## 6. The same idea under several names
See CM section (c): about a dozen ideas under roughly a hundred test names. The three storage families of section 2 cover
"re-base / refit", "frozen base times add-on", "spins-only add-on", "the round's own step as input", "sum of pair products".

## 7. The lead's reading (opinion, to be argued)
Two things are firmly known and are the same at every size we tried: the correction a round needs depends on the state further out
each round (statement 3), and a copy's absolute error does not shrink while the gains do (statement 9). Nearly all of it was learned on
trained starts at 6x6, while the goal is a bad start at 8x8 and beyond, where gains are large and statement 7 does not apply. The one
clean test of the goal's own condition (the first item of 'Never tested') does not exist.
