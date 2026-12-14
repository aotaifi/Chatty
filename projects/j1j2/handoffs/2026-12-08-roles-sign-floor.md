# j1j2 handoff, 2026-12-07/08: roles, the cheap sign rule, the bad-start run, and what a leftover sign disagreement costs

For a reader who was not in the sessions. State lives in PLAN.md ('Running': DEFINITION OF DONE, STATE 12-08 16:00).

## What was built or decided
- Definition of done D1-D4 adopted by the PI (12-07): the loop works from a bad start at 8x8 (two stored rounds each gain),
  we predict in advance when it stops paying, it beats plain training at equal cost at 8x8, and the same at 10x10.
- The PI's statement of the claim (12-08): the loop's merit is at large sizes, where plain training is expensive and the loop
  reaches the tolerance from a cheaply trained network for less. It is not asked to beat training near the best network.
- Roles (project CLAUDE.md points 10-11): the FN-lead works on paper and asks; the amp lead prepares, submits, places, waits
  and analyses. To the PI: understanding in 2-4 plain sentences, energies as relative error to the best network (K).
- The neighbour-sum sign rule at the cost of the Lanczos sign: apply it to the stored state one round late. Exact 6x6 check
  passed (job 18508672); code known cases pass at 6x6 and 8x8 (jobs 18514003, 18516818).
- 8x8 bad start (rb8_prod step 1000): fixed-node energy 9.6e-4 relative above K (job 18512290). Its signs disagree with K on
  8.51(40)e-4 of its Born weight, 98% near the node (runs/j1j2/r8x8_poor/sign_BK/RESULT.md). Round-1 graded energy: not in.
- Paper (docs/theory/2026-11-26_resting_energy.md, last two sections): sign choice at fixed amplitude is an Ising problem;
  the neighbour-sum rule is single-flip relaxation; the Lanczos step is linear and flips signs only through zero amplitude.
  New 12-08 evening: a sign disagreement with the reference state costs at least about two thirds of the REFERENCE's Born
  weight on the disagreeing rows, in relative energy, whatever the amplitudes; this bounds the fixed-node grade too.

## Rejected, and why
- More bad-start demonstrations replaced by a from-K copy test (step back 12-08): withdrawn the same day; the PI's claim is
  about cheap starts at large sizes.
- "A wrong sign near the node is cheap because the row is small" (item 8): wrong; near an eigenstate the neighbours' vote is
  proportional to the row's own amplitude, so the cost is proportional to Born weight with no discount.
- Reporting job and queue news to the PI: four timing messages in one afternoon, and a monthly cap misread cost 11.5 h.

## Open
- K's Born weight on the disagreement rows of the bad start (existing data). Below 3e-5: the start is amplitude-bad as said.
  Above 2e-4: it is sign-limited, and the stall of the sign near the node is what stands between the loop and the 1e-5 bar.
- Second 8x8 start with bad signs (amp lead designing); predictions in the theory file, item 7.
- D3: the PI's decision on the common final step of the equal-cost test.

## Three things to understand
1. Both sign rules are thresholds on one number, the local energy: the neighbour sum flips far in the tail, the Lanczos step
   closer in, and the rows only Lanczos flips are right only together with its amplitude change.
2. The loop stalls where one exact step's change is smaller than the copy's error; near the zeros of the wavefunction the
   copy's relative error is largest, so signs stall before the energy does (conjecture, 70%).
3. Energy cost of wrong signs = (H_xx - E_0) times the reference's Born weight on those rows; at 1e-5 relative this allows
   a disagreement of about 1.5e-5.
