# Stored loop at 6x6: why the network copy fails after one round (2026-11-28/29)

## What was built and measured
- Arm C: the 6x6 loop with nothing exact inside. The R1 sign is fixed, and each round's exact target is copied into a network (width 64).
  - N_3 = 0.774e-6/site against a pass line of 0.665: between the bars.
  - The copy loses L ~ 0.23 per round, 3x what was assumed.
- The loss was located step by step, each test registered in STORAGE_PROBLEM.md before it ran:
  - It is spread over all configurations, not on the flipped rows (splice test, c6_where).
  - Neither width nor training steps help (c6_cap).
  - The exact target sits near the minimum along the copy error, so there is no downhill bias to reverse (c6_lam).
  - The missing input is c2 = 1.307 f_J, the part of the round where the sign acts (kNN R2 0.5, c6_reach).
- With c2 as an input, round 0 loses only 0.094, which passes (c6_c2). The full three-round arm C2 still ends at 0.770 / 0.764 (two seeds).
- The reason is nesting: round 1's copy error is predicted by round 0's step columns, c1_0 + c2_0 (R2 0.62), which round 1's inputs lack (c6_reach1).
- An optimistic stand-in network for the inner hop keeps only 38% of c2's gain (c6_sh, L_0 0.176).
- At 8x8, exact c1 + c2 makes each walker step cost ~450-1.1e4x the baseline p=1. With a stand-in it is ~14x. Estimated pass at equal compute: ~5%.

## Why
- The PI's objective (11-27): a stored cycle at 6x6 with N_3 <= 0.665, then 8x8.
- Each failure was diagnosed with an equation before the next run, per the project's working rules.

## Rejected alternatives and why
- Local power step on the flipped rows: those rows carry 0.4% of the loss.
- Width 128 or 3x steps: L unchanged although the MSE fell 17%.
- Reversing or over-relaxing the copy error: at best 0.048 gained.
- Accumulated step columns or shadow networks for depth > 1: on hold until the PI decides on FN-lead's recommendation to close "several stored rounds".

## Three things to understand
1. N(T + d) is not quadratic in the copy error d.
   - Away from the FN optimum it has a linear part, and its even part saturates.
   - So the MSE size of d does not predict the loss. What matters is which inputs can reach d.
2. T_{k+1} = chi_k + c1_k + c2_k. A copy must rebuild chi_k from that round's inputs.
   - From round 1 on, chi_k carries the previous round's step, which those inputs do not hold. That is nesting.
3. Reach sets the cost at 8x8: each hop of input reach multiplies the evaluations per walker step by ~z/(hop count).
   - What is free at 6x6 (full tables) is a cost at 8x8.

Records: STORAGE_PROBLEM.md blocks dated 2026-11-28/29; run dirs runs/j1j2/consol_6x6/{cycle6f_store, c6_*, cycle6c2*_store}.
