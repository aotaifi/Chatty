# j1j2 handoff, 2026-11-29: no-network sign rule works; storing rounds is the limit

## What was built (27-29 Nov)
- A sign rule with no sign network ("R1"): flip a configuration where the sign-violating neighbour sum exceeds the
  sign-keeping one (VA > SK), read from the current amplitude. At 6x6 with exact amplitude rounds it matches the
  exact sign step: N_3 0.368e-6/site (exact step 0.373, no sign step 0.958); re-applied every round 0.359, and the
  sign's wrong weight falls 1.0e-7 -> 0.3e-7. Files: runs/j1j2/consol_6x6/cycle5_r1/armR1, armR1r.
- Theory (docs/theory/2026-11-26_resting_energy.md, last sections): (i) sandwich: a flip set provably lowers the
  ten Haaf E_FN when its drop in E_var exceeds g = E_var - E_FN; (ii) amplitude fixed points are eigenvectors of H
  on the surviving rows, and with R1 reseeding the exact loop can stop only at eigenstates of H.
- The limit: with the amplitude copied into a network each round the loop rests at 0.77e-6 (cycle6f_store,
  cycle6c2_store, two seeds). One stored round with the extra input c2 reaches 0.689; later rounds get worse.

## Why
Every configuration-only sign copy failed (sign lead: STEP 20, 22, 24; AUC < 0.5 across the flip wall), while
fixed node itself marks wrong signs by suppressing them (Kairon and Clark, arXiv:2609.16308).

## Rejected, with the deciding number
- f_J collapse cut on the stored amplitude: N_3 1.736 (cut 0.009 below the copy's spread 0.016).
- Width, steps, over-relaxed step, local power step on flipped rows: copy loss unchanged (c6_cap, c6_lam, c6_where).
- Several stored rounds: nesting; round 1's copy error is predictable only from round 0's step columns
  (kNN R2 0.62 with c1_0 + c2_0, 0.0 without; c6_reach1).
- One stored round at 8x8: exact c2 costs ~450x the baseline; optimistic stand-in keeps 38% at 6x6 (c6_sh);
  8x8 gated one-step sign gave +1.05(0.55)e-6 (step23/B_R1).

## Open, waiting on the PI
1. Close "beat the baseline at 8x8 at equal compute" as the headline and write up 6x6 + theory? (my recommendation)
2. Cleanup permission: docs/cleanup_manifest_2026-11-28.md (two old python environments, 25,725 files).

## Three things to understand
1. Ten Haaf: H_FN and H have the same local energy on the guide; everything in the theory follows from that.
2. N is min over the Lanczos alpha of E_FN; "kept share" = stored gain / exact gain of the same round.
3. Nesting: a network with fixed-reach inputs can carry one fixed-node round, not a chain of them.
