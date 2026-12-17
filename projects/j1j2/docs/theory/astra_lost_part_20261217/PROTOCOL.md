# Question for an independent theorist (2026-12-17)

Model: spin-1/2 J1-J2 Heisenberg on the square lattice, J2/J1 = 0.5, periodic. State: a singlet pair product
psi(x) = det F(x), F = pairing f restricted to (up sites, down sites), optionally symmetry-projected. Loop: apply one
Lanczos step (1 + alpha H) to the stored state, refit the form to it, store, repeat; graded by lattice fixed-node energy.

Read first (same repository, read-only): ../2026-11-26_resting_energy.md items 78, 80-89 (the last ones are not reviewed),
../astra_growth_rule_20261215/ANSWER.md (your earlier answer), ../../../FOUNDATIONS.md row F2, ../../../TRIED_IDEAS.md rows
S174, S176, S178, S179, G3, G4, C11.

Facts measured at 8x8: the part of the step that one pair product cannot hold is spanned by bond-exchanged copies of the
pair product; adding the 16 best copies gave a fourth improving stored round (fixed-node gain 1.33(20)e-4 relative, control
0.35(16)e-4), at 17 times the cost per amplitude. The best 16 of 256 copies hold 0.26-0.49 of the lost part, 64 hold 0.54-0.65.

## What is asked
The PI does not want more determinants added before the behaviour of the lost part is understood: is the limit structure,
not size?

1. Anatomy. Derive, exactly where possible, the structure of the lost part r(x) of one step for a pair product: its
   dependence on the bond, on the configuration, on the zeros of psi; whether it is local; whether it is additive over
   bonds or multiplicative; how the number of pieces needed for a fixed share must scale with the number of sites, for one
   round and under repeated rounds. Check item 89a-89c and break them if they are wrong.
2. Containers. Classify the forms that could hold r at a cost that does not grow with the number of pieces. For each:
   what it holds at first and at second order around the stored state, whether it keeps the stored state at entry,
   whether it is size-consistent, its cost per amplitude, and what the project's records already say about it under which
   conditions. Do not assume any of them is the answer; say which you would test first and why, and what would kill it.
3. Exact small cases (CPU only, your own scripts, 4x4 and 4x6 or other rectangles you can enumerate): for each container
   you rank highly, measure how much of the lost part it holds, how the stored state and its fixed-node energy move over
   several rounds, and the scaling with size as far as exact enumeration allows. Include a known-case check and a
   deliberately broken version for each script.
4. State what at 6x6 and 8x8 (existing stored states and sampled rows, no training) would decide between your top two.

Write ANSWER.md in this folder with: equations, tags [exact] / [cond: ...] / [conj, p], tables, the scripts, a manifest, and
a section "how this could be wrong". CPU only, no cluster jobs, no deletions; scratch under
/scratch/a/A.Otaifi/astra/2026-12-17_j1j2_lost_part/.
