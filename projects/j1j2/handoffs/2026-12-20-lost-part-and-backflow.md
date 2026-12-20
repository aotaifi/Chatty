# What a stored round loses, and which forms can hold it (2026-12-17 to 12-20)

**Question (PI):** before adding more determinants, understand the part of a Lanczos step that the
pair product cannot store, and whether a backflow chosen from it (the PI's friend's proposal; also
arXiv:2612.11302, propagator backflow) can hold it.

**What was done** (theory account items 88-98, docs/theory/2026-11-26_resting_energy.md; rows S182-S187
in TRIED_IDEAS.md; independent review in docs/theory/astra_lost_part_20261217/ANSWER.md):
- The step adds, per bond, the state at the exchanged configuration: 1 + tr M_b + det M_b, with M_b a
  2x2 matrix built from the inverse of the pairing matrix. The pair product follows the tr part.
- Three one-determinant containers were tested. Dressing through the inverse (mine): exact for one
  bond, singular at the zeros for two or more (toy, item 94). Backflow from nearby spins (class A):
  holds under 0.1 of the lost part at 8x8 where listed copies hold 0.4-0.7 (noisy; exact 6x6 repeat
  asked). Propagator sandwich: holds nothing at entry (<0.005), because its new content uses
  amplitudes with empty and doubly occupied sites that our pairing never learned.
- Anatomy of the lost part with null references: no node, range or mode signature; J2 bonds dominate.
- Stored-state track: no long valley; later stored states ~1e-3 apart in unrelated directions.

**Rejected and why:** fixed spin-conditioned dressing (equals a Jastrow at first order); seeding
collective modes (modes irregular, ridge-dependent); a 10x larger 8x8 sample (1.5k core-h; exact
tables answer the same questions without noise).

**Decision:** no more sampled 8x8 regressions; scaling questions go to exact 4x4 and 6x6 ('EXACT
TABLES', predictions in item 98f). Round 5 held. Rule: listing at 8x8 with double exchanges if the
piece count grows no faster than the sites, otherwise the kept Lanczos factor on the best network.

**Three things to understand:**
1. Why the lost part is not local: it depends on the configuration through an inverse matrix.
2. The three-way exclusion for one dressed determinant (item 94b): finite at zeros, first-order
   capture with free strengths, free products.
3. Why a statistic needs its reference: "at the nodes" and "collective" both dissolved (item 97).
