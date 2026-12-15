# 8x8 whole-state loop: three gaining stored rounds, why it stalls, what comes next (2026-12-15 14:18, FN-lead)

## What was built
From a poor pair-product start at 8x8, each round applies one Lanczos step and refits ONE fully symmetric pair product to the whole
stepped state. Fixed-node error against the best network (K): 3.20(5)e-3 -> 5.56(22)e-4 -> 2.75(14)e-4 -> 1.94(20)e-4; the round gains
are > 3 sigma each (10.9 sigma for round 2, 3.3 for round 3). Paths: runs/j1j2/wsloop_8x8/{r1,r2,r3}/grade. The stored share of the step
fell 0.99, 0.85, ~0.25. PI milestone "three successive stored rounds improve the fixed-node energy at 8x8": met.

## Why (theory doc docs/theory/2026-11-26_resting_energy.md, items 66-72)
- Without the fixed-node factor a round is one step of ordinary training of the stored form: the form keeps only the part of the step
  inside its tangent space, and that part goes to zero at the form's trained optimum (item 69; Astra blind check, item 71).
- I/D alone cannot separate form from fit: kept share = eta f, 1 - I/D = eta(2 - eta) f. For round 3, f <= ~0.42: mostly the form.
- The fixed-node factor used as a copy target (strength picked by variational energy) made the stored fixed-node energy worse in the
  exact 4x4 tests (S173); the literature on self-healing DMC finds a wrong fixed point for the same kind of map (arXiv:2609.16308).
- A copy target with the right resting point exists: psi - eta gamma/psi, gamma from the PURE fixed-node density (item 71).

## Rejected, and why
- A fourth round in the same form: predicted to store nothing resolvable (item 69 (ii)).
- More fit effort as the main cure: can lift the kept share from ~0.25 to at most ~0.4.
- The factor arm as the route past training: closed on paper and at 4x4; the 8x8 side state (c = 1.0) is still to be graded.

## Now (PI task 12-15, PLAN 'TAKEOVER 2')
G1 grow the small form by a rule and get two more gaining rounds, then move to the best network; G2 the rule itself (item 72: the
unabsorbed correction of a pair product is quadratic in the inverse pairing matrix; candidate: configuration-dependent pair function,
scored by a residual-weighted pair correlation); G3 an estimator of the fixed-node slope. Astra consult cj-5c30bbe32742 on G2/G3
(docs/theory/astra_growth_rule_20261215/). Existing-data numbers asked of the amp lead (f, fit-effort curve, item 70 (i)-(iii)).

## Three things to understand
1. The stored share of a step is the share of (H - E)psi inside the form's tangent space; it vanishes at the form's trained optimum.
2. Copying a better state is not descent of the fixed-node energy; only a target built from its true slope is.
3. Growth and weight dynamics are two halves of one projection: move the weights along P r, add weights that span (1 - P) r.
