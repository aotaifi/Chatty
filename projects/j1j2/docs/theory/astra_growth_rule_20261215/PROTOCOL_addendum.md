# Addendum to PROTOCOL.md (2026-12-15 17:50), for the resumed consult

Your first pass stopped on a usage limit after THEORY_BEFORE_RUN.md and the 4x4 checks
(growth_rule_check.py, walker_gradient_check.py, their tables). Continue from there. Do not redo
what verification.json already covers.

## New data since your first pass (8x8, measured; data, not a conclusion)

State: stored round-2 pair product psi_2 (one fully symmetric pair product, 2016 pair parameters,
projected on the space group and spin flip). Target of round 3: one Lanczos step from psi_2.
49152 Born rows of psi_2, 7344 held out.

- Held-out share of the step inside the tangent space of psi_2: 0.30 (0.70 one round earlier).
- Unstored part e_perp = residual of the local energy after the tangent regression.
  - Two-body Jastrow tangent (14 distance classes): held-out R2 0.004.
  - Tangents of a configuration-dependent pairing f_ab + sum_mu w_mu phi_mu(x; a, b), tied over
    displacement classes, orthogonalised against the old tangent: 99 nearest-neighbour-environment
    features 0.032 (null with random +-1 features 0.037); 198 features -0.020 (0.033); environments
    within distance 2 (36 features) -0.008 (0.006). Train R2 at most 0.04. Known case 1.000.
  - 3000 random products O_a O_b of old tangent directions: held-out R2 <= 0.
  - 0.66 (0.84 held out) of sum e_perp^2 lies on the tenth of rows with the smallest |psi_2|^2.
- A stored round whose target was the fixed-node factor (c = 1) instead of the plain step graded
  1.18(39)e-4 worse in fixed-node energy (relative to the reference) than the plain round.

## What is asked now

A3'. 4x4 is empty for the full pair product (your 73c). Redo the growth test on 4x6 (or the
     smallest cluster where the symmetric pair product is not exact), or on 4x4 with a restricted
     pair product (e.g. pair amplitudes limited to a few displacement classes) if 4x6 is too
     costly. State which.
A5.  Redo the selection rule with the fixed-node slope g_F in place of the variational residual:
     for candidate pieces (two-body Jastrow, second pair product seeded by bond-transposed
     pairing Q_b f Q_b^T, environment-dressed pairing, bounded multiplicative factor), compute
     the share |P_W g_F|^2/|g_F|^2 beyond the old tangent, at the pair product's VARIATIONAL
     optimum and at a few steps of in-form FN descent. Compare with the same shares for the
     variational residual. Question: is the unstored FN slope lower-dimensional / less concentrated
     at the zeros of psi than the unstored variational residual? Give the numbers either way.
A6.  In-form headroom: at the form's variational optimum, how much FN energy does exact descent of
     E_FN inside the same form gain, as a fraction of the form's FN error (E_FN - E_0)? Report
     the stored variational energy alongside. Any structural reason for the size of this number?
A4, B2, B3 of PROTOCOL.md as written. For B2/B3 the quantity that decides is the per-sample
     signal-to-noise of the mixed estimate 2<A_d>_mixed along ONE direction d (the natural-gradient
     direction), and how it scales with lattice size and with distance from the FN fixed point;
     an estimate on paper for 8x8 from quantities a grade measures (local-energy variance, sign-
     violating bond weight) is the deliverable.

Write ANSWER.md in this folder (exact statements tagged, conjectures with a probability, what
would refute each). Tables as .tsv. CPU only, no jobs, no deletions; scratch under
/scratch/a/A.Otaifi/astra/20261215_j1j2_growth_rule/.
