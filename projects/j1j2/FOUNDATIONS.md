# FOUNDATIONS: the non-obvious claims the j1j2 project rests on (CLAUDE.md point 7)
NAME CORRECTION 2026-11-17 (PI): our 'Pfaffian' / 'PP' is the Gutzwiller-projected SINGLET pair product, psi_PP = eps det f[Up, Dn]
(Nomura-Imada 2005.14142), the special case of a Pfaffian with only up-down pairing; a spin exchange changes one row AND one column (rank-2,
2x2-determinant ratio). The 8x8 base is B = sum_g phi_RBM(z_g)[det f_1 + lam det f_2] over 256 images, f, b, W complex, so B is complex
(ansatz/code/simple/pp2_lemma.py l.1-12). Angle, directory and file names keep 'pfaffian'. Definitions: STORAGE_PROBLEM.md 'Notation'.
Only claims that are subtle or were worked out by our own thinking: textbook results (Perron-Frobenius, the lattice FN bound
of ten Haaf et al. 1995, zero sets of real vs complex functions) do not get a row (PI 2026-10-28). A row enters once the lead has
read or re-derived it; otherwise it is marked HYPOTHESIS. Mechanisms on the equation board (artifact LwUGJoTxGJku3k6mTVgMVP)
that rest on such a claim cite its row.

| # | claim | theorem / equation | assumption | source | where used | status |
|---|---|---|---|---|---|---|
| F1 | Pair cost of a copy error, any size, frozen phi: c_xy = abs(H_xy) phi(y)^2 (r - r_true)^2 / r | algebraic identity from the FN diagonal term (board 3) at fixed phi (delta_today 2026-10-27) | phi frozen: an UPPER BOUND on the true loss, not the loss; over-weights deep dips (bound/true 17.7 for O2b, 6.05-7.81 for complex copies; pfaffian_d/split/split_*.json) | derived here | bond splits (Test D); not to be used for shares of the true tax | read; bound only |
| F2 | A sum of n non-orthogonal symmetry-projected determinants converges slowly and is not size-consistent: missing correlation energy ~ n^-x with x 0.3-0.6, and at fixed n 3-11x larger at 8x8 than at 6x6 (reference-energy errors included; the paper states no law) | empirical: 6x6 98.57/99.46/99.81 % at n = 1/10/120; 8x8 96.05/97.90/99.07 % at n = 1/10/108 | 2D Hubbard U = 4t half filling, Slater determinants, spin + space-group projection, variational energy; ours: pair products, frustrated spins, fixed-node grade | arXiv:1408.2567 Sec. III.1 (text; Fig. 3 not inspected) | theory doc item 52: predictions for the pair-product-sum copy test | read (numbers from the text) |
