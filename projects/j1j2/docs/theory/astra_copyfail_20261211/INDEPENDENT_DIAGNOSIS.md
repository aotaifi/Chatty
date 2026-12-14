# Independent diagnosis, recorded before reading the lead's theory items 52–56 or STORAGE_PROBLEM.md

2026-12-11. Sources at this stage: the supplied brief, required instructions, raw JSON in `ppsum_6x6`, `ppsum_8x8_fitK`, `r8x8_poor/round2`, and result-tag searches in `delta_today.md`. The latter include contemporaneous interpretations, so this is not a completely blinded review. The requested theory items and storage account have not been opened.

## Provisional conclusions

1. Two distinguishable mechanisms, with a possible common nodal amplifier. Round 2 introduces a commutator term which round 1's inputs need not approximate well. The three-term fit introduces large errors on rare configurations relative to its sampling reference. Neither observed failure proves an intrinsic fixed-cost impossibility.

2. Write the fixed base as b, the first copy as b f, and R_b(x,y)=b(y)/b(x). Then, wherever bf is nonzero,

   E_loc[bf](x) = E_loc[b](x) + C_b[f](x)/f(x),

   C_b[f](x) = sum_y H_xy R_b(x,y) [f(y)-f(x)] = [H,M_f]b(x)/b(x).

   This is the new term. It depends on the correction at neighbours, hence generally on the base two exchanges away. However, an evaluation dependency is not an information-theoretic lower bound: the existing inputs may encode the configuration injectively or admit a compressed representation. Finite network capacity, training, and sampling must be distinguished from actual missing information.

3. If z is the input, the population squared-error floor over arbitrary functions of z is E Var(d_2|z). For a specific linear/tangent approximation space V the floor is ||(I-P_V)d_2||². Neither floor has yet been supplied. The round-2 raw file gives train RMS 0.01695 and held-out RMS 0.02203, versus target held-out RMS 0.02530; regularisation variants all perform poorly. This implicates more than a shrinking denominator, but does not prove a function-class lower bound.

4. The round-2 reported 0.24 is a norm-based prediction, 1-eps² = 0.24216, not a measured energy-retention or fixed-node result. No round-2 fixed-node grade was completed. The record's good sampling-weight ESS does not bound the tail of the squared correction residual.

5. For reference K with full support and q=K²/||K||², r=S/K:

   Var_q(r) = ||S-cK||²/||K||², c=<K,S>/||K||².

   Thus population ratio variance is a legitimate amplitude-space discrepancy; the denominator cancels. Its Monte Carlo second-moment estimator instead has variance proportional to sum_x S(x)^4/K(x)^2. Near a zero of K which S does not share, this can be enormous. The same issue arises for residual-error estimation, with S replaced by the residual.

6. Raw F3 numbers establish tail domination: n=180032, ESS=1506.996, largest normalised squared-ratio weight=0.024441, top-five share=0.038255. These imply an empirical fourth/second-moment ratio near 119.46 and about 90% of the empirical fourth moment in the single heaviest row. Typical-row cancellation is not the measured cause. Since the three-term family contains the one-term family, increasing T cannot worsen the best population fit; its observed worsening is a selection/generalisation/optimisation failure, not a representational impossibility.

7. At exact zeros of the reference, Born samples miss support: a multiplicative finite correction cannot populate them, and a Born-ratio loss cannot see an additive copy there. On a finite spin lattice, near-zero amplitudes do not imply an actual divergent population moment. A continuum nodal power law requires extra assumptions and should not be asserted as a measured lattice law.

8. F2 defeats a universal 'second round cannot be compressed' claim. Round 1 has a special exact five-term representation, numerically confirmed in known.json. Fixed-T round 3 still has substantial norm loss (keep_norm=0.5944) while retaining 0.8504 of the variational gain. Its class demonstrably contains states far below the round-3 energy: direct ground-state fits with T=5 reach relative error 8.89e-6 and 1.33e-5. This is an upper bound on the class optimum, not its determination. Full-space grading protects this result from an undetected held-out tail. It does not show that nodes or commutators are absent at 6x6, nor establish the reason for the size difference.

9. For repeated copies, the relevant issue is whether the error introduced by each projection remains small relative to the useful improvement, including its propagation by subsequent steps. A uniform positive capture of the energy-gradient direction permits repeated descent at fixed dimension; a nonzero normal residual at a constrained stationary point gives stagnation. Function-evaluation cost alone proves neither situation.

10. Variational and fixed-node energies must stay separate. Norm residuals and Krylov variational optimality do not imply fixed-node ordering. A sharp scalar separator for the actual objective is the fixed-node energy penalty of copying divided by that same round's exact fixed-node gain, wherever the latter is positive. Its long-round, size-dependent behaviour is not determined by the supplied data.

No new method is proposed in this diagnosis.
