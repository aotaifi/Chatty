# Design talk (PI + discussion partner, 2026-11-17/18): what the fixed-node walkers contribute to the loop

> **CLOSED 2026-11-18 (PI + discussion partner): walker-likelihood labels for the head, alone or split by scale with f_J.**
> Why closed: (1) [exact, D1 below] the FN energy of a copy error sees only kept-bond differences, so the smooth part f_J misses is cheap;
> (2) [existing 6x6 data, re-derived] label l + 1.307 f_J keeps 98.1% / 96.3% of rounds 1-2 FN gain (fixed sign s2); the 2-4% left is
> re-seen by the next round's f_J; (3) [std] a sampled head's error n_theta 2 tau / N_s does not shrink with the correction, so N_s ~ 1/gain
> (C15 noise law); walkers also miss near-node rows (A23: 0 of 198). Earlier walker refits failed too: B2, C12, C13.
> Per round the walkers are a judge only (E_FN, alpha/c searches); Lanczos and FN gains are stored by algebra; full FN only at the end.
> Reopen only if: at 8x8 an f_J teacher keeps < 80% of a round's gain with the missing part in modes mu > 0.9. Keep as cross-check (lead's (b)).
> Draft TRIED_IDEAS row (for the lead to paste; this session may not edit it):
> | Cxx | Walker-likelihood head (ML fit of p_r = psi'^2 e^r to FN walkers; Pilati 1907.00907-type), alone or split with f_J | 11-18 | paper + 6x6 existing | f_J teacher 98.1/96.3% of gain; D1 identity to 3.6e-15 | CLOSED on paper (smooth part cheap in energy; N_s ~ 1/gain) | docs/theory/2026-11-17_design_talk.md |

On paper only; no run proposed. Notation as STORAGE_PROBLEM.md 'Loop notation'. For the FN-loop lead to pick up; the PI continues the
walker-label line here (theorist mode) and merges if it works.

## Settled in the discussion
1. [exact, std detailed balance] Better QMC updates (plaquette/resonance moves, PT) in the VMC chain change tau_int, not the sampled
   |psi_k|^2: they cut noise, they do not move the loop's fixed point (limsup(E_var - E_0) <= eps/(1 - rho); sampling enters eps only).
   The FN walker has no proposal to improve: its hops are H_FN's own rates |H_xy| psi_T(y)/psi_T(x) (gfmc_pair.py l.3-5). A path-integral
   (reptation) form of exp(-beta H_FN) would admit loop updates; same phi, possibly faster.
2. [own] A Z2 spin liquid gives |psi|^2 no barriers (sectors are locally indistinguishable); a weak VBS at J2 = 0.5 gives weak ones.
   Tempering is already in the code: pool8.py samples |B|^(2 beta), beta = 1, 0.5, 0.25, with PT swaps, for the storage pool only.
3. [read from PLAN/code] Two separate walks per round: the pool walk (Metropolis on |A|^(2 beta)) supplies the x where labels are computed;
   the FN walk supplies E_FN and c only. f_J is one Jacobi step of the FN EQUATION; the FN WALKERS feed nothing into r ('judge only').
   The Lanczos step is computed on the fly at pool points too (label = ln|psi'/A_k| + f_J[psi']).
4. [own] Labels along the FN walk would be free (the walker already evaluates psi' at x's neighbours), but under-cover near-node rows:
   an error eps_x on the small side of a violating bond costs |H_xy| phi_x phi_y eps_x^2, the walk visits x ~ phi_x^2: under-weight
   phi_y/phi_x = e^3..e^7.5 (STORAGE l.224-226). Label size: ln(1/A) appears only inside a log; bounded where A is correctly small
   (ln(phi/A) = ln K_phi - ln(D A + Vs)); large only at wrong dips, where the true correction is that large.

## Open line (PI 11-18): walker-likelihood labels for the smooth part
- [own, linearised] f_J ~ (I - P) u, u = ln R: a mode of P with mu -> 1 (smooth, bulk) gives f_J ~ (1 - mu) u ~ 0; the loop repairs it at
  rate mu per round. The walkers hold the full phi at all scales and it is discarded.
- [std, maximum likelihood] FN walkers land ~ psi' phi = psi'^2 R. Fit the head by L(r) = sum_i r(x_i) - N ln sum_x psi'(x)^2 e^{r(x)};
  optimum e^r = R (full FN ratio, no one-step error), gradient sum_i grad r(x_i) - N <grad r>_{psi'^2 e^r}, no 1/B.
- [conj, ~55%] Split by scale: rough/near-node corrections from f_J on the flattened pool (c <= 1), smooth/bulk corrections from L(r) on
  walker samples. Removes the single-c problem (DESIGN OPEN (i)). Decided on paper + existing data: split exact 6x6 ln(phi/A) into
  P-eigenmodes; if the smooth part carries little of the energy gain, f_J alone suffices.
- Precedent read (sections II-III): Pilati-Inack-Pieri 1907.00907. Fit full RBM P ~ psi_G psi_0 to walkers by CD-1, new guide sqrt(P):
  log error halves per stint. Caveats: sign-free TFIM chain (no node, f > 0 everywhere), N <= 160; KL-trained guide reaches but does not
  beat the SR optimum (Fig. 3); model term needs samples of the model; 1e4 walkers, 1.5e5 samples, 5e4-1e5 steps per stint, 20-50 stints.
- [own] Ours differs: psi'^2 frozen, head only -> full step e^r -> R; model term by reweighting fixed psi'^2 samples,
  <grad r>_{psi'^2 e^r} = <grad r e^r>_{psi'^2} / <e^r>_{psi'^2}, valid while r is small (avoids ~137x Lanczos sampling per step).
- Not shown: that L(r) is well conditioned for a small head; that walker noise at 8x8 is below the round's gain Delta_k.

## Paper steps with the PI (11-18). Notation: M walkers, N_s samples x_i ~ p_W = psi' phi / norm (after projection, with branching);
## R_FN = phi_k/psi'_k (so ln R = ln|psi'_k/A_k| + ln R_FN); p_r = psi'_k^2 e^r / Z; pool y_j ~ A_k^2 (beta = 1 rung), N_p rows.
- Step 1 [std, max likelihood / Gibbs]: L(r) = sum_i r(x_i) - N_s ln[ sum_x psi'_k(x)^2 e^{r(x)} ]; L/N_s -> sum p_W ln p_r + const, maximal at
  p_r = p_W, i.e. e^r ∝ R_FN. -L = N_s KL(p_W || p_r) + const: the plain distance sum (p_W - p_r)^2 was rejected (weights absolute
  probabilities). Correlated samples do not move the maximiser, only the error (N_s -> N_s / 2 tau_int).
- Order in the split (PI 11-18): fit r_smooth by L first, then f_J on A_k e^{r_smooth}, so f_J ~ (I - P) u sees only the remainder.
- Step 2 [std importance sampling; own for the tail]: dL/dtheta = sum_i dr(x_i) - N_s <dr>_{p_r};
  <g>_{p_r} = <omega g>_pool / <omega>_pool, omega(x) = (psi'_k/A_k)^2 e^r = (1 + alpha (E_L(x) - E_k))^2 e^{r(x)}, E_L = (H psi_k)/psi_k.
  Validity: N_eff = (sum omega)^2 / sum omega^2. With r small, omega ~ Lanczos factor squared, fixed per round (computable before the fit).
  Tail [own]: near zeros of psi_k, E_L ~ 1/A_k, so omega ~ 1/A_k^2 and <omega^2>_pool ~ sum c^4 / A_k^2: heavy tail exactly where the
  Lanczos step flips signs (1 + alpha(E_L - E) < 0). Remedy [std, mixture / defensive importance sampling]: use the whole PT pool as the
  proposal, pi_mix = sum_b c_b A^{2 beta_b} / Z_b; then omega <= p_r / (c_b pi_b) for every rung b, so near zeros
  omega ~ A^{-2 beta_min} (A^{-0.5} at beta = 0.25) instead of A^{-2}: tamed, not removed.
  Open number (existing pool, CPU): N_eff / N_p for beta = 1 alone vs the mixture.
- Prior tries (TRIED_IDEAS): B2 raw histogram (4x4, not scalable); C12 whole-network refit to walkers of net + 1 hop (8x8, zero gradient at
  the VMC optimum, identity 5e-9); C13 restricted refit to FN state (4x4 exact, E_FN rises; = SHDMC/Caffarel). None had frozen base,
  algebraic Lanczos part, or the split. [own, not derived] C12's identity need not hold for a NEW head (directions outside the base's tangent).
- Step 3 [std, Fisher information]: -L = -sum_i r(x_i) + N_s ln Z; d ln Z = <dr>_{p_r}, d^2 ln Z = <d^2 r>_{p_r} + Cov_{p_r}(dr, dr).
  At the maximum (p_r = p_W, many samples) the <d^2 r> terms cancel: Hess(-L) = N_s F, F = Cov_{p_r}(dr) (covariance of the head's
  parameter derivatives). Regression loss sum w (r - label)^2 has Gauss-Newton Hess 2 sum w dr dr^T: same Gram structure, but L uses the
  covariance (constant shift of r has zero curvature = free normalisation, harmless) and the weight p_r ~ psi' phi instead of w.
  Ill-conditioned directions = head features active only where p_r is small (near nodes): walkers cannot fix them; the Jacobi loss must
  (step 5). Same F gives the noise: Cov(theta_hat) = 2 tau_int (N_s F)^{-1}.

DOES THE SPLIT (walker-likelihood head for smooth modes + f_J for rough) PAY?, PAPER CHECK (discussion partner, 2026-11-18)
(skill asks for STORAGE_PROBLEM.md; written here because this session may not edit it. Lead: copy if useful.)
Derivation:
 D1 [std, ground-state transform; exact] For H_FN (stoquastic in phi's sign frame) with ground state phi, E_FN, and any chi = phi e^{e}:
    <chi|H_FN - E_FN|chi> = 1/2 sum_{kept x != y} |H_xy| phi_x phi_y (e^{e_x} - e^{e_y})^2.
    The FN-energy cost of a copy error depends ONLY on differences across kept bonds; a constant e costs 0; a smooth e costs little.
 D2 [own, linearised, single fixed P] Error in a P-mode with eigenvalue mu: gain carried by mode ~ (1 - mu)|u_mu|^2; Jacobi label c(1 - mu) u_mu
    leaves cost (1 - mu)(1 - c(1 - mu))^2 |u_mu|^2. Smooth modes (mu -> 1) are the ones f_J misses AND the ones that carry little energy.
    Deciding term: the gain-weighted spectrum of u. The split pays only if u has |u_mu|^2 >> 1/(1 - mu) in smooth modes.
 D3 [std, asymptotic MLE / Cramer-Rao; own application] Walker-likelihood head error: Var_p(delta r) = n_theta 2 tau_int / N_s, independent
    of the size of the correction. Gain of a round ~ |ln R_FN|^2 (energy scale). Needed N_s ~ n_theta 2 tau / |ln R_FN|^2 -> grows as 1/gain
    as the loop converges: the C15 noise law (signal -> 0, noise O(1); OPUS/ASTRA_consensus step4_review). Jacobi labels are deterministic.
Checked: D1 numerically on 5 random stoquastic toys N = 9 (scratchpad dirichlet.py sha 62ed16ad4e10): lhs = rhs to <= 3.6e-15; constant e
 gives <= 2.5e-14; BROKEN version (weight phi_x^2 instead of phi_x phi_y) off by 2-60%: fails as it should. D2 limits: mu = 0, c = 1 ->
 cost 0; mu -> 1 -> cost and gain both -> 0. D3 is textbook. Confidence D1 99%, D2 80% (linearised, one P), D3 85%.
Prior results (existing data, verified from files): exact 6x6, fixed sign s2 (rangelimit_6x6/rounds23/rounds.json; delta_today 11-17 22:08,
 23:18; STORAGE_PROBLEM l.235-259): label a l + c f_J (a 1.015, c 1.307) has D-norm error eps^2 0.0033 (CV 0.0034); applied as teacher it
 keeps (20.9 - 6.568)/(20.9 - 6.29) = 98.1% and (6.568 - 3.320)/(6.568 - 3.194) = 96.3% of rounds 1-2 FN gain (re-derived here).
 c f_J alone, without the Lanczos part l: eps^2 0.852. Moving signs (delta_today 11-18 01:42): c at grid edge, round-2 certificate fails.
 Walker refits B2, C12, C13 (TRIED_IDEAS) failed for other reasons (scaling; zero gradient at VMC optimum; near-node ratios).
Known case: D1 on toys above (exact, plus broken version). 6x6 retention is the known case for D2 at the size we can solve.
Not covered: moving Lanczos signs; a network storing the teacher; 8x8 (gain-weighted spectrum of u unknown there).
Verdict: split [conj 55%] -> ~15%. At 6x6 the smooth part is not where the energy is (D1, D2, 96-98%), and the walker head pays the
 1/gain noise law (D3). Walker-likelihood labels stay useful as an unbiased cross-check only (= lead's option (b), STEP4.md).
Next rung: none proposed for the split. Would reopen it: at 8x8, an f_J teacher keeping < 80% of a round's gain with the missing part in
 modes mu > 0.9 (needs an 8x8 FN reference; no such data yet).
Status: DONE (block 3's 6x6 evidence is the lead's existing data, re-derived; toy check own).

## f_J derivation (sent to the whiteboard session 11-18 for a board panel)
FN eq. (H_xx + V)|phi(x)| - sum_kept |H_xy||phi(y)| = E|phi(x)|, V = Vs/|psi'(x)| -> |phi(x)| = sum_kept|H_xy||phi(y)| / (H_xx - E + Vs/|psi'(x)|)
-> one Jacobi step (phi(y) -> psi'(y) on the right) -> |phi_new(x)|/|psi'(x)| = K/((H_xx - E)|psi'(x)| + Vs) -> f_J = ln of that.
Check: psi' = phi gives f_J = 0. Exact remainder: R_FN(x) = e^{f_J} sum_kept w_xy R_FN(y). Label r_k = ln|1 + alpha(E_L - E_k)| + c f_J.

## Arm H head (11-18, PI + lead via messages)
- PI: the running mean64 head (r = mean_g Re z_g) is a geometric mean: cannot cancel; r* dips to -7 (where 1 + alpha(E_L - E) ~ 0) need a
  spike in all 64 images, while the base makes deep amplitudes by image cancellation (kappa ~ 0.005). Lead agreed (only reason for mean64:
  linear in w_out); counter 60%: one dip feature fires in all images; dips hold 1.9e-5 of the weight. Lead's decider (data rung, CPU):
  retention_N of A_0 e^{max(r*, -c)}, c = 0.5..4: >= 0.9 at c = 1 -> mean64 stands; < 0.5 at c = 2 -> sum head + relative-square loss.
- Suggestion sent to the lead (its call, ~50%, not paper-checked): linear-amplitude mean head A_1 = A_0 |h|, h = mean_g w_out.feature_g,
  loss ((h - T)/T)^2: linear in w_out AND can cancel; prices: false zeros of h, fixed weight ~1/T^2 at deep rows. Cf. STORAGE issue 1
  'linear-zero output ... untested'.

## Ratio-output network (PI idea, 2026-11-19, not yet passed to the lead)
Idea: round k's network reads only quantities at x and outputs r_k(x) AND the 50 bond log-ratios
d_b(x) ~ r_k(y_b) - r_k(x). Round k+1 reads d_b(x) directly, never evaluates the net at y: one pass per round, no nesting.
Pro: trains directly on bond-to-bond changes, which is what the energy error is made of (Dirichlet identity above).
Caveats: (1) d_b(x) depends on the state around y_b (two hops from x), which the net does not see: it must predict it -
the same gap as the lead's flat-cost round 2. (2) d_b(x) need not equal r(y_b)-r(x) evaluated at y_b: no single
wavefunction, no variational bound unless the mismatch is small; measure it.
Decision rule: pass to the lead only if its WORD-MOMENT check (STORAGE_PROBLEM l.1017) finds round 2 needs two-hop
inputs (L1 q_2 < 0.85, L2 >= 0.85): then the ratio output is the cheaper way to supply the two-hop part. Not in TRIED_IDEAS.
Update 11:40: word-moment fit q_2 L1 0.320, L2 0.591, L2+ 0.747 (delta_today 11:12, grade.json): rule not met (L2 < 0.85).
Not passed. Lead now runs CAPACITY CALIBRATION (cubic vs ratnet on round 1). New rule: pass the ratio-output idea if that
check lands in its branch "cubic adequate -> round 2 needs inputs beyond length 2" (then it is the cheaper way to supply them).
Update 13:58 (CAPACITY CALIBRATION, RESULT): same cubic on B's length-2 moments keeps 0.949 of round 1, 0.59 of round 2.
Decision: NOT passed, rule withdrawn. Reason: run at flat cost, the ratio outputs at x are themselves a function of the same
local inputs at x (spins + B's nearby ratios), so the idea sits inside the class the lead just showed cannot hold round 2;
it would have to rebuild B two more hops out, the job spins-only nets failed (<= 0.33). My 11:40 rule ("cheaper way to
supply the missing information") was wrong: predicting ratios adds no information beyond the inputs.
Open caveat (lead's): pooled moments + cubic, not per-bond tokens + network; 6x6 only.
