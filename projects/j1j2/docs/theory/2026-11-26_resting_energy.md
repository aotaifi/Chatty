# Resting energy of the complete loop (FN-lead, 2026-11-26; paper, rung 1; account for PLAN.md 'LEAD AND OPEN QUESTION')
Notation: guide g = S A; e(S,A) = E_FN[S A] - E_0 per site; chamber floor c(S) = inf_A e(S,A); amplitude excess x(S,A) = e - c >= 0.
One full round = sign step T[S,A] = sgn(1 + alpha(E_L - E)) then amplitude round(s) at the new sign, each stored by a copy.

(1) [exact] e = c + x, and a copy (S^, A^) of a target (S', A') costs  e(S^,A^) - e(S',A') = [e(S^,A^) - e(S',A^)] + [e(S',A^) - e(S',A')] = sigma + tau_A
    (telescoping; sigma = sign copy tax graded at the stored amplitude, tau_A = amplitude copy tax at the target sign; board 24 and board 5 bound them).
(2) [cond: linear regime near the rest point] amplitude round at fixed sign: x' = rho_A x + tau_A, with tau_A = (1 - q) G + f_A, G = (1 - rho_A) x the exact
    round gain, q the kept share of the correction (M-R: tax/gain = eps^2) and f_A the part of the copy error that does not scale with the correction
    (reach floor, NNd7/NNp1). Hence x' = [1 - q(1 - rho_A)] x + f_A,  x* = f_A / (q (1 - rho_A)).
    Consequence [exact given (2)]: a constant kept share q < 1 alone never makes a floor, it only slows the chain; the floor is f_A. The measured fall of q_k
    after round 6 is f_A meeting a shrinking G, as the amplitude lead diagnosed.
(3) [conj, 60%; closure, form to be checked against signdepth/result.json when the job ends] sign step: c' = rho_S c + kappa x + sigma.
    rho_S = contraction of the exact step at exact amplitude; kappa x = mis-flips caused by amplitude ratio errors in E_L.
    From the UNFINISHED depth test's log lines (job 18227574, s2 start, graded at |psi0|, c(s2) taken as E_FN[s2 |psi0|] 1.494e-6; not yet re-read from result.json):
      exact amplitude: c' 3.6e-9  -> rho_S ~ 0.0024
      A_0: x 1.94e-5 -> c' 2.685e-6 -> kappa 0.138;   A_2: x 1.83e-6 -> c' 3.70e-7 -> kappa 0.20
    Prediction that can fail (third point, same file): E_FN[s2 A_6] - 1.494e-6 = x(A_6) in 0.43-0.62e-6 (from c' 8.6e-8), i.e. E_FN[s2 A_6] 1.9-2.1e-6.
    Not valid far from the exact sign: at the Marshall start |psi0| is a poor amplitude for the chamber (E_FN[M |psi0|] 4.75e-3 > E_FN[M A_2] 1.54e-3).
(4) [exact given (2),(3)] rest point:  x* = f_A/(q(1 - rho_A)),  c* = (kappa x* + sigma)/(1 - rho_S),
      E_rest - E_0 = sigma/(1 - rho_S) + [1 + kappa/(1 - rho_S)] x*  ~  sigma + (1 + kappa) x*      (rho_S << 1).
Readings:
 A. The sign copy tax enters ONCE, unamplified: an exact sign step forgets the previous sign's errors (rho_S ~ 0), so sign copy errors do not accumulate over
    rounds. The only sign number that matters is the terminal sigma measured in FN energy; a per-round kept-share bar on the sign copy is not needed.
 B. The stall of the chained sign copy at round 3 (G_4 ~ R_3; round 4 adds -6.4(6.2)e-6, PLAN_sign STEP 17) is this rest point, c* = sigma, not a new failure:
    more rounds cannot lower it, a smaller sigma does, one for one.
 C. Amplitude depth matters for the sign step only through kappa x: a surcharge of ~15-20% on the amplitude excess. Shallow rounds are enough for the sign step
    whenever x is already small against sigma.
 D. Bar at 8x8: with sigma 6.1(1.6)e-5 (CF vs sgn(M1)) and x* of order 1e-5, the rest point is sigma-dominated. To end a margin m below the baseline the copy
    needs sigma <= e_base - c_target - (1 + kappa) x* - m: a factor of ~3 below today's sigma, not orders of magnitude. Open numbers at 8x8: c_target (value of the
    exact sign-step target against sgn(M1)) and x*.
Not covered: the jump of x when the sign changes (the old amplitude is not adapted to the new chamber; TEST X), which affects the path, not the rest point;
kappa's constancy beyond two points; rho_A, q, f_A at 8x8 (measured at 6x6 only).
Limit on (3) (sign lead, 11-26, PLAN_sign 'FN-LEAD QUESTIONS'): two exact deep sign steps raised E_FN by ~2 sigma at 8x8 (G(-5) +6.4(3.5)e-6, T-NODE +8.0(4.1)e-6);
rho_S ~ 0 is claimed only at good amplitude and not for deep rows. Nothing in the sign records grew over rounds (gaps 5.96e-4, 9.6e-5, 6.7e-5, round 4 -0.6(0.6)e-5).

## Depth test read against the account (FN-lead 11-26 20:00; runs/j1j2/consol_6x6/signdepth/result.json, job 18227574, numbers re-read by me)
PI's rule: NOT met (Marshall: T_2 vs T_6 gain 4.177e-3 vs 4.160e-3 at |psi0|, energy-weighted agreement 0.983; s2: 1.123e-6 vs 1.407e-6, agreement 0.823).
(5) [measured, corrects the picture behind (3)] a sign step is best graded, and best used, with the amplitude it was computed from:
    s2, graded at A_2^S (E_FN[s2 A_2] 3.320e-6): step from A_2 gains 0.515e-6, from A_6 0.493e-6, from chi_6 0.514e-6, from the exact |psi0| only 0.145e-6.
    Marshall, graded at |psi0|: step from A_2 gains 4.18e-3, from A_6 4.16e-3, from the exact |psi0| only 1.88e-3 (precision against the oracle flips 0.50, gain 2.2x).
    So the oracle amplitude is not the best input for the sign step. Mechanism [conj, 70%]: rounds at a fixed sign suppress the amplitude on wrong-sign rows
    (|psi0|^2-weighted dip -0.37 -> -1.10 -> -4.22 at s2 for rounds 0, 2, 6; -0.05 -> -3.17 -> -5.53 from Marshall), E_L ~ 1/A grows there, and the step flips exactly
    those rows. The amplitude round is the detector of wrong signs and the sign step the actuator. The chamber wall is what the loop uses, not what stops it.
(6) Closure (3) near s2: kappa 0.138 (A_0), 0.20 (A_2) stand as read from result.json. Third point (E_FN[s2 A_6] predicted 1.9-2.1e-6) NOT in the file: asked of the
    amplitude lead, with E_FN[s2 chi_6] and E_FN[s2 h1]. Closure (3) fails far from the exact sign, as flagged: from Marshall the exact amplitude is the worst input.
(7) Regimes of E_rest = sigma + (1 + kappa) x*: at 6x6 near s2 the amplitude excess is the larger term (E_FN[s2 A_2] 3.32e-6 against 1.49e-6 at the exact amplitude,
    sign copies 0.42-0.88e-6); at 8x8 sigma 6.1e-5 is. Both leads' terms are live; which dominates depends on the size.
PREDICTION registered now, for the first complete exact cycle with a stored amplitude (rung 2, to be asked for no earlier than next turn): start chi_6 at s2,
    sign step T = T[s2, chi_6], then exact amplitude rounds at T from chi_6. E_FN[T |psi0|] = 1.52e-7 bounds the new chamber floor, so the rounds should pass
    below the s2 chain's rest (N* ~1.05e-6, floor of the cheap copies 1.07e-6) within two rounds: N after round 2 at T <= 0.8e-6 (60%). Kill of the coupling idea
    at 6x6: N stays >= 1.0e-6 after three rounds at T (then the s2 rest was not the sign's doing).

## PI idea 11-26: copy from the walkers instead of from the ratios (recorded, not yet derived)
Two separate things. (i) Walkers as LABELS (phi/psi_T by walker weights or forward walking): Test W, 6x6, pointwise labels 20-70x noisier than one round's correction
(PLAN.md 'TEST W RESULT', pfaffian_w/w_result.json); closed for pointwise labels only. (ii) Walkers as the TRAINING ROWS, labels still exact from the ratio formula:
not tried for either copy. [conj, 55%] It changes the term my pushback named: the fit weight would be the walker residence weight, where E_FN responds, instead
of Born weight (sign proxy realised 0.30 of its first-order gain, PLAN_sign STEP-BACK 8; amplitude target weight 2e-5 'never drawn from |B|^2', PLAN.md task card).
To derive before any test: E_FN's first-order response to a copy error as a sum over the FN mixed distribution (Hellmann-Feynman, board 10: weights chi*^2, not phi^2),
and the ratio of that weight to the Born weight per decade, from the walker histogram already on disk (sign_bad/whist/hist.json, STEP 16: ratio ~1 per decade there).

## Third point: closure (3) REFUTED as written (FN-lead 11-26 20:45; amp lead's values from existing grade files, paths in delta_today)
E_FN[s2 A_k], alpha 0, 1e-6/site: A_2 3.320, A_3 2.156, A_4 1.636, A_5 1.315, A_6 1.117; chi_6 1.761; h1 2.327. Predicted E_FN[s2 A_6] 1.9-2.1: MISSED by 0.8.
Failing term: I measured the amplitude excess x from E_FN[s2 |psi0|] = 1.494e-6 as if it were the chamber floor c(s2). It is not: A_6 is already below it.
The floor is reached by wall-adapted amplitudes, not by |psi0|. Aitken on the chain (differences 1.164, 0.520, 0.321, 0.198; ratio 0.617 twice) gives
c(s2) ~ 0.80e-6 [extrapolated, unvalidated; record: s_G-type floor <= 0.83e-6, compress_6x6 0.9e-6].
With c(s2) 0.80: kappa = c'/x = 0.134 (A_0), 0.147 (A_2), 0.27 (A_6), 0.158 (chi_6), 0.077 (h1): not a constant, and h1 (higher E_FN than chi_6) gives the better sign.
So 'mis-flips proportional to the FN excess' is wrong; reading C's '15-20% surcharge' is WITHDRAWN. The step is the sign of the Lanczos factor, and the copies
order correctly by the Lanczos-graded N (h1 1.098 < chi_6 1.350; residuals 1.18e-7 < 1.52e-7): the right variable for the sign step is the quality of E_L on the
flip rows, not E_FN. [open, to derive: residual after the step as a function of the E_L error on rows with |1 + alpha(E_L - E)| small.]
What stands: (1), (2), (4) with the kappa term replaced by an unknown g(amplitude) >= 0 that is small at 6x6 (<= 1.5e-7 for every round-6 input), and readings A, B:
the sign copy tax enters once. What the miss adds: the fixed-s2 chain rests near 0.80e-6 whatever the copy does, so below that only a sign step helps.
The registered cycle prediction (N <= 0.8e-6 within two rounds at T) therefore tests exactly whether the step opens a lower chamber. Asked of the amp lead 11-26 20:45.
Walker rows, sign side (sign lead 11-26): not expected to change R. Walker/Born ~1 per decade (STEP 16), CF misses 45% of flips on its own training rows (input is
missing, not rows), energy-weighted rows gave -1.8(1.6)% (T-GROW O). My 55% -> 15% for the sign copy. Amplitude side still open (target weight 2e-5 under |B|^2).

## Sign-step residual law (paper + exact 6x6, 2026-11-26 23:00)
Files: `/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/signdepth_paper/` (`table.py`, `pass2_M.json`, `pass2_s2.json`); numbers re-read by FN-lead.

(8) R_k = E_FN[T[s2,A_k]|psi0|] - E0 ~ R* + kappa D1_k,  D1_k = (1/N) sum_{x in F_k xor F*} e*_x,
    e*_x = -4 T*_x a_x sum_{y!=x} H_xy T*_y a_y / |a|^2  (a=|psi0|, T* = oracle step, F = flip set).
    Measured R vs D1 (1e-6/site): A_0 2.685/3.169, A_2 0.370/0.405, A_6 0.0865/0.0895, chi_6 0.152/0.162, h1 0.118/0.124; kappa 0.85-0.93 [measured, not derived]; Spearman +1.00 (6 inputs). Fails: input FN energy (+0.89), mu2 (+0.37), wall dip (+0.03).
    Meaning: the residual is the energy mass of rows where the E_L error crosses the flip threshold in the damaging direction; error size alone does not count.

(9) Guide S|psi0|rho, rho=r on wrong rows W, 1 elsewhere [exact, uses only H psi0 = E0 psi0]:
    wrong row:   E_L - E0 = (1+1/r) B_x,  B_x = -sum_{y notin W} H_xy psi0_y/psi0_x  -> fixed if B_x > theta r/(1+r)
    correct row: E_L - E0 = (1+r) C_x,    C_x = -sum_{y in W} H_xy psi0_y/psi0_x    -> broken if C_x > theta/(1+r)
    theta = 1/|alpha| + E - E0. Suppressing wrong rows lowers the bar to fix and raises the bar to break.
    Exact r-scan, E_var[T|psi0|]-E0: Marshall (1e-3/site) r=1 5.66, 0.3 0.845, 0.1 0.484, 0.03 0.397, 0.003 0.361; s2 (1e-9/site) 3.79, 0.79, 0.51, 0.48, 0.43.
    Floor of one step: wrong rows with B_x <= 0 (interior of wrong domains).
    Not checked: FN grade of the r-scan (only E_var), non-uniform r.

Consequence [conj 45%]: the amplitude handed to the sign step should be MORE wall-suppressed than the one that is best for the energy. Oracle-free knob: over-relax only the sign step's input, A_gamma = G exp(gamma f_J[G]), gamma > 1.307.
PREDICTION (registered before the run): at 6x6 exact, s2 start, residual E_FN[T[s2,A_gamma]|psi0|] has its minimum at gamma in [2,3]; from A_2 it falls from 0.370e-6 to <= 0.25e-6.
KILL: no gamma in {2,3,4} beats gamma=1.307 by more than 10% from either A_2 or A_6. If killed: the FN dip is not aligned with W (it suppresses correct rows near walls too, raising C-type breaks); the term to change is then the one-sided weighting, not the depth.

## First complete cycle: PASS at exact level (2026-11-26 23:40)
File: `/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/cycle1/result.json` (md5 4af5e600), re-read by FN-lead. N at best alpha, 1e-6/site, rounds 0-3:
A (chi_6, T[s2,chi_6], wrong weight w=1.16e-7): 0.951, 0.603, 0.452, 0.373
B (chi_6, s2, w=1.23e-6):                        1.375, 1.098, 1.021, 0.958
C (s2 + random flips, w=2.57e-6):                2.161, 1.860, 1.729, 1.640
D (A_6, T[s2,A_6], w=6.6e-8):                    0.690, 0.452, 0.372, 0.311
Registered line (A <= 0.8e-6 within two rounds): met at round 1. Sub-prediction "A worse than B at alpha=0 in round 1" MISSED (0.807 vs 1.262): the step's sign needs no re-adaptation of the amplitude before it pays.
(10) Three arms from the same start: N_3 ~ 0.31e-6 + 0.52 w  (A 0.37/0.373, B 0.95/0.958, C 1.65/1.640). [3 points; B and C share s2, so only A is independent.] The resting energy after three rounds is linear in the sign's wrong weight w; w is the number the stored sign must deliver.

NEXT, registered before the run: same cycle with stored pieces, start chi_6, three rounds.
 S-amp: exact T, stored amplitude rounds. Prediction: N_3 <= 0.60e-6 (60%).
 S-sign: stored copy of T[s2,chi_6], exact amplitude rounds. By (10) it beats B only if its w < 1.23e-6, i.e. it keeps >= ~90% of the flip weight between s2 and T. Prediction: current CF copy does NOT (55%).
 S-both: pass = N_3 < 0.958e-6 (below the fixed-sign control). Kill for "stored complete loop at 6x6": S-both >= 0.958e-6 with the best available sign copy; diagnosis then goes through w and (8).

## Sign copy: per-bond remedy killed (sign lead STEP 20, commit cf72d68; 2026-11-27 00:00)
Train flip miss 0.24 -> 0.000 with plain BCE; held-out flip miss at chance (0.47-0.53 +-0.08, 36 roots) for all arms; held-out parts R^2 <= 0.1. The failure is generalisation on flip rows, not gradient. Literature remedy 1 withdrawn.
Open, registered before the data: learning curve at 6x6 (held-out flip miss and w vs number of train flip roots, exact enumeration). FN-lead guess: flat at chance (60%) -> only gate / ratio-input routes remain; falling -> targeted flip-row sampler at 8x8.

## Gamma scan RESULT (2026-11-27 00:30; `runs/j1j2/consol_6x6/gammascan/result.json`, md5 762926d4, known cases checked by FN-lead)
R = E_FN[T[s2,A_gamma]|psi0|]-E0, 1e-6/site, gamma = 0 / 1.307 / 2 / 3 / 4 / -2:
k=2: 0.418 / 0.370 / 0.342 / 0.298 / 0.262 / 0.469     k=6: 0.091 / 0.0865 / 0.0860 / 0.0863 / 0.0892 / 0.128
Kill not fired (k=2: -29% at gamma=4, still falling). Prediction "minimum in [2,3]" WRONG at k=2 (monotone to 4), "R(A_2) <= 0.25" missed (0.262). At k=6 flat: a converged fixed-node amplitude is already wall-adapted, so over-relaxation only speeds early rounds; it does not lower the floor.
r-scan under the FN grade: T(r=0.03) from Marshall 2.76e-4 (A_2 arm 5.74e-4), from s2 4.6e-10: eq (9) holds under FN, conjecture confirmed.
Status: side result, off the critical path (the block is the stored sign). Not pursued further now; cheapest follow-up if wanted: gamma 6, 8 at k=2 and gamma=4 used in round 1 of the cycle.

## 8x8: gated sign copy lowers the FN energy (sign lead STEP 18b; 2026-11-27 01:00)
`/project/theorie/a/A.Otaifi/runs/j1j2/sign_bad/branched/cfgate_vs_cf/result.json` (job 18215513), re-read by FN-lead: Delta(cfgate(2,-5) - CF) = -2.57(0.41)e-5/site, 12/12 pairs negative, error from pair scatter (pairs branch from one parent chain). Half-window means -2.40(58) and -2.73(62)e-5: no drift inside the measurement.
sigma 6.1(1.6) -> 3.5(1.7)e-5 [derived, assumes direct subtraction; the two errors are not independent of the shared CF baseline]. Cost 2.35x. Realized 0.31(5) of the first-order 8.22e-5.
Reading: the stored sign is still ABOVE sgn(M1) by 3.5(1.7)e-5, so at 8x8 the stored loop does not yet beat the baseline; (2,-6) is predicted to add only 0.2e-5 for +0.5x cost, so the gate family alone saturates near sigma/2. The missing factor has to come from STEP 22's answer (learnable with more flip rows, or ratio input).

## Step back (2026-11-27 01:30): two sign-copy routes closed (per-bond targets; ungated ratio input, t2/t1 = 57-71 vs bar 5.5, job 18230995)
- Tool that makes it minutes: the 6x6 exact flip learning curve (STEP 22, running).
- Who met this form: sign of a frustrated wavefunction learned from a subset, Westerhout et al. arXiv:1907.08186 [from memory, not re-read]: networks fit the training signs and fail to generalise near J2/J1 = 0.5 until the training fraction is large. Consistent with STEP 20.
- Switch of question, not of method: stop asking the copy to carry the step. Gate with sgn(M1) fallback: exact one-step sign on gated rows, sgn(M1) elsewhere, step computed with the fixed-node-adapted amplitude (eq 9), FN-graded against sgn(M1) itself.
  HYPOTHESIS [45%]: Delta(gate - M1) <= -1.0e-5/site with the adapted amplitude; zero or positive with |M1| (60%), which would explain the two earlier records that raised E_FN (G(-5), T-NODE).
  KILL: adapted arm Delta >= 0 within error. Sent to the sign lead with a records check first.

## 6x6 stored copy of one sign step meets the bar (sign lead STEP 21; 2026-11-27 03:20)
`/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/signcopy/result.json`, read by FN-lead: seeds w = 6.61e-7, 7.00e-7; two-seed average 5.74e-7 [sign lead's grade; the average arm not re-read by me] vs bar 1.23e-6 (s2) and 1.16e-7 (exact T). Error mostly false flips (4.2e-7) not missed flips (0.9e-7), all in decades <= -11.
My prediction "the current copy does not beat s2 (55%)" MISSED.
Registered from eq (10) before the cycle arm runs: S-sign N_3 ~ 0.31 + 0.52*0.574 = 0.61e-6 (band 0.55-0.70), below the fixed-sign 0.958e-6.
Not shown: generalisation. The copy was fit with the full 6x6 table available; whether it transfers to 8x8, where only sampled rows exist, is STEP 22's curve.

## S-sign RESULT: eq (10) REFUTED (2026-11-27 11:30; `runs/j1j2/consol_6x6/cycle2_ssign/result.json`, md5 e11fb334, read by FN-lead)
Stored sign (w 5.74e-7), exact amplitude rounds: N = 1.366, 1.056, 0.971, 0.901e-6 (rounds 0-3). Predicted 0.61 (0.55-0.70): missed by +0.29e-6. Passes the 0.958 bar by 6% only; tracks the fixed-sign arm B (ratio 0.94-0.99), best alpha -> 0 from round 2.
Diagnosis (equation): eq (10) used the psi0^2 weight of wrong rows. Eq (8) already said the cost of a wrong row is e*_x = -4 T*_x a_x sum_y H_xy T*_y a_y / |a|^2, linear in a_x times its neighbours, not a_x^2. The copy's false flips sit in decades <= -11: negligible in psi0^2, not in e*. (10) had one independent point and I relied on it; the term to change is the weight in the copy's loss and in the bar: energy cost e*_x, not psi0^2.
Amp lead's registered check (xpsi0 run): x = E_FN[S|psi0|]-E0 as the variable, predicted x(avg2) = 1.36e-6. Mine: agree (65%); if x(avg2) ~ 0.7 the cause is in the amplitude adaptation instead.

## Cost of one wrong row: paper step before the xpsi0 data (2026-11-27 12:00)
Wrong sign on row x turns its bonds (x,y) into sign-violating ones. Standard fixed-node H: the off-diagonal -|H_xy| is removed and V_sf(x) = sum_y |H_xy| a_y/a_x, V_sf(y) += |H_xy| a_x/a_y are added (guide amplitude a).
At fixed amplitude: dE = sum_y [2|H_xy| a_x a_y (lost bonding) + a_x^2 |H_xy| a_y/a_x + a_y^2 |H_xy| a_x/a_y] = 4 sum_y |H_xy| a_x a_y = e*_x (D1).
After the FN state relaxes its weight on x to 0: the x-diagonal term drops, leaving ~3 sum_y |H_xy| a_x a_y. Still linear in a_x.
So with this H_FN I do not get the amp lead's D2 = sum_y |H_xy|(a_x+a_y)^2 or D3 = sum_y |H_xy| a_y^2 (their paper step, STORAGE S-sign block, c120436); D3 would need a penalty at y that does not vanish with a_x.
PREDICTION before the data: x tracks D1 with slope 0.75-0.95, not D3 (55%). If D1(avg2) is far below the measured x, either the code's H_FN differs from the form above or the loss is in the amplitude adaptation; then that is the next thing to read, not a new metric.

## 6x6 learning curve of a stored sign step (sign lead STEP 22; 2026-11-27 12:30)
`/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/flipcurve/curve.md`, read by FN-lead. Held flip miss by weight: 0.934 (n=100), 0.064 (300), 0.038 (1k), 0.025 (10k), 0.022 (100k), 0.017 (all); shuffled control 1.000 at every n. Held false flips by weight stay at 0.32-0.70 and the deployed table has w = 0.02-0.2 (s2: 1.2e-6): the net flips heavy rows it never saw (keeps capped at 20 per flip, none in decades -9..-4).
My guess "(b) flat at chance, 60%" MISSED for the flips that carry weight. Reading: configuration-only learning of the flips works with >= 10k flip roots; the failure is the law of the training rows. 8x8 had 130 flip roots.
NEXT (sign lead): 6x6 with keeps from the Born law over all decades plus flip rows; pass = deployed w < 1.23e-6 with the threshold set on training rows. Then the same law at 8x8 with >= 10k flip roots from a targeted walk, FN-graded. This is the PI's "train on walker rows" idea plus the flip rows.

## Reading: Kairon & Clark arXiv:2609.16308 (read in text by FN-lead, 2026-11-27) and what it changes
Their map: psi_{k+1} = T(psi_k) = ground state of the lattice fixed-node Hamiltonian F(psi_k). Our amplitude round is an approximate T.
Proved (exact T, finite space, unique full-support ground state): (i) E_{k+1} <= E_FN,k <= E_k; (ii) fixed points are eigenstates of H or of a principal submatrix H_SS; (iii) in the ground-state sign chamber every wall is repulsive and the iteration converges to the exact ground state (Thm 1, needs irreducible F and uniformly interior iterates); (iv) in a wrong chamber the iteration drives selected amplitudes to zero ("support collapse"); (v) a one-component wall that attracts from one side repels from the other (kappa_sigma kappa_-sigma = 1).
Numerics there (L<=14 chains, 8-site strip): 48 of 49 collapsed configurations carry the wrong sign relative to the ground state.
What it explains of ours: fixed-s2 chain descends and stalls (i, iv); wall dips deepen with rounds (iv); a sign step works with the adapted amplitude because the wrong rows are the collapsed ones (iv -> our eq 9 with r -> 0); "amplitude round = detector, sign step = actuator" is (iv)+(v).
What it gives the PI's question "inside the right chamber, do we flip right configurations?": by (iii) nothing collapses there, so a collapse-triggered sign update is silent in the right chamber. Guarantee holds for exact T only.
NEW HYPOTHESIS [55%]: the gate needs no network. g(x) = 1 where the amplitude round collapses the amplitude, f_J(x) = ln A_{k+1}(x)/A_k(x) < -c; sign on gated rows from the exact step (or simply flipped, by (v)).
PREDICTION before data (6x6, existing tables: s2, psi0, A_0..A_6, f_J): ranking configurations by accumulated collapse ln A_6/A_0, the e*-weighted AUC for wrong-vs-right sign of s2 is > 0.9 (60%); under T[s2,chi_6] (cycle1 arm A) the collapsed e*-mass is at least 3x smaller than under s2 (60%).
KILL: AUC < 0.7: one-shot approximate rounds do not show the collapse cleanly; then the detector needs more rounds or the exact step's E_L, not f_J.
Not covered by the paper: sampled walkers, approximate projection, stored networks (they state this as open). Wang-He-Lu arXiv:2502.01264 (read in text): plain cross-entropy on |psi_trg|^2 samples, sign accuracy 91.2% at 10x10 p=1; no weighting, no oracle; nothing to adopt beyond the warning that later steps have noisier targets.

## Collapse check RESULT (amp lead, job 18238556, `runs/j1j2/consol_6x6/collapse/result.json` md5 8bf06323; block read by FN-lead in STORAGE_PROBLEM l.1814, result file not re-opened)
One round's f_J[G_6] separates s2-wrong from s2-right rows: AUC 0.99993 (psi0^2 weight), 0.994 (neighbour weight D3); after one early round f_J[G_2] 0.992 / 0.951. Shuffle within decades -> 0.42-0.55: the signal is not "small amplitude". Gate at the cut equal to the wrong weight: precision = recall = 0.893 (psi0^2), 0.645 (D3).
My registered metric was flawed: e*_x is negative on wrong rows, so the e*-weighted AUC is void; on the meaningful weights the line passes and the kill (0.7) is far. Mass ratio s2/T at matched depth: 8.7 (psi0^2), 1.4 (D3): the ">= 3x" claim holds on one weight only.
In-loop test registered by the amp lead (their block "GATE SIGN IN THE CYCLE"): sign = s2 flipped where f_J < -c, no network, no exact step; arms G6 (upper bound) and Gchi (what the stored loop has); kill Gchi N_3 >= 0.90e-6; objective margin N_3 <= 0.665e-6.

## Collapse gate in the loop: RESULT (2026-11-27 14:10)

Source: `runs/j1j2/consol_6x6/cycle3_gate/result.json` md5 75d0899d (jobs 18240405, 18240752, 18240753), read by me.
N_3 (1e-6/site): G6 (gate from the exact chain's f_J) 0.534, margin 0.665 MET, in my band; Gchi (gate from one
round on the stored amplitude) 1.736, kill (>= 0.90) FIRES. References: A 0.373, B 0.958, S 0.901.

Diagnosis (before any verdict on the route). The gate is the cut f_J < -c with c = 0.0088. On the stored amplitude
f_J = (node suppression) + (correction of the copy's own amplitude error). The second term has unweighted spread
0.016 on right-sign rows (0.004 on the exact chain), larger than c. So the cut flips 1.43e6 rows instead of 4.8e5:
recall 0.89 but precision 0.35 by psi0^2 weight, and the sign's wrong weight rises to 2.20e-6 (s2: 1.23e-6).
Failing term: the amplitude-copy error inside f_J, compared against a 0.9% threshold.

The same file holds a rule that does not have this term: R1, flip where the sign-violating neighbour sum exceeds
the sign-keeping one (VA > SK), an O(1) comparison. On the stored amplitude: precision 0.991, recall 0.927
(psi0^2), 0.903 / 0.602 (D3); on the exact chain 0.988 / 0.938. Its sign would have wrong weight about 1.0e-7 [derived:
1.2265e-6 x 0.073 + 1.147e-6 x 0.009], below the exact step's 1.16e-7.

Prediction (registered before the run): fixed sign = s2 flipped by R1 on the stored amplitude, three rounds:
N_3 in 0.42-0.55e-6 (50%). Kill: N_3 >= 0.90e-6. Margin: <= 0.665e-6. Not measured: whether regating every round
helps, and 8x8 (STEP 23 carries R1 there).

## When a sign flip provably lowers E_FN (2026-11-27 14:50, paper step, not yet checked numerically)

Amp lead's point: R1 lowers E_var[S'a], not the ten Haaf E_FN. Sandwich: E_FN[S,a] <= E_var[Sa], equality at the
amplitude fixed point (a = FN ground state of its own H_FN, since <a|H_FN|a> = <a|H|a>). With slack
g = E_var[Sa] - E_FN[S,a] >= 0: E_FN[S',a] <= E_FN[S,a] + g + Delta E_var. A flip set is certified iff
-Delta E_var > g; at g = 0, single-row R1 (B > 0) is the provable rule. Direction only, not size: on a collapsed
row Delta E_var ~ a_x^2 B -> 0. Our three-round arms have g > 0 and sit outside the guarantee.
Prediction for the check on existing tables: arms with -Delta E_var > g end below B; Gchi has Delta E_var > 0.

## Where the loop can stop (2026-11-27 15:20, paper step, exact loop only, not checked numerically)

1. Ten Haaf: H_FN and H have the same local energy on the guide. So at an amplitude fixed point (guide psi = S a
   is the ground state of its own H_FN, energy E): (H psi)_x = E psi_x on every row with psi_x != 0.
2. Hence a fixed point with full support is an exact eigenstate of H. Every other fixed point has collapsed rows
   Z (psi = 0 there): psi is an eigenvector of H restricted to the surviving rows. This is where fixed node alone
   stops, for any imperfect sign (matches Kairon-Clark's support collapse).
3. Reseed a collapsed row x with small amplitude eps and sign sigma: E_var changes by 2 eps sigma (H psi)_x / <psi|psi>
   + O(eps^2). sigma = -sgn (H psi)_x lowers it whenever (H psi)_x != 0; this is R1 in the collapsed limit
   (R1 = give the row the sign its neighbours' sum asks for). By the sandwich E_FN then drops strictly.
4. So the loop "amplitude to fixed point, then R1 on collapsed rows" is stationary only where H psi = E psi on all
   rows: eigenstates of H. Energy is monotone, so from a start below the first excited level of the sector the
   only stopping point is the ground state.
Gaps: (i) exact loop, one certified move at a time; (ii) no rate: the gain per reseed is first order in eps, and the
approach to collapse is only asymptotic, so "stuck" is replaced by "slow"; (iii) with stored networks the copy
error sets a floor the argument does not see; (iv) a monotone sequence converging to a non-stationary point is not
excluded without a continuity argument.
Timing: the certified gain of flipping a wrong row is 4 a_x^2 B(x) and a_x decays every round, so waiting loses
gain; flip as soon as the flag is reliable, every round. Prediction: the arm regated every round ends at or below
the fixed-R1 arm (65%).

## R1 gate in the loop: RESULT (2026-11-27 19:00)

Source: `runs/j1j2/consol_6x6/cycle5_r1/armR1/result_arm.json` md5 55732b2f (job 18244986), read by me. Sign = s2
flipped once by R1 computed from the stored amplitude table (359,588 rows flipped, wrong weight 9.98e-8); no sign
network, no exact-chain input; amplitude rounds exact.
N rounds 0-3 (1e-6/site): 0.946 / 0.594 / 0.448 / 0.368. Exact sign step (arm A): 0.951 / 0.603 / 0.452 / 0.373.
B (no sign step): 0.958 at round 3. Margin 0.665 met; my band 0.42-0.55 missed on the good side (amp lead's
0.38-0.52 also).
Sandwich check at round 0 [derived from the same file]: Delta E_var = 1.664 - 1.995 = -0.331; slack g of s2 =
1.995 - 1.761 = 0.234; -Delta E_var > g, so the flip was certified, and E_FN(alpha=0) fell 1.761 -> 1.419.
Not covered: the gate was evaluated on all rows by enumeration (at 8x8 it is evaluated on walker rows and costs
neighbour evaluations); amplitude rounds were exact, not stored; regated arm still running.

## Stopping indicators over three rounds: prediction missed (2026-11-27 19:25; amp lead's record, not re-read by me)

My prediction (variance and R1-flag weight fall for A and G6, stall for B and Gchi) fails over rounds 0-3: both
fall in every arm (amplitude error dominates and falls under any sign), and in A the variance rises while E_FN
falls. B and S plateau only in rounds 3-6. Open reading [amp lead, 55%]: the plateau height marks a sign's floor;
missing control: a right-sign arm to round 6. Sandwich on existing arms: every certified arm (A, R1) ends below B;
S and G6 are uncertified yet also end below B, so the bound is sufficient, not necessary (as derived).

## R1 regated every round: RESULT (2026-11-27 20:10)

Source: `runs/j1j2/consol_6x6/cycle5_r1/armR1r/result_arm.json` md5 37915cb4 (job 18244987), read by me.
N rounds 0-3 (1e-6/site): 0.946 / 0.594 / 0.441 / 0.359 (fixed R1: 0.368; exact step A: 0.373). The sign's wrong
weight falls round by round: 9.98e-8 -> 9.98e-8 -> 6.01e-8 -> 2.95e-8. Prediction (regated <= fixed, 65%) holds;
the gain in N is small (2.5%) but the sign itself improves 3.4x, as the paper step (flip every round) says.
Exact amplitude rounds; gate on all rows.

## 8x8 one-step sign on gated rows: KILL (2026-11-27 21:20)

Source: `runs/j1j2/sign_bad/branched/step23/B_R1/result.json` md5 a690acb7 (job 18237615), read by me: Delta vs
sgn(M1) = +1.05(0.55)e-6/site, 12 pairs; sign lead's B_M1 +0.59(0.84)e-6, broken control +22(12)e-6 (not re-read).
My registered kill (adapted arm >= 0) fires; my 45% for a gain of 1e-5 was wrong. The two arms' walkers coincide
99.9% of the time, so the gated rows are barely visited.
Hypotheses, not verdicts: (a) 60% the 8x8 network refit loses the suppression signal on low-weight rows (copy
error above signal, the term that killed the f_J gate at 6x6); (b) 25% sgn(M1) is already R1-consistent with its
own amplitude (VMC removes single flips with B > 0), while 6x6 started from s2, which is not; (c) the gated flip
set has -Delta E_var << g, so no test could see it. Decision: sign folded into the stored loop (R1 on each round's
stored amplitude), sign-copy route closed on the sign lead's evidence (STEP 22, 24, CF, tfield); 8x8 loop spend
waits for 6x6 arm C's first round.

## 6x6 loop with nothing exact inside: RESULT (2026-11-28 05:00)

Source: `runs/j1j2/consol_6x6/cycle6f_store/result.json` md5 f5d44545, read by me. Fixed R1 sign, amplitude copied
into the network each round. N rounds 0-3 (1e-6/site): 0.946 / 0.820 / 0.801 / 0.774; exact round from each stored
start: 0.594 / 0.546 / 0.539. Copy loss per round L = 0.226 / 0.256 / 0.235, flat. Between pass (0.665) and kill
(0.90); my band 0.50-0.70 missed. The same copy under s2 lost 0.08 (amp lead's record).
8x8 (sign lead's records, not re-read): the refit amplitude reproduces the round on gated rows with R^2 0.25
(exact 6x6 round ~1); my hypothesis (b) refuted (R1-consistent start still keeps 0.55 of the gain).
Reading: the sign rule is settled at 6x6; the failing term at both sizes is the amplitude copy.
Hypothesis (55%), registered before the splice test: flipped rows and their one-exchange neighbours carry >= 50%
of L, because the round must regrow rows that collapsed under s2 (large positive f_J on low-weight rows). Remedy if
so: compute the regrowth on flagged rows by one local power step, psi_x = -(sum_y H_xy psi_y)/(H_xx - E), instead
of learning it. Kill: loss diffuse (flipped rows < 50% of L).

## Where the copy loses: my hypothesis refuted (2026-11-28; amp lead's record c6_where/result.json 38a54ec1, not re-read)

Flipped rows plus one-exchange neighbours carry 43% of L_0 (bar >= 50%), flipped rows alone 0.4%; graded under s2
the same copy loses 0.187, so the sign does not drive the loss. The regrowth is real (log miss 0.31) but carries
negligible weight; the local power step would recover < 1% of L and is dropped. Failing term: fit error everywhere,
4.3x the earlier fit at equal steps. Next (amp lead): round-0 refit at width 128 and at 3x steps; pass L_0 <= 0.12.

## Copy: neither width nor steps (2026-11-28; amp lead's record c6_cap/result.json a8030866, not re-read)

L_0 = 0.224 (width 128), 0.229 (3x steps), 0.226 (original); fit error falls 17% with 3x steps while L does not
move. Amp lead's reading: T_1 is not at the FN optimum, so N has a first-order term g.d in the copy error d; their
test splits L into linear and quadratic parts along d. My addition, registered: if d is a shrinkage of the step,
over-relaxing the stored step, ln chi_0 + gamma (ln chi_1^fit - ln chi_0), gamma in [1.5, 3], recovers >= half of
L_0 (40%); kill: no gamma improves N by more than 0.03e-6. Uses only stored objects, so it transfers to 8x8.

## Lambda and gamma scans: both between bars; step back (2026-11-28; amp lead's records c6_lam 122082f3, 206fe951, not re-read)

Along d the target sits near the minimum (linear share 35%), so there is no bias to reverse. Over-relaxing the
stored step: N 0.820 / 0.772 / 0.817 / 1.742 at gamma 1 / 1.5 / 2 / 3; best gain 0.048, my pass line 0.11 missed,
kill 0.03 not fired. The copy keeps 73% of the step and 90% of its error is orthogonal to the step.
Step back (PLAN.md): the stored chain is at its resting point, exact gain per round ~ copy loss per round
(0.26 vs 0.24 at round 3). Only a smaller loss per round moves it. One more rung (input reach), then a stop rule.

## Copy with c2 as a 13th input: stop-rule test (2026-11-28 13:50)

Source: `runs/j1j2/consol_6x6/c6_c2/result.json` md5 68ae28c1 (job 18275659), read by me. Round 1 under S_R1:
N(copy with c2) = 0.689e-6, exact T_1 0.594, old copy 0.820, start 0.946. L_0 = 0.094 (was 0.226; amp lead's pass
<= 0.12 met). Kept share of round 1's exact gain = (0.946 - 0.689)/(0.946 - 0.594) = 73% [derived] (was 36%).
My stop rule was 75%: missed by two points on one round, one fit seed. Judgment: the route stays open; the stop
rule is applied to the three-round chain, where the bar is N_3 <= 0.665. Open: c2 costs z^2 evaluations per
amplitude at 8x8 unless the inner hop is replaced by a stand-in network (untested).

## Stored loop with c2 input, three rounds: stop rule fires (2026-11-29 01:10)

Source: `runs/j1j2/consol_6x6/cycle6c2_store/stage1-3.json` (md5 7d5e0723, 167e8007, bb8bbd91) and the job's N_3 log
line (job 18295375), read by me. One fit seed.
N rounds 0-3 (1e-6/site): 0.946 / 0.689 / 0.732 / 0.770. Exact round from each stored start: 0.594 / 0.513 / 0.572.
Copy loss per round: 0.094 / 0.219 / 0.198 [derived]. From round 2 on the copy loses more than the round gains
(gain 0.176 and 0.160), so the stored energy rises. N_3 0.770 misses the margin 0.665 and equals the loop without
c2 (0.774). My band 0.55-0.68 and the amp lead's 0.50-0.62 both missed; my named risk (L rising) is what happened.
Not diagnosed yet: why L is 0.094 in round 0 and 0.2 afterwards. Candidate term: c2_k for k >= 1 is computed from
the stored chi_k, so the copy's own error enters its input (round 0's input came from the well-fitted chi_0).
Best stored state at 6x6 is therefore after one round: 0.689 (start 0.946; s2 baseline at round 0: 1.375).
Recommendation to the PI (his call): close "stored loop over several rounds" as the route to the 8x8 goal; take the
one-round version to 8x8 (R1 sign + one stored round with c1 and c2 inputs + Lanczos alpha + FN).

## One stored round at 8x8: cost (2026-11-29; amp lead's paper estimate in STORAGE_PROBLEM.md, not re-derived by me)

Exact c1 + c2 inputs give the guide reach 3; the FN local energy then costs ~450x the baseline with one Lanczos
step (1.1e4x with alpha): at equal H100-h sigma ~1.1e-4/site against the baseline's 5e-6. Unaffordable. With a
reach-0 stand-in network for the inner hop: ~14x without alpha, sigma ~1.9e-5, so one round must gain >= 4e-5/site
to pass at equal compute against -0.498946(5); the 11-09 one-round record gained 4.65e-5 at p=0 only. Amp lead:
stand-in keeps L_0 <= 0.12 at 6x6 30%; 8x8 pass at equal compute 15%. Second fit seed of arm C2 repeats the rise
(N_1 0.695, N_2 0.745). One 6x6 stand-in fit ordered (1 h); no 8x8 spend.

## Second seed and the stand-in (2026-11-29 04:15; log lines, not re-read from result files)

Arm C2 seed 2: N_3 = 0.764e-6 (seed 1: 0.770), so the rise after round 1 is not a fit accident. Optimistic stand-in
for the inner hop at 6x6: L_0 = 0.176 (pass 0.12 missed, kill 0.20 not fired), 38% of exact c2's gain kept. Sign
lead: at 8x8 the exact-round bound on the sign's gain is ~2e-5/site, below the 4e-5 bar, so the amplitude would
have to pay. Reading: the one-round version at 8x8 at equal compute is not supported by any 6x6 number.

## Carrying the previous round's step: the round-2 copy keeps 96% (2026-11-29 15:20)

Source: `runs/j1j2/consol_6x6/c6_carry/result.json` md5 cd7eaff4 (job 18309750), read by me. PI's idea (give the
network today's step and yesterday's step). Round 2 under S_R1 from the stored chi_1 (N 0.689): copy with carried
columns c1_0, c2_0 gives N = 0.5206e-6; exact T_2 0.5132; the copy without them 0.7325. L_1 = 0.007 (was 0.219);
kept share q_2 = (0.6886 - 0.5206)/(0.6886 - 0.5132) = 0.958 [derived]. My prediction (L_1 <= 0.12, 50%) held with
a wide margin. Cross-field name: a one-step memory closure (Mori-Zwanzig; arXiv:2311.09524 read).
Not covered: one fit seed; one round; all step columns are read from exact 6x6 tables, so the cost of producing
them at 8x8 is untouched; whether round 3 needs only round 2's step or also round 1's (memory length, registered).

## Hypothesis for the 8x8 cost: subsample the inner hop (2026-11-29, registered before any test, 40%)

Any guide gives a valid fixed-node upper bound, so the step columns only have to be deterministic functions of the
configuration, used consistently at fit and at evaluation. The z^2 cost is the inner sums at the neighbours.
Replace them by sums over a fixed subset of m inner neighbours (cost z m). Test at 6x6: round-1 copy with columns
built at m = z, z/2, z/4, z/8; pass L_0 <= 0.12 at m <= z/4; kill L_0 >= 0.18 at z/2. Not checked against
TRIED_IDEAS by me; amp lead asked to check.

## 2026-11-29 17:45 Inner-hop subsampling: refuted (my 40% hypothesis)

Result (verified from c6_trunc/grade_{j1,q4,q8}/result.json; N minus exact 0.594, units 1e-6/site):
L_0 = 0.206 (J1 neighbours only), 0.233 (hashed z/4), 0.229 (hashed z/8), against 0.094 with the full sums and
0.226 with no c2 column at all (arm C). Kill line (>= 0.18 at z/2-class truncation) fired; the truncated column is worth nothing.

Cause, as an equation: c2 is built from E_L(y) = sum_w H_yw psi_w/psi_y, a sum of z terms of both signs whose total
is O(1) while the terms are O(z). A fixed subset of m terms has error ~ sqrt(z/m - 1) x (single-term spread), which
is larger than the signal c2 itself (amp lead: corr(truncated c2, full c2) ~ 0.1). The term that failed is the
cancellation inside E_L, not the variational bound (which held: N stayed finite and above exact).

What this leaves for the 8x8 cost: the missing piece must be an estimate of the *whole* inner sum, not part of it:
a learned stand-in for the inner amplitude ratios (amp lead's validating fit, pass L_0 <= 0.12), i.e. exit (3) of the
three exits. Not tried and cheap variant of my idea: subsample only the difference between exact ratios and the
stand-in's ratios (small terms, no cancellation problem); only meaningful once a stand-in exists.

Correction (2026-11-29, after the PI asked which sum): the 17:45 wording "total O(1), terms O(z)" is wrong. The sum
runs over the antiparallel bonds of one configuration (~N J1 + ~N J2 bonds, ~128 at 8x8), each term O(1), total E_L
of order N. The step uses only E_L - E, which is small against the total near an eigenstate; a subset of m bonds
misses by ~sqrt(z - m) x (term spread), larger than E_L - E. Same conclusion, correct scaling.

## 2026-11-29 Stand-in for the whole inner sum: predictions registered before the run (PI go-ahead)

Spec (PI): "if you are sure of the idea go ahead yes" = estimate the whole inner sum with a small trained network.
Arm 1: sigma_0 trained on bond log-ratios replaces exact inner ratios in c1, c2; bar L_0 <= 0.12 (exact 0.094, none 0.226,
earlier optimistic stand-in 0.176). Prediction: 0.11-0.16, pass 40%. Broken version: shuffled ratios must fail.
Arm 2 (if arm 1 in 0.12-0.18): add exact (ratio - stand-in ratio) on a fixed z/4 bond subset. Prediction: pass 55%.
Kill for the route: arm 2 >= 0.18. Owner: amp lead.

## 2026-11-29 Paper count: what one walker step costs, ours vs baseline (step back point 3)

Unit: one network evaluation. A walker step needs the guide at the z neighbours of x (z ~ 128 at 8x8). [derived, not measured]
| guide | evaluations per walker step | at 8x8 |
| network alone (baseline p=0; ours if the copy were perfect and took spins only) | z | 1.3e2 |
| network + 1 exact Lanczos step (baseline p=1) | z^2/2 | 8e3 |
| ours, one round carried exactly (c1 and c2) | z^3/6 | 3.5e5 (43x p=1) |
| ours, k rounds carried exactly | z^(2k+1)/(2k+1)! | not affordable for k >= 2 |
Facts used: (i) c1 = ln|1 + alpha(E_L - E)| is the Lanczos step itself, written for the amplitude: same function, same cost as p=1.
(ii) c2 is, to first order, what the fixed-node run on top of the guide does anyway; unstored it buys reach, not energy.
(iii) Sharing work between neighbours (two spins differ): none in a network with global attention after the embedding; rank-2
ratio updates for a pair product without backflow. Either way the baseline gets the same factor.
Conclusion: unstored, the loop is the baseline plus overhead. Our only possible edge is the stored part.
Design at the baseline's own cost: last step exact, everything before it stored in a network of the baseline's size and inputs:
guide = (1 + alpha H) chi_k with sign R1, against the baseline (1 + alpha H) psi_VMC. Edge = E_FN[(1+aH) chi_k] - E_FN[(1+aH) psi_VMC].
Existing 6x6 number for this quantity: exact round on the base 0.594; exact round on the stored chi_1 (c2-input copy, N 0.689) 0.513
(c6_carry T_2) -> one stored round in front buys 0.081 (14%). Not yet measured: the same with the plain copy (arm C, chi_k at
0.820/0.801/0.774), and whether it keeps falling with k. Caveat: our copy reads one-hop ratios of the base (z base evaluations);
cost parity needs fast ratios for the base (pair product without backflow) or a spins-only copy (11-18: kept 0.056).
Collision check: PLAN l.345 (10-28) already says a fixed-class loop is an optimiser of the network, not a route beyond it; this
count agrees and sharpens it: the question is whether loop-as-optimiser gives a better guide for one exact step than VMC does.

## 2026-11-29 Aim high (PI: no cheap solutions): a guide class closed under the step. HYPOTHESIS, paper work open

Target: a class of functions in which "apply one round" lands back in the class exactly, so nothing is copied and nothing is lost.
Known example (abstract only read): Carleo, Nomura, Imada, arXiv:1802.09558: each imaginary-time step adds hidden units to a deep
Boltzmann machine exactly; neurons grow linearly in time; observables by sampling spins AND hidden units. Their limit for us:
with frustration the joint weights are not positive (sign problem).
My hypothesis (30%): our sign rule removes that limit. The fixed-node Hamiltonian under R1 has no sign problem, so its step can
be added as hidden variables with positive weights; cost grows linearly in rounds, not as z^(2k).
Kill on paper, before any run: (a) if the construction is term by term the fixed-node random walk itself (path = hidden
variables), it adds nothing (my odds for this: 60%); (b) R1 needs amplitude ratios at neighbours, i.e. ratios of sums over the
hidden variables; if these cannot be had without noise that flips the rule, it fails.
Record check: recall(j1j2; Boltzmann, hidden, Trotter, imaginary time, closed under): no earlier try. Related record 10-27:
"Krylov works because it is linear in psi; copies fail through log psi" - same direction (stay linear, do not refit).

## 2026-11-29 Step-closed class worked on paper: kill (a) fires, and a different door opens (NOISY SIGN-FLIP POTENTIAL)

(1) Kill (a) FIRED [derived]. In the sign-free basis the fixed-node step is f_{k+1}(x) = sum_y G_xy f_k(y), G = Lambda - H~_FN >= 0.
Writing f_k as a sum over hidden variables gives f_k(x) = sum over paths x_0..x_k=x of prod G * f_0(x_0): the hidden variables ARE
the walker's path. The hidden-unit construction of arXiv:1802.09558 for H_FN is the fixed-node walk (or reptation QMC) itself. No gain.

(2) What the derivation exposed [derived, NOT checked numerically; my confidence in the bound 75%, in a useful gain 30%].
E_FN depends on the guide amplitude only through the sign-flip potential: V_sf(x) = sum_{y: violating} |H_xy| r_xy, r_xy = A(y)/A(x).
Importance sampling by a guide g is a similarity transform: g sets the variance, not the answer. So the cheap lossy network can
stay the guide, and the accurate amplitude is needed only inside V_sf.
G is LINEAR in V_sf. If each visit to x draws a fresh, independent estimate r^_xy, the expected path weight is the product of
expected entries, so the walk samples exactly Hbar = H_FN[S; rbar], rbar_xy = E[r^_xy]. Noise averages out; it is not a wrong function
(which is what a fixed truncation was, c6_trunc).
Bound: <phi|Hbar - H|phi> = sum_{violating pairs} |H_xy| ( rbar_xy phi_x^2 + rbar_yx phi_y^2 - 2 s phi_x phi_y ) >= 0 iff rbar_xy rbar_yx >= 1.
With r^_xy = N^_y / D^_x from independent unbiased positive estimates of A(y), A(x): E[1/D^] >= 1/E[D^] (Jensen), so the product is >= 1.
Hbar is still an upper bound; the price of noise is a looser bound, of order (relative variance of D^) x V_sf.
Use: A = one or more rounds applied to the cheap guide, estimated by sampling m neighbours per visit instead of all z:
cost z*m per walker step for one round (m^k nested for k rounds) against z^2/2 for the baseline's exact step.
Requirements: fixed deterministic sign S (R1 from the cheap guide; noise in S is NOT covered by the bound); the discrete
Lambda - H form or fresh noise per time slice (continuous-time waiting times are nonlinear in V_sf); estimates must stay positive.
Main risk, as an equation: the useful step is 1 + alpha(E_L - E), which is near zero on some rows; there relvar(D^) is large and
the Jensen price may eat the gain. The fixed-node step with large Lambda has all-positive terms (no cancellation) but is a small step.
Record check: PLAN l.333 'sampled inner steps in G' (10-28) was a sampled OPTIMISER of the network (failed on gradient SNR); no
collision: here nothing is trained. Not found in TRIED_IDEAS. Literature not yet searched (self-healing DMC, Reboredo-Hood-Kent 2009,
updates nodes from the walk through a basis; from memory, unverified).
Exact test, 4x4 (minutes, CPU): energies of H_FN[S, A_0], H_FN[S, A_1 exact], Hbar[m] for m = z, z/2, z/4, 1 with rbar computed
from the sampling distribution, and the fixed-subset version. Predictions: bound never violated (75%); Hbar[z/4] keeps >= 50% of the
exact round's gain (35%); fixed-subset keeps < 20% (70%). Kill: Hbar[z/2] keeps < 25%, or any Hbar below E_0.

## 2026-11-29 Noisy sign-flip potential, exact 4x4 check: REFUTED AS STATED (kill line fired)

Verified by me from runs/j1j2/noisy_vsf_4x4/result.json (md5 6169d4c3; E_0 -8.457923351395 reproduced, known case 7e-15):
Marshall sign, A_0 = |psi|^0.5: E_FN - E_0 = 0.02068/site; exact round 0.00991/site (gain 0.01077/site).
Share of that gain kept, noisy version (fixed-subset control): m = n/2: -0.90 (0.42); n/4: -3.0 (-0.37); n/8: -4.9 (-1.2).
One case below E_0 (Lanczos form, m = 1: -0.0103/site). My predictions: bound never violated (75%) MISSED; z/4 keeps >= 50% (35%)
MISSED; fixed subset keeps < 20% (70%): mixed (0.42 at n/2, negative below).
Cause, as an equation: the bound needs E[1/D^] >= 1/E[D^], true only for D^ > 0. The useful step is
D(x) = A_0(x) (1 + alpha (E_L(x) - E)) with |alpha| of order 0.2-0.3 (best Lambda = -3.2): it is non-positive on 2296 of 12870
rows even with NO noise, and the spread of a subsampled E_L (~ z/sqrt(m) x term size) exceeds |1/alpha|, so the estimate changes
sign on 21-43% of draws; rbar_xy rbar_yx then falls to 0.2-0.5 and the bound is gone. Same term as c6_trunc: the cancelling sum
E_L, now as noise instead of bias. The linearity argument itself (noise averages in G) is not what failed.
Caveats: 4x4 with a deliberately poor amplitude (gain 1e-2/site, far from the 6x6 regime of 1e-6); the worker's fallback rule for
non-positive draws is not the method; no error bars on the Monte Carlo averages.
What would change the failing term (not run): sample only the residual of a per-bond stand-in,
E^_L = sum_all rho~_b + (z/m) sum_sampled (rho_b - rho~_b); the noise then scales with the stand-in's error, not with E_L's terms.
Positivity needs alpha x (that noise) << 1. This is the stochastic form of the amp lead's stand-in arm 2 and waits on arm 1's
measured per-bond error.

## 2026-11-29 19:30 Three stored rounds with the steps carried (c6k): works when ALL earlier steps are carried; memory is long

N per round, units 1e-6/site (N_3 from the four stage3 logs; all_s0 full line verified in its log):
| chain | N_0 | N_1 | N_2 | N_3 (two seeds) |
| exact rounds | 0.946 | 0.594 | 0.448 | 0.368 |
| stored, all earlier steps carried | 0.946 | 0.689 | 0.521 | 0.448 / 0.459 |
| stored, only the last step carried | 0.946 | 0.689 | 0.521 | 0.593 / 0.600 |
| stored, nothing carried (C2 chain) | 0.946 | 0.689 | 0.732 | 0.770 |
Per-round kept share, "all" seed 0: 0.73, 0.96, 0.78 (L_k 0.094, 0.007, 0.021). Bar N_3 <= 0.665: met by both arms; bar every
q_k >= 0.75: missed by round 1 (0.73, the known round-1 copy) -> formally 'objective missed'.
Predictions: "all" in 0.42-0.50 (60%): HIT. m=1 within 0.03 of all (55%): MISSED by 0.14; my kill line for short memory (m=1 worse
by > 0.05) fired: the copy needs every earlier step, as the amp lead said (he gave m=1 25%). c6_mem's 'short memory' was the
biased test it was registered as.
Meaning: stored with all steps carried, the loop runs one round behind the exact one (N_3 stored = N_2 exact) and still falls.
The input list grows by two columns per round, and each column costs the exact step: this is the running-sum form, not storage.

## 2026-11-29 Learned stand-in for the whole inner sum (c6_si): KILLED, carries no information

Spec (PI): "if you are sure of the idea go ahead yes". Ran: the same thing, arm 1 (spin-only stand-in, width 64, bond-ratio loss).
Verified from c6_si/grade_{real,shuf}/result.json (5d3e7fee, 52e17bc0): N 0.931 (real), 0.934 (shuffled) -> L_0 0.337, 0.340,
against 0.094 with exact columns and 0.226 with no c2 column. Learned = shuffled: the stand-in's columns are noise, and noise
columns hurt the copy. My prediction 0.11-0.16 (40% pass, lowered to 25% at the step back): MISSED, worse than either.
Cause (amp lead's equation, dE_L(y) = sum_w H_yw r_w eps_yw): the stand-in's bond-ratio error is 0.54, as large as the terms
themselves; corr(c2 from stand-in, exact c2) = -0.002. Agrees with the step back: a spins-only network producing ratios IS the
failing copy. Arm 2 not run (its pooled rho 0.017 is under its own 0.05 line; affordable at 8x8 only in round 0).
Open, running at the amp lead: tolerance curve (exact ratios + iid noise of size 0.004-0.14) = the ratio error any cheap source
must reach. Cost is not binding (spin-only stand-in ~600x cheaper than a base evaluation); accuracy is.

## 2026-11-29 Tolerance curve (c6_tol) and what it does NOT say about 8x8 (HYPOTHESIS, derived, unvalidated)

Verified from c6_tol/grade_rows/result_*.json: exact round with step columns computed from ratios + iid noise, no fit:
N = 0.594 (no noise), 0.670 (noise label 0.003; amp lead's measured eps 0.0043), 1.141 (0.01; eps 0.014), 5.25 (0.03), 52.4 (0.1).
Loss ~ c eps^2 with c ~ 4e-3/site (0.076e-6 at eps 0.0043). Amp lead recommends closing stand-ins cheaper than the amplitude.
My reading: the loss c eps^2 is set by the noise alone: the column c1 = ln|1 + alpha(E_L - E)| turns ratio noise eps into
log-amplitude noise ~ alpha sqrt(z) eps x (term size), whatever the amplitude's own quality. The GAIN of a round is not fixed:
it scales with the current error N. A noisy source is useful iff c eps^2 < Delta (the round's gain):
  eps_max ~ sqrt(Delta / c).
6x6: Delta = 0.35e-6 -> eps_max ~ 0.009 (measured: 0.0043 loses 22%, 0.014 loses everything). The 6x6 base is within 2e-6
relative of exact; its own ratio error is ~1.5%, better than any fit. This testbed is HARDER for copies than the target.
8x8: one stored round gained 4.65e-5/site bare (PLAN l.566, 11-09) -> eps_max ~ 0.009 x sqrt(4.65e-5/0.35e-6) ~ 0.10, if c per
site is the same at 8x8 [assumption]. The amplitude-trained shadow reached 0.067; the spin-only stand-in 0.54.
So: not closed. The claim to test is the scaling, at 6x6, from a deliberately worse start.
Test (CPU, amp lead's c6_tol machinery): repeat the noise curve from a degraded chi_0 with N ~ 3-6e-5 (e.g. an early base
checkpoint or |B|^p), same noise levels. Predictions: c within a factor 2 of 4e-3 (65%); at eps 0.014 the round keeps > 80% of its
(larger) gain (60%); at eps 0.045 it keeps > 50% (45%). Kill: c grows in proportion to N (then tolerance does not relax and the
route closes for 8x8 too).

## 2026-11-29 One exact round on top of a stored copy (c6_ex1): the baseline-cost design gains 8-11% at 6x6 and saturates after one stored round

Verified from c6_ex1/result.json (dc8998b5; known cases 0.5943, 0.5456 exact). N after one exact round, 1e-6/site:
| stored copy underneath | full round (c1+c2) | Lanczos step only (c1) |
| none (base) | 0.594 | 0.736 |
| plain copy, 1 / 2 / 3 stored rounds | 0.546 / 0.539 / 0.541 | 0.688 / 0.659 / 0.652 |
| copy with c2 input (needs exact columns), 1 / 2 / 3 | 0.513 / 0.572 / 0.577 | 0.592 / 0.607 / 0.607 |
| all steps carried, 2 stored rounds | 0.427 / 0.434 | not graded |
Predictions: plain chi_1 0.54-0.58 HIT (0.546); stops falling after k=1 HIT; c1-only within 0.05 of full MIXED (gap 0.11-0.14 on the
base and the plain copies: the Jacobi piece is NOT redundant with the Lanczos step at 6x6, against my 'first order the same' line).
Reading: at the baseline's own cost (plain stored network + one exact Lanczos step) the stored rounds lower the error above exact from
0.736 to 0.652 (11%), all of it from the first one or two stored rounds. Small, and in the 6x6 regime where copies are hardest
(see the tolerance-scaling hypothesis); the size of this edge at 8x8 is the number that matters and is not known.

## Noise cost from a worse start (c6_tol2): the tolerance hypothesis survives (2026-11-30)

Source: runs/j1j2/consol_6x6/c6_tol2/stage2b/result_s*.json (md5 s0 c2745e55, 0.003 2c2cb9de, 0.01 9492c761, 0.03 27b3682a, 0.1 39fc50ae), re-derived by me from the json. Start ln A = 0.92 chi_0, N(start) 41.48, exact round N(T_0) 15.68 (1e-6/site), gain 25.80 (74x chi_0's round gain 0.35).

| eps_rms | N(T_s) | c = loss/eps^2 | kept share | c at chi_0 |
|---|---|---|---|---|
| 0.0043 | 15.86 | 9.7e-3 | 0.99 | 4.1e-3 |
| 0.014 | 17.14 | 7.2e-3 | 0.94 | 2.7e-3 |
| 0.043 | 22.38 | 3.7e-3 | 0.74 | 2.5e-3 |
| 0.14 | 81.74 | 3.2e-3 | -1.56 | 2.5e-3 |

- Kill test (c proportional to N) did not fire: N 44x larger, c 1.3-2.7x. Predictions: kept > 80% at 0.014 HIT, > 50% at 0.043 HIT, c within 2x HIT for eps >= 0.014, MISS at 0.0043 (2.4x).
- Measured: the tolerance for keeping half a round's gain moved from ~0.004 (chi_0) to ~0.06 here. Derived, unvalidated at 8x8: with the 8x8 round gain 46.5e-6/site (PLAN l.566) and c 3-7e-3, eps_half = sqrt(gain/2c) = 0.06-0.09.
- Not checked: one noise draw per eps (no error bars); one start, a synthetic flattening, not a trained network; iid noise only (the cost goes as <(d_y-d_x)^2> on violating bonds, so errors smooth across a bond cost less, errors anticorrelated cost more); c per site at 8x8 itself.
- Consequence: the 6x6 near-exact regime overstates how accurate the step inputs must be. The requirement at 8x8 is a step-input source with error <= ~0.06 at fixed depth cost. The spin-only stand-in (0.54) stays dead. Confidence in the scaling now ~75% (was 60-65%).

## Where the cost sits, and three ways to cut it (2026-11-30, after the PI's "you are doing step by step")

Bottleneck, exact: the fixed-node walk at x needs A_k at the z ~ 130 one-exchange neighbours of x. A_k(y) is a network fed the earlier steps at y; a step at y is ln|1 + alpha(E_L[A_j](y) - E)| and E_L[A_j](y) is a sum over y's own z neighbours. So the work is the number of distinct configurations within 2k exchanges of x, z^(2k)/(2k)!. It is the reach, not the network size.
Lattice symmetry does not help: the 130 neighbours of one x are not images of each other (translation and point group map x's neighbour set to another configuration's).
Three cuts, by where they act:
 (A) Never leave x [hypothesis, mine, 35%]: give the stored network a second output e_k(x) trained to equal E_L[A_k](x). Round k+1's step input at y is then e_k(y), one forward pass at y, inputs: spins, the exact base bond ratios r0_b(y) (z base evaluations, already paid by the baseline) and e_j(y), j<k. Cost per walker step ~2x baseline, flat in k. Needs e_k right to alpha*delta E_L <~ 0.06 (c6_tol2 bar). Differs from the dead spin-only stand-in (0.54) by its inputs (exact base ratios at y) and its target (the sum E_L, not each ratio). Collides with: PLAN step-back thought "a network that predicts the step from the configuration alone is the copy that keeps 36%"; escapes only if the base ratios carry the information, which 11-18 'ratio inputs 0.73' suggests but does not prove.
     Kill, on existing 6x6 tables (hours, A40): rms of alpha*(e_1 - E_L[A_1]) on held-out configurations from the worse start of c6_tol2; pass <= 0.06, kill >= 0.15.
 (B) Shrink the neighbourhood: if the step at y differs from the step at x only through bonds near the exchanged pair, the inner sum needs O(10) terms, not 130. c6_trunc refuted dropping terms of E_L itself (cancelling sum); untested is the DIFFERENCE E_L(y) - E_L(x), which may be local even though E_L is not. Kill on existing tables: share of Var[E_L(y) - E_L(x)] from bonds within distance d of the exchanged pair; pass >= 0.95 at d <= 2.
 (C) Cheap copy inside the step (the shadow / running sum): flat ~14k x baseline; the amp lead's open objective.

### Corrections from the amp lead (2026-11-30), accepted
- WRONG (mine): "an exact round at 8x8 gained 46.5e-6". PLAN l.566's 4.65e-5 is a fitted two-PP copy of an f_J-only map (c=4), not our round, and no exact round has been evaluated at 8x8 (PLAN_pfaffian.md:2196-2205, 2273-2287). The 8x8 gain of our round under sgn(M1) is unmeasured; the Lanczos part alone is worth ~1.9e-4/site under M1's own sign (derived by amp lead from -0.498946(5) vs -0.4987565(28)). The 0.06-0.09 tolerance estimate for 8x8 therefore has no measured gain behind it yet; round 1 at 8x8 supplies it.
- Cut (A) as I wrote it gives only c1; c2 needs 2 hops (~z/2 x baseline). Reposed: the output at the same configuration must predict the FULL step s_k(y), inputs spins + exact base one-hop ratios at y. Nearest record: ratnet lin_s1/s2 (STORAGE 'FIX D', 11-19), same inputs, round-1 step, retention 0.896/0.893.
- The 0.06 bar is in bond-log-ratio units; in alpha*energy units it is ~0.035 at 6x6 (amp lead's estimate; to be replaced by the measured rms of alpha*dE_L in c6_tol2 at kept 50%).
- Cut (B): pass line is absolute (|alpha| x rms of the far-bond remainder <= that bar), not a variance share; and it saves cost only if two-swap ratios are cheap (sign lead's t2/t1, unmeasured).

## 2026-11-30 Physics-guided terms: spinon-pair excitations as the added components (FN-lead, paper step; PI: "think about it again and see if you want to try it")

Idea [mine, was 50%]: add to the pair-product sum not a blind fitted term but the base with one spinon pair excited (the low-energy states of the
candidate spin liquid; the basis Ferrari-Becca use for spectra, arXiv:2005.12941 [abstract only today]), and solve the energy in that small linear space.
Step 1 [exact, bordered-determinant identity]: for psi_0(x) = det f(x) (rows = up sites, columns = down sites of x), the state with one pair broken into
 orbitals a (up) and b (down) has amplitude -det f(x) * b(x)^T f(x)^{-1} a(x). So every one-pair state costs one bilinear form in the inverse the code
 already holds: cheap at x and at all neighbours. That part of the idea is true.
Step 2 [exact]: d det f(x) / d f_{ij} = det f(x) * [f(x)^{-1}]_{ji} on the rows/columns present in x. The one-pair states in the ground-state symmetry
 sector are therefore the derivatives of psi_0 with respect to the pairing function f: they span the TANGENT space of the pair product.
Step 3 [consequence]: our f is a free complex matrix optimised by VMC (TRIED_IDEAS header, 'NAME CORRECTION'). At a variational optimum the energy is
 stationary in every tangent direction, so the best state in span{psi_0, one-pair states} is psi_0 itself up to second order. The simple version adds
 nothing that the optimisation of f has not already taken. KILL ON PAPER for one-pair states (my confidence in this step 80%; gap: the optimum is of the
 variational energy with the RBM factor and the symmetry sum, and the fixed-node energy is a different functional, so a first-order FN gain along tangent
 directions is not excluded: that is what the fitted second pair product already exploits, P22/P31).
Step 4 [exact, AR3 identity]: a spin exchange on a pair product is a relabelling of f, i.e. a TWO-pair (four-spinon) state. The Lanczos step H psi_0 is
 one fixed combination of these, with weights J1, J2 on first and second neighbours. Free weights w_R on exchanges at every distance R give a linear
 space of ~N/8 symmetric parameters that contains the Lanczos step. Cost count: ~N^2/4 exchanged configurations per amplitude instead of z ~ 130, i.e.
 ~8x the baseline's step at 8x8 [counting, not measured]. Gain over the plain Lanczos step: NOT derivable by me from what is on paper. No test proposed
 (project rule 9: no prediction, no run). Confidence that it beats the baseline at equal cost: 20%.
What survives for the design: the sign of this state is a determinant sign, so sign changes should come through the pairing functions of the sum
 (a signed pair-product sum fitted to the signed target), not through single-configuration flips. That is the design approved today, now with its reason.

## 2026-11-30 HOW MUCH OF A STORED ROUND SURVIVES THE FINAL LANCZOS STEP, PAPER CHECK (FN-lead; PI: "I mean the paper check you want to do")
Question: at 8x8 a stored round gained 4.8e-5 bare and 1.55(56)e-5 once the Lanczos step was added on both sides (P29: A - B), a surviving share 0.32(12). Why a third, and what does it predict for three rounds?
Derivation [variational energy; round modelled as a small power-type step; first order in its size]:
 Write the trial state in eigenstates of H, weights w_n = c_n^2 on excitation energies D_n = E_n - E_0, moments m_k = sum_n w_n D_n^k. Error above exact: m_1.
 One optimal Lanczos step (1 + alpha(H - E)): alpha* = -m_2/m_3, error after it m_1 - m_2^2/m_3 [exact to leading order in w]. Its gain: G_L = m_2^2/m_3.
 A round that acts as (1 + beta(H - E)) with small beta < 0 changes m_k -> m_k + 2 beta m_{k+1}. Bare gain: -2 beta m_2.
 Gain that remains after the optimal Lanczos step is applied on top: -2 beta m_2 (m_2 m_4/m_3^2 - 1).
 RESULT: surviving share s = m_2 m_4 / m_3^2 - 1 = (spread of the excitation energy / its mean)^2, taken with weight w D^2. s >= 0 by Cauchy-Schwarz.
 Deciding term: the SPREAD of excitation energies in the trial state's error. If the error sat at one energy, the Lanczos step would remove all of it alone and a round in front would add nothing (s = 0). A round pays only through the part of the error away from the energy the Lanczos step is tuned to (D* = m_3/m_2).
Checked: toy spectra (400 levels, gamma-distributed, 6 shapes), exact optimum in span{psi, H psi}: measured share vs s agree to 3 digits (0.1517 vs 0.1515 ... 0.2450 vs 0.2445). Broken formula (1 - m_2^2/(m_1 m_3)) misses by 3-15%. Script: docs/theory/checks/2026-11-30_overlap_check.py. Limits: delta-function spectrum -> s = 0 [ok]; beta -> 0 [first order]. Confidence in the algebra 95%.
Reading of the 8x8 number: s = 0.32(12) means a spread of ~57% of the mean excitation energy in M1's error. At 6x6 (c6_ex1, FN grades, my arithmetic from the table in this note): stored rounds' bare gains 0.126 / 0.145 / 0.172 leave 0.048 / 0.077 / 0.084 after the Lanczos step: shares 0.38 / 0.53 / 0.49. Same order.
NOT COVERED (each can break the transfer): the grades are fixed-node energies, not variational ones [conj that the same structure holds for the guide's error]; the real round is the fixed-node factor (a Jacobi step of H_FN), not a power step of H, and the copy adds its own error; s is first order in the round's size; s changes from round to round as the weights move.
Prediction for the complete-loop experiment, written before it runs [derived, conditional on the above]: each round's gain over the baseline = s x (its bare stored gain). With s ~ 0.3-0.5 and bare stored gains 4.8e-5, then shrinking by ~0.3-0.5 per round: total over three rounds 2.0-3.5e-5 below the baseline if rounds 2 and 3 store as round 1 did; 1.5e-5 if only round 1 counts. Against a 3e-6 error that is 5 sigma or more in both cases. My odds of a pass move from 30% to 40%; the remaining risk is the copy of rounds 2-3 and the flip, not the size of the effect.
Next rung (existing 6x6 exact tables, CPU, two matvecs; the number is written first): m_2, m_3, m_4 of chi_0 from <chi_0|(H - E_0)^k|chi_0>, k = 2, 3, 4, give s_pred; it must match the measured 0.38 (first stored round) within 0.1, or the model of the round as a power step is wrong and the 8x8 prediction falls with it. Not run; the PI's word decides.
Status: paper check DONE (derivation, second route by toy numerics, limits, known case with a broken version); prior results: P29, c6_ex1; searched TRIED_IDEAS for 'overlap', 'survives', 'm_2 m_4': only P29's mechanism line 'the step and the refit overlap', no derivation.

## 2026-11-30 Surviving-share formula: REFUTED for a stored round (existing-data check; amp lead job 18331283, runs/j1j2/consol_6x6/c6_survive/result.json md5 58f5bca4, TRIED_IDEAS S151; numbers relayed, not re-read by me)
m_1..m_4 of S_R1 chi_0 (total): 5.9904e-5, 2.0648e-4, 2.2929e-3, 3.9715e-2 -> s_pred 0.560 (inside my 0.3-0.6 band).
Exact variational numbers per site: E_var - E_0 = 1.664e-6 (chi_0), 1.955e-6 (stored chi_1): the stored round RAISES the variational energy. After the exact 2x2 Lanczos step: 1.148e-6 -> 1.006e-6. So s_var = -0.486: not a share at all.
s_FN = 0.382 (re-read from c6_ex1: 0.9455 / 0.7357 vs 0.8202 / 0.6878). Known cases pass ((H - E_0) psi0 2.2e-14; 2x2 gain / (m_2^2/m_3) = 0.99998); broken m_4 -> 0.300.
Both registered agreement tests MISSED. By the rule written before the run, my 8x8 prediction (2.0-3.5e-5 below the baseline over three rounds) is WITHDRAWN; my pass odds return to 30%.
Failing term, named: the model 'a stored round acts as (1 + beta(H - E))'. A power step of H can only lower E_var; the stored round raises it by 0.29e-6 while lowering the fixed-node energy by 0.125e-6. The round moves the amplitude toward the fixed-node solution of the frozen sign, which is a DIFFERENT target from the variational optimum. The algebra of the formula stands (toy check) but it describes the wrong object.
What stands: the two measured surviving shares in fixed-node grades, 0.38 (6x6) and 0.32(12) (8x8 P29). What they mean is open.
[conj, mine, 50%]: the round and the Lanczos step optimise two different functionals (fixed-node energy of the guide vs variational energy of the state), so the 'overlap' is not two filters removing the same excitations; it is the Lanczos step undoing part of the round's move away from the variational optimum. To derive, not to test: E_FN[(1 + alpha H) g] to first order in a change of g, at the optimal alpha.

## 2026-11-30 THE FIXED-NODE FACTOR IS A LANCZOS FACTOR WITH A LOCAL STEP SIZE; WHAT SURVIVES THE FINAL LANCZOS STEP (FN-lead, paper; PI: "go ahead do the derivation on paper")
Setting: sign S frozen, guide amplitude a > 0, sign-free matrix Ht_xy = S_x H_xy S_y; kept bonds Ht < 0, violating Ht > 0. K_a(x) = sum_kept |H_xy| a_y/a_x, v_a(x) = sum_viol |H_xy| a_y/a_x,
 local energy e_a(x) = H_xx + v_a(x) - K_a(x). Fixed-node energy F[a] = lowest eigenvalue of H_FN[a] = diag(H_xx + v_a) - (kept part), ground state phi.
(1) [exact] The fixed-node factor: e^{f_J(x)} = K_a(x) / W(x), W(x) = H_xx + v_a(x) - E'. Since K_a = H_xx + v_a - e_a:
      e^{f_J(x)} = 1 - (e_a(x) - E') / W(x).
    The Lanczos factor is u(x) = 1 + alpha (e_a(x) - E). So the fixed-node factor IS a Lanczos factor whose step size is local: alpha_x = -1/W(x) instead of one alpha for all x.
    (Numerical linear algebra: Jacobi = Richardson iteration preconditioned by the diagonal. Here the diagonal is H_xx plus the sign-violation potential.)
    Both factors are functions of the SAME local energy and the SAME one-swap sums at x. Toy check: identity to 2e-16.
(2) [exact, Hellmann-Feynman] dF/d ln a_x = g_a(x) = sum_{y viol} |H_xy| a_x a_y (rho_y^2 - rho_x^2), rho = phi/a.
(3) [exact to first order in the round's size c; envelope theorem] Apply a round a -> a e^{c d} and then the Lanczos factor at its optimal alpha_0. The gain that remains is
      dF_min/dc = g_L . ( d + alpha_0 (M d)/u ),   M d (x) = sum_y Ht_xy (a_y/a_x)(d_y - d_x),
    with g_L the gradient (2) at the Lanczos-stepped guide. Because alpha_0 is optimal, g_L is orthogonal to the Lanczos direction (e_a - E)/u.
    The bare gain is g_a . d. Surviving share s = g_L.(d + alpha_0 M d/u) / (g_a.d).
    Toy check (random sign, 60 states, 5 instances): slopes agree to 6 digits at a fixed alpha; at the free optimum they agree to 1% where the optimum is smooth (shares 0.31, 0.17 measured vs 0.31, 0.17),
    and fail where the optimum sits at a kink u(x) = 0 (shares 0.13, 0.12 vs 0.18, 0.26). Broken version (M term dropped) is off by a factor 2-3. Scripts: docs/theory/checks/2026-11-30_fn_overlap_check*.py.
    In the toy the surviving share falls from ~0.85 (small alpha) to 0.1-0.3 at the optimal alpha: the same size as our measured 0.38 (6x6) and 0.32(12) (8x8).
Reading: with d = c f_J ~ -c (e_a - E')/W, the round's direction differs from the Lanczos direction only through W(x). If W were the same for every configuration the round would be exactly a Lanczos factor and the final Lanczos step would absorb all of it.
 What survives is the part carried by the VARIATION of W(x), i.e. of the sign-violation potential, from configuration to configuration. That is the content of a round that the baseline does not have.
Consequence 1 (the tweak): both factors need only the one-swap sums of the base at x. A guide a |u| e^{c f_J[a]} with both factors computed ON THE BASE is exact, needs no stored copy, and costs the same as the baseline's own Lanczos step.
 So round 1 needs no copy at all: its surviving gain can be had exactly at baseline cost.
Consequence 2: an error of a stored copy along the Lanczos direction is absorbed by the final step in the same way (first order); only its part along the variation of W costs.
Collision with the records (not new as a formula): STORAGE 'WORD-MOMENT INPUTS' and the (b) fits of 11-18/19 found the round's correction is an explicit function of the base's one-swap ratios, (b) = 0.941 l + 0.720 f_J[A_0], l = ln|u|, with retention 0.946 at 6x6.
 What was never done: grade this exact reach-one guide at 8x8, where it costs the same as E1 and EJ (~1.3 H100-h), instead of storing it. New here: identity (1), the reason for the overlap (3), and the reading that only the variation of W survives.
Not covered: kinks where u(x) = 0; the round of the design uses f_J on the Lanczos-stepped amplitude (reach two), not on the base; second order in c; the sign of the final step (frozen here, own sign in the baseline).
Next rung, numbers written first: (i) 6x6 exact table, seconds with the GPU grader: F[chi_0 |u| e^{c f_J[chi_0]}] at best (alpha, c), against Lanczos only 0.7357 and the full round 0.5943. Prediction: it keeps >= 0.85 of the full round's extra gain (0.7357 -> 0.5943), i.e. <= 0.615 (60%, from the 0.946 of (b)). Kill: >= 0.70.
 (ii) 8x8 arm Eb: the same guide on B_0, exact, beside E1 and EJ. Prediction: E_Eb - E_E1 = -(2 to 4)e-5/site (50%; from P29's stored 1.55(56)e-5 at a kept share below one). Kill: within 1e-5 of E1.
Status: paper check DONE (derivation, toy check with a broken version, records searched). Confidence in (1) 99%, (3) 90% away from kinks.

## 2026-11-30 WHAT A SIGNED COPY MUST GET RIGHT: THE COST OF A COPY ERROR, SIGN AND AMPLITUDE TOGETHER (FN-lead, paper; PI: "do that on paper now")
Question: the copy from lap 2 on stores sign and amplitude in one signed pair-product sum b(x), fitted to the signed target t(x). Which errors cost fixed-node energy, with what weight, and does a fit of the amplitude alone see the flips?
Setting: for a signed guide psi a bond (x,y) is KEPT if psi_x H_xy psi_y < 0 and VIOLATING otherwise; H_FN[psi] keeps the off-diagonal on kept bonds and puts |H_xy| |psi_y/psi_x| on the diagonal at x (and the mirror at y) on violating ones. F[psi] = lowest eigenvalue. phi = |ground state of H_FN[t]|. r_t = |t_y/t_x|, r_b = |b_y/b_x|.
Derivation [exact; Rayleigh-Ritz on H_FN[b] with the ground state of H_FN[t] as trial; ten Haaf PRB 51, 13039 for the form of H_FN]: H_FN[b] - H_FN[t] is a sum over bonds, four cases:
 (kept in t, kept in b)            0
 (violating in t, violating in b)  |H| [ (r_b - r_t) phi_x^2 + (1/r_b - 1/r_t) phi_y^2 ]
 (kept in t, VIOLATING in b)       |H| ( sqrt(r_b) phi_x + phi_y / sqrt(r_b) )^2   >= 4 |H| phi_x phi_y
 (violating in t, KEPT in b)      -|H| ( sqrt(r_t) phi_x - phi_y / sqrt(r_t) )^2   <= 0
 F[b] - F[t] <= sum of these over all bonds. No expansion, valid for any size of error and any number of sign changes.
 At the self-consistent point phi_y/phi_x = r_t, with lam = ln(r_b/r_t) and w = |H_xy| phi_x phi_y:  0 ;  4 w sinh^2(lam/2) ;  4 w cosh^2(lam/2) ;  0.
Checked: 300 random instances (24 states, random signs, absolute and relative errors up to order one; 128 with sign changes): bound never violated; the closed forms equal the direct Rayleigh quotient to 3e-14; broken version (sign of the fourth case flipped) fails in 127. Script docs/theory/checks/2026-11-30_signed_copy_bound.py. Limits: b = t gives 0; b = const x t gives 0; sign frozen reduces to the 11-18 bound. Confidence 97%.
What it says, term by term:
 1. The weight of every term is w = |H_xy| phi_x phi_y: LINEAR in the amplitude of each end, not its square. A configuration with amplitude 1e-3 of typical, bonded to typical neighbours, weighs 1e-3, not 1e-6. This is the 11-27 result 'cost of one wrong row = 4 sum_y |H| a_x a_y' (D1), now as a bound per bond.
 2. A bond the copy turns from kept to violating costs AT LEAST 4 w, however accurate the amplitudes: first order, one-sided, no cancellation. A wrong sign on configuration x does this to every bond of x that the target keeps.
 3. A bond the copy turns from violating to kept costs nothing in this bound. So the costs are asymmetric: creating a violation the target does not have is expensive, removing one is free.
 4. On bonds violating in both, only the RATIO across the bond matters (lam), quadratically: the amplitude part already on record.
 5. On bonds kept in both, nothing matters: errors there only change the variance.
Does the present fit see the flips? NO. The pair-product fits so far (R1', S1_PP) use the log-ratio across blocked bonds with the sign frozen from outside: that is case 'violating in both' only. A copy trained that way has no term for cases three and four. For lap 2 it would ignore the flips exactly as the PI fears.
What the lap-2 copy must use (specification, not yet a tested recipe):
 - bonds drawn where the energy weighs them: x from the walkers, partner y along its bonds in proportion to |H_xy| phi_y/phi_x (as the old cx_c1fit bond term did); never Born weight on configurations;
 - on each drawn bond, the signed ratio of the copy against the signed ratio of the target: ratio error where both violate; a one-sided penalty of at least 4 per unit weight where the copy violates and the target keeps; nothing where both keep;
 - the unbounded parts (a ratio passing through zero) capped at the relaxed cost of a walled configuration, ~3 to 4 per unit weight (11-27 'after the FN state relaxes ... ~3 sum |H| a_x a_y'); the cap is an approximation, the bound is not;
 - because the model is a signed linear combination, the signed ratio is smooth through a sign change of b, so the penalty has a gradient that pushes a wrongly signed configuration back through zero.
 - per lap, on held-out walker bonds: the four sums themselves = the predicted copy loss in energy units, split into 'amplitude' (case two) and 'sign' (case three). This is the number that says whether the flips were stored.
Not covered: the bound uses the unrelaxed phi, so it overestimates near walls (hence the cap); it bounds the loss against the target, not the gain of the flip itself; whether a pair-product sum can reach low values of the sign term is a capacity question the equations do not answer.
Existing-data check that can fail (6x6 exact tables, CPU; numbers on record): the stored-sign arm of 11-27 (cycle2_ssign, sign copy with wrong weight 5.74e-7, exact amplitudes) lost 0.29e-6/site against its prediction. Evaluate the four sums for that copy against its target: the bound must be >= the measured loss and, with the cap, within a factor 3 of it. If the capped sum is below the measured loss, the cap is wrong; if it is 10x above, the bound is too loose to guide a fit.
Status: paper check DONE for 'which errors cost and with what weight'. The loss as a training recipe is a specification; its first test is the check above.

## 2026-11-30 Reading: arXiv:2510.02051 and arXiv:2606.13912 (FN-lead; main text and methods read through the alphaXiv page reader, not every appendix), and what they change: nothing in the plan
Ou, Huang, Ozolins arXiv:2510.02051: stochastic reconfiguration with a larger imaginary-time step for the phase than for the amplitude (ratio m = 4 or 11), so the amplitude does not collapse before the phase has learned. 6x6 only, 2745 parameters. At J2 = 0.5: E/N = -0.5004 against exact -0.503810, i.e. 3.4e-3 above exact (our 6x6 errors are ~1e-6). Their Fig. 3: the trained phase sits within +-0.04 rad of the Marshall rule at J2 = 0.5; they state that 49.76% of symmetrised configurations have a non-Marshall sign but small amplitude (overlap D = 0.9608) and that their phase network does not represent them. So the method reaches the Marshall sign without collapse; it does not leave it. Not a move beyond the sign we have.
Xue, Wang, Wang, Wei arXiv:2606.13912: for separated amplitude and phase networks, the phase force can be estimated by differentiating the local energy at fixed samples (their Eq. 6: sum_y H_xy psi(y)/psi(x) [O(y) - O(x)]), unbiased because the sampling law does not depend on the phase; lower variance than the usual covariance estimator far from an eigenstate, HIGHER near one (the covariance form is zero-variance at an eigenstate, the direct form is not); a minimum-variance mixture of the two. Tested on flux models; they state that real, zero-field problems 'would require a sign/nodal analogue rather than a literal phase estimator'.
 Bearing on us: (i) our wave function is real with a frozen sign, so the estimator does not apply as it stands. (ii) Our dead route C15 (sampled Hellmann-Feynman force of the fixed-node energy) already has the 'direct' form: a derivative of the sign-flip potential at fixed walkers, built from bond differences. The paper's own analysis says this form keeps a finite variance at the fixed point, which is the regime where C15 died (walkers needed 8e4 -> 2.5e8). So the paper explains C15's failure; it does not repair it. [conj, 20%] a covariance-type estimator of the same fixed-node force, mixed with the direct one, would have the missing zero-variance property; it needs the response of the walker distribution to the guide (forward-walking correlations), which is the hard part. No test proposed.
By-product, exact, checked on a toy to 2e-8 (docs/theory/checks/2026-11-30_phase_curvature.py): rotate the phase of a REAL state at one configuration x; the energy's curvature is 2 a_x^2 (K_x - V_x)/norm. It is negative exactly where V_x > K_x, i.e. where rule R1 flips. So the continuous-phase route has an unstable direction at a configuration if and only if the neighbour-sum rule flags it, and its first-order force vanishes identically at any real state (Control C: 'theta = 0 is a stationary point'). Relax-and-round is therefore R1 seen in the complex plane, not a larger move. (A full-matrix formula for collective rotations that I wrote first did NOT pass the same check and is not claimed.)

## 2026-11-30 The four-case bound against data: it HOLDS but is 22x TOO LOOSE; my weight statement was wrong (amp lead job 18332785, runs/j1j2/consol_6x6/c6_signbound/result.json md5 dada31a3, TRIED_IDEAS S153; relayed, not re-read by me)
Case: stored sign against its target, same amplitude (so only sign errors): measured F[b] - F[t] = 0.474e-6/site (1.8950 - 1.4210; the '0.29e-6' I quoted was a different difference, my error). Bound: kept->violating term 10.268 = exactly its floor 4 sum w; violating->kept -0.0007; total 10.27 = 21.7 x the measured loss. Capped at kappa 3: 16x. Both predictions (mine 'within 3x', 50%) MISSED; by the bar I wrote (>10x) the bound is too loose to guide a fit. Known cases pass (identity, constant, -1; closed form = per-bond Rayleigh).
What is WRONG in what I wrote and told the PI: 'a wrong sign on a low-amplitude configuration weighs linearly in its amplitude'. That is the unrelaxed bound. In the data the fixed-node state relaxes away from the wrongly signed rows and removes ~95% of that cost (measured / (4 sum w) = 0.046), and the measured loss sits within 1.3x of the BORN weight of the wrong rows (0.38-0.61 against 0.474). So in this case low-amplitude sign errors are cheap, quadratic in the amplitude, as a plain fit assumes. The lap-2 specification's one-sided penalty of 4w would overweight sign errors ~20x: WITHDRAWN.
Failing term, as an equation: the Rayleigh bound keeps phi fixed. A wrongly signed row x gets a wall (its kept bonds become violating, diagonal |H| a_y/a_x large), so phi_x -> ~0: the row is effectively deleted. Deleting a site from an eigenproblem costs, to leading order, phi_x^2 / R_xx with R_xx = sum_{m>0} phi_m(x)^2/(E_m - E) the resolvent at x, i.e. about phi_x^2 x (H_xx + v_x - E): Born weight times a local energy scale. [derived here, not yet checked on a toy; prediction for the same case: relaxed cost within a factor 2 of sum_{wrong rows} phi_x^2 W_x.]
What stands: the bound is exact; the classification (kept/kept free, violating/violating by ratio) stands; the asymmetry in sign errors is real but its size is set by relaxation, not by 4w.
Consequence for the loop, stated plainly: (i) good for copying: sign errors on tiny configurations cost little; (ii) the same fact means a correct flip on a tiny configuration GAINS little at the moment it is made (consistent with the 8x8 flip test, +1.05(0.55)e-6); its value can only come after the amplitude regrows there. One case only (round 0, alpha 0); the amp lead registers the relaxed-cost weight on two more arms before anything shapes the lap-2 loss.

## 2026-11-30 Relaxed cost of a wrong sign: my site-deletion formula FAILS; an empirical law fits six cases (amp lead job 18333378, runs/j1j2/consol_6x6/c6_relaxcost/result.json md5 5c371409, TRIED_IDEAS S154; relayed, not re-read by me)
My prediction sum_wrong phi_x^2 W_x: measured / predicted = 0.184 / 0.189 / 0.197 / 0.210 / 0.170 / 0.293 on the six cases: overpredicts 3.4-5.9x. REFUTED (my 55% for 'within 2x').
Failing term: 'a wrongly signed row is deleted'. It is not deleted; it is cut from its KEPT neighbours only, and W_x (140-260 on these rows) is the wrong energy scale: the resolvent at x is not local.
Empirical law (amp lead), fits all six: loss ~ kappa x 4 sum |H_xy| phi_wrong-end^2 over bonds the target keeps and that have exactly one wrongly signed end, with kappa = measured / P_born = 0.772 / 0.792 / 0.785 / 0.792 / 0.644 / 0.562. Measured losses 0.474, 0.772, 0.883, 0.938, 1.494, 2.915 (1e-6/site). Status: EMPIRICAL, range 0.56-0.79, no derivation of kappa.
So the cost of a wrong sign is the wrong configuration's own weight (amplitude squared) times its coupling to the neighbours it should have kept. Quadratic in its amplitude. My two statements of today on this weight (linear in amplitude; phi^2 W) are both withdrawn.

## WHICH STEP SIZE DOES THE SIGNED LANCZOS STEP WANT UNDER FIXED NODE? PAPER STEP (FN-lead, 2026-12-02)

Asked by the PI ("where is the paper check, not just scan alpha"). No run on alpha until this block is reviewed. [pull] logged: the amp lead
proposed a scan and I agreed to it before this existed.

Derivation.
1. [exact] u(x) psi(x) = psi + alpha (H - E) psi = |alpha| [(Lambda - H) psi](x), Lambda = E + tau, tau = 1/|alpha| (alpha < 0).
   One signed Lanczos step is one power-method step with shift Lambda. Row x flips iff E_L(x) - E > tau.
2. [exact] In the eigenbasis psi = sum c_n phi_n: the step multiplies c_n by (tau - e_n), e_n = E_n - E. Components with e_n < tau are damped
   relative to the ground state, e_n = tau is removed, e_n > 2 tau + (E - E_0) is AMPLIFIED with reversed sign. So tau is a filter edge:
   smaller tau (larger |alpha|) cleans low excitations and pumps high ones.
3. [exact] Variational optimum: the 2x2 problem in span{psi, (H-E)psi}; for small variance tau_var -> m3/m2 = the (e_n^2 c_n^2)-weighted mean
   excitation energy. It balances magnitude and sign errors by their energy cost.
4. [exact] The neighbour-sum rule R1 is the same family with a row shift: u_x = 1 - (E_L(x) - E)/(H_xx - E) = (K_x - V_x)/(H_xx - E),
   one Jacobi step, psi' = -D^{-1} H_off psi, D = H_xx - E. "Which alpha" is "which shift tau(x)": constant (Lanczos) or H_xx - E (R1), or
   c (H_xx - E).
5. [exact] E_FN[g] depends on g only through sgn g and the ratios g(y)/g(x) on violating bonds (the sign-flip potential). So alpha enters
   E_FN through (i) the flip set {E_L - E > tau}, (ii) the magnitude |u| only on and next to violating bonds, and (iii) a guide zero at
   u = 0. Nothing ties tau_FN to tau_var. [conj] tau_FN <= tau_var when the trial's error is a sign error on rows of good amplitude (more
   flips are right), tau_FN = tau_var or flips harmful when the error is in the amplitude (rows with high E_L are bad amplitudes, not bad signs).

Known case and broken version: 4x4 periodic J1-J2, J2 = 0.5, Sz = 0 (12870 states), exact FN energies
(docs/theory/checks/2026-12-02_alpha_fn_toy.py). Identity 4 holds to 7e-14 .. 1e-11; alpha -> 0 returns the trial's own E_FN (broken version
of "the step does something"); E_0 <= E_FN <= E_var on every line. Energies above E_0, per site:
  trial                                   E_FN(trial)  alpha_FN/alpha_var   E_FN at 1.0   at alpha_FN   at 2.0    wrong-sign weight 0 -> 1.0 -> 1.5
  A  Marshall sign x exact amplitude      7.28e-3      ~1.25                1.560e-3      1.289e-3      2.45e-3   1.27e-2 -> 1.6e-3 -> 3.7e-4
  B  exact sign x noisy amplitude         4.43e-3      1.0                  1.213e-3      1.213e-3      4.82e-3   0 -> 7.8e-5 -> 2.2e-4 (flips WRONG)
  C  exact + 0.15 x seven low excited     3.31e-3      1.0 (sharp)          6.3e-6        6.3e-6        2.39e-3   6.9e-3 -> 7.8e-7 -> 1.7e-4
  tau_var: A 5.87 (m3/m2 5.72), B 7.64 (7.21), C 0.83 (0.76); H_xx - E spans 4-12.
  Row shift c (H_xx - E): A best at c = 0.5 (1.95e-3; R1 c = 1 gives 2.00e-3, worse than Lanczos 1.56e-3); B best c = 1-2 (1.37-1.39e-3);
  C best c = 0.25 (6.9e-4, far worse than Lanczos 6e-6). No single c serves all three.
  Kink vs flip at alpha_var (E_FN above E_0): A: old sign |u| 3.74e-3, new sign |u| 1.56e-3, new sign with the trial's own amplitude 1.27e-3
  (the flip carries it; |u| hurts a good amplitude). B: old sign |u| 1.153e-3 is BELOW new sign |u| 1.213e-3 (the flips cost 6e-5).
  C: old sign |u| 3.89e-3 vs new sign 6e-6.

Reading [toy, three trials, 4x4; not a statement about 6x6 or 8x8].
- E_FN(alpha) is a smooth single-minimum curve; alpha_FN sits in [1, 1.25] alpha_var in all three; 2 alpha_var is worse than alpha_var in
  all three (by 1.6x to 380x of the residual). The amp lead's [conj 55%] "falls to 1.5-2 alpha*" has no support here.
- The shift moves beyond alpha_var only in A, the pure sign-error case, and gains 17% of the residual there. So alpha_FN/alpha_var is a
  DIAGNOSTIC of which kind of error the trial has, not a free knob.
- The sign of (new-sign |u|) minus (old-sign |u|) tells the same thing: negative when the flips are right (A, C), positive when the trial's
  sign was already right (B). At 8x8 it is negative, K - E1 = -9.1(9)e-5 (S159, tail-affected): [conj 60%] the 8x8 flips are net right,
  to be settled by KINK vs FLIP with the wall filled.
- S155 (6x6, full round with f_J: E_FN falls to 2 alpha*) is not contradicted: there f_J rebuilds the magnitude, so alpha acts through the
  flip set alone, and in A the wrong-sign weight keeps falling to 1.5-2 alpha_var. [conj 55%] the sign wants a smaller shift than the
  magnitude does; sign and magnitude should take their shifts separately (toy part 2 pending).

Not covered: the size dependence (tau is a total-energy shift; whether tau_FN/tau_var is size independent); trained trials (the three toys
are synthetic); complex guides; statistical cost (smaller tau puts more rows near u = 0).
Next rung (existing 6x6 exact tables, inside the registered KINK vs FLIP job, no new 8x8 run): E_FN[s_alpha |u_alpha| B_0] at alpha = 1,
1.25, 1.5 alpha*. Pass (alpha is a real lever): minimum at >= 1.25 alpha* with a gain >= 15% of (b)'s residual. Kill: minimum at alpha*
within 5%. Prediction: minimum at 1.0-1.25 alpha*, gain < 15% (65%).
Status: NOT DONE: review of this block by a worker without the conclusion; toy part 2 (sign-only scan).

Toy part 2 (same script, `--part2`; first version dropped the old sign, output discarded): sign of the alpha step with three amplitudes.
E_FN above E_0 per site; mult = alpha/alpha_var of the SIGN; amplitude |u| always at alpha_var.
  trial   sign-only, trial's own amplitude: best (mult)   sign + |u_var|: best (mult)   sign + max(|u_var|,0.3): best   old sign, kink filled
  A       3.9e-4 (1.5-2.0)                                1.47e-3 (1.5-2.0)             1.29e-3 (1.5-2.0)              3.95e-3
  B       4.44e-3 (0.5; every flip costs)                 1.18e-3 (0.5)                 1.17e-3 (0.5)                  1.143e-3  <- best of all
  C       3.3e-3 (0.5; needs the step's amplitude)        6.3e-6 (1.0)                  8.1e-5 (1.0)                   3.43e-3
Reading [toy]: (i) A: with a good amplitude kept, the sign alone wants 1.5-2 alpha_var and reaches 3.9e-4, 3.3x below the best joint step
(1.29e-3): there the sign and the magnitude do want different shifts, and |u| damages a good amplitude. (ii) B: no flip helps at any
shift; the old sign with the kink filled is best. (iii) C: sign and magnitude belong together at alpha_var; separating them loses 13x.
So the [conj] "separate shifts" holds in A only: it is conditional on the error being a sign error over a good amplitude. Filling the
kink under the old sign changes little in A and C (3.74 -> 3.95e-3, 3.89 -> 3.43e-3): there the whole (new sign) - (old sign) gap is flip
gain. In B it is the best guide. KINK vs FLIP on the 6x6 tables tells which trial our base resembles; the reading rule is unchanged.
Status: NOT DONE: worker review of the block.

Review of the block (Opus worker via the amp lead, docs/theory/checks/2026-12-02_alpha_block_review.md, 0e6e0ca) and my corrections (FN-lead 12-02):
- Item 2, completed: e_n < tau damped; tau < e_n < 2 tau + (E - E_0) damped AND sign-reversed; above that amplified with reversed sign;
  nothing is amplified when tau > (E_max + E_0)/2 - E.
- Item 3, corrected (I re-derived it: orthonormal basis psi, r/sqrt(m2); H = [[E, sqrt m2],[sqrt m2, E + m3/m2]]): [exact]
  tau_var = [m3 + sqrt(m3^2 + 4 m2^3)] / (2 m2) = m3/m2 + m2^2/m3 + ...   My "[exact] tau_var -> m3/m2" was the small-variance limit only.
  m2 and m3 are extensive, so m2^3/m3^2 grows like N and tau_var -> sqrt(m2) at large N. Any transfer of tau_FN/tau_var between sizes must
  use the exact form; this is a first statement on the size dependence listed under 'Not covered'.
- Item 4 holds where H_xx - E > 0 on every row (toy: 3.96-12.39; not checked at 6x6 / 8x8).
- Item 5, completed: E_FN is discontinuous in alpha where a row passes through u = 0 (toy C, one row: 3.32e-3 on the same-sign side,
  8.01e-3 just flipped, per site). A row flipped at tiny |u| costs a finite amount, so E_FN(alpha) is a step function between flip events
  and "smooth single-minimum curve" in my reading is withdrawn: single minimum on the grid, not smooth.
- Toy: trial C depends on eigsh's choice inside degenerate levels (changes run to run at ~1e-4 per site); C's numbers are good to ~1e-4
  only. The script has no asserts; the bounds were read by eye.
Status of the paper step: DONE with these corrections (derivation, review, known case with broken version, pass/kill line). The readings
marked [toy] stay conjectures for 6x6 and 8x8.

Next rung, RESULT (amp lead, job 18379933, 6x6 exact tables; STORAGE_PROBLEM 'ALPHA OF THE SIGNED STEP, 6x6 RESULT', TRIED_IDEAS S161,
ce356f4; relayed, not recomputed by FN-lead): KILL fires. E_FN of the signed step has its minimum at alpha* on both stored signs:
bare E_FN (1e-6 per site) at 1.0 / 1.25 / 1.5 alpha*: bad sign 1.651 / 2.448 / 3.554; S_R1 0.957 / 1.004 / 1.115. Sign-only with the
filled alpha* amplitude at 1 / 1.5 / 2: bad sign 1.651 / 1.661 / 1.702. Fill 0.3 vs 0.1 changes <= 0.002. My prediction (minimum at
1.0-1.25, gain < 15%) held; toy trial A's "the sign alone wants 1.5-2 alpha_var" does NOT carry to our 6x6 signs. Closed: alpha of the
signed step is not a lever at 6x6; the baseline K stands; no 8x8 alpha scan. Open and parked (lap-2 question): the grader's two-step
number N falls with a larger first step on S_R1 (0.7555 / 0.7147 / 0.6814) while the bare energy rises.

## WHICH LOSS FOR A SIGNED COPY: WHY THE DIRICHLET FORM OVER-CHARGES A WRONG SIGN (FN-lead, 2026-12-03, paper step)
Question: Astra found the signed Dirichlet form charges a wrong-sign row 10.27e-6 where the true cost is 0.47-0.61e-6 (~20x). Which term?
Notation: t target (guide), phi its FN ground state, copy c = m phi (m may be negative), kept / viol = bonds of t with
t_x H_xy t_y < 0 / > 0, K_x = sum_kept |H_xy| phi_y/phi_x, V_x = sum_viol |H_xy| phi_y/phi_x.
1. [exact] <c|H_FN[t] - E_FN[t]|c> = (1/2) sum_kept |H_xy| phi_x phi_y (m_x - m_y)^2 =: D_kept[m].  (adopted loss; STORAGE l.3462)
2. [exact] <c|H_FN[c]|c> = <c|H|c>: a guide's own FN Hamiltonian has the plain variational energy in that guide. So the
   true object right below R_t[c] in the chain R_t[c] >= E_var[c] >= F[c] is E_var[c], which knows the copy's OWN signs.
3. [cond: t_y/t_x = phi_y/phi_x on the violating bonds] E_var[c] - E_FN[t] = D_kept[m] - D_viol[m] (per <c|c>),
   D_viol[m] = (1/2) sum_viol |H_xy| phi_x phi_y (m_x - m_y)^2. Derivation: a violating bond gives H_FN[t] the diagonal
   |H|(t_y/t_x c_x^2 + t_x/t_y c_y^2) and gives H the off-diagonal 2|H| phi_x phi_y m_x m_y (in t's gauge); the difference
   is -|H| phi_x phi_y (m_x - m_y)^2 under the condition. No 1/c anywhere; the wall enters only through the condition.
4. [exact consequence of 3] one wrong-sign row x (m_x = -1, neighbours +1): D_kept charges 4 phi_x^2 K_x; the variational
   cost is 4 phi_x^2 (K_x - V_x). The missing term is -4 phi_x^2 V_x: a flip turns x's violating bonds into kept ones, and
   the Dirichlet form of t cannot see that. Check: cost < 0 iff V_x > K_x, which is rule R1 (already in the account). 
5. [derived] The 20x: rows that flip are the marginal ones, K_x ~ V_x. Over-charge = K_x/(K_x - V_x); 20x means
   (K - V)/K ~ 5% on those rows. The residual 0.61 -> 0.47 (E_var vs true FN cost) is relaxation of phi, second order.
6. [reading] At 8x8 the same formula says why a flip on the bare amplitude gains nothing (S164): the gain of a flip is
   4 phi_x^2 (V_x - K_x), small on marginal rows unless the amplitude is also changed; with |u| -> 0 on those rows the
   ratios phi_y/phi_x in K and V change, which D_kept - D_viol sees and a sign-only label does not. [conj, 50%]
Candidate loss for the signed copy: D_kept[m] - lambda D_viol[m], lambda in [0,1]. lambda = 0: adopted form, stable,
over-charges signs by K/(K-V). lambda = 1: variational energy on the target's fixed pool (correlated sampling around
phi), right charge, indefinite, same reach cost (c on neighbours). Not new as a measurement: S153 computed the four
bond sums (kept/kept, viol/viol, kept->viol, viol->kept) at 6x6 on 11-30.
Checked: limits m = 1 (zero), single flip (R1), sign of each term; second route = item 2 directly. Confidence in 1-4: 85%.
Not covered: the a_t stand-in for phi (S24's wall term returns through the condition in 3); stability of lambda = 1
on a fixed pool; whether the fit, not the loss, limits the copy.
Existing-data rung (no run): from S153's stored sums, does D_kept - D_viol reproduce 0.61e-6 where D_kept gives 10.27e-6?
Pass: within 30% of 0.614e-6. Kill: still above 3e-6 (then the over-charge is not the violating-bond term). Prediction: pass, 70%.
Status: NOT DONE (no reviewer yet; existing-data rung not read).
REVIEW + EXISTING-DATA RUNG (12-03; STORAGE 'WHICH LOSS FOR A SIGNED COPY: REVIEW + EXISTING-DATA RUNG', 278e444, S167):
- Rung PASS: D_kept 10.554, D_viol 9.899, difference 0.655e-6 (literal m) / 10.267, 9.723, 0.544e-6 (m = +-1), against
  0.614e-6 (+6.7% / -11%); against the measured FN loss 0.474e-6: +38% / +15%.
- Reviewer (cold): items 1, 2 true. Items 3, 4 true only under the stated condition; in general
  E_var - E_FN = [D_kept - D_viol + R]/<c|c>, R = sum_x m_x^2 phi_x^2 (V_x - V^t_x). R is 46% of the FN error on a 4x4
  sign-only copy; the condition is exact only for an eigenvector. At 6x6 the ratio is 0.994-1.006 by weight, so R is small there.
- My corrections: item 3's tag stays [cond] and R is its missing term off the condition; item 4's flip rule is against E_var[phi], not E_FN.
- Consequence: lambda = 1 is a 95% cancellation of two sums and carries R; not adoptable as a loss without R measured at 8x8.
  With S166 (flipped rows carry 1.3e-4 of the weight near the trained network) the sign charge is not what limits a
  good-start round; the question matters only for bad starts (G1, G3).
Status: DONE (reviewed; rung read). Loss choice for bad-start rounds: open.

## HOW LARGE IS A SECOND ROUND AT 8x8? (FN-lead, 2026-12-03, estimate from existing 6x6 records, [conj, 40%])
6x6 stored loop O2b (C9): E_FN rel 2.37e-5 -> 1.41 -> 1.09 -> 0.926: stored gains 9.6, 3.2, 1.6e-6, copy loss 5.7-6.4e-6
per round, so the exact rounds behind them are ~15.6, 9.2, 7.6e-6: each ~0.6-0.8 of the one before.
Scaled to 8x8 (round 1 exact = P0 -> K = 1.88(15)e-4): round 2 exact ~1.1e-4, round 3 ~0.8e-4. Break-even against
training from step >= 1000 is ~5e-5 per round, i.e. a copy keeping ~45% of round 2. Weak point: at 6x6 the step factor
u is within 0.3% of 1, at 8x8 +-5%, so the 6x6 ratio need not transfer. Only an 8x8 stored round measures it.

## WHAT SETS THE COPY'S LOSS AS A SHARE OF THE ROUND'S GAIN (FN-lead, 2026-12-07 20:31, paper step)
Question (PI's rule: the loop works while the copy loses less than the round gains): what fixes loss/gain?
Setting: state psi, step g (state psi e^g), Born-weighted mean <a,b> = sum psi^2 a b / sum psi^2, r = E_L - E.
1. [exact to second order in g] E(g) = E + 2<g,r> + Q[g], Q the second-order form (Dirichlet form of g plus E_L-fluctuation terms), B its bilinear form.
2. [exact, from 1] One-parameter step g* = alpha r with the best alpha: alpha = -<r,r>/Q[r], gain G = Q[g*] = -alpha <r,r>.
3. [exact, from 1-2] Copy f = P g* = Born-weighted least-squares fit of g* in the copy's class, e = g* - f, eps^2 = <e,e>/<g*,g*>:
     loss L = E(f) - E(g*) = 2 eps^2 G - 2 B(f,e) - Q[e].
   With eta^2 = Q[e]/G and beta = B(f,e)/G:   L/G = 2 eps^2 - eta^2 - 2 beta.
   Generic case (the error is as rough as the step, eta^2 ~ eps^2, and beta ~ 0):   L/G ~ eps^2.
   In words: the copy loses the same share of the round's gain as the share of the step's mean square it fails to fit.
4. [exact, from 1] Fit noise n on top (copy f + n, n not part of g*): extra loss 2<n,r> + 2B(f,n) + Q[n]; this part does
   not scale with G. So  L_k = eps_k^2 G_k + (noise term)_k: a proportional part set by the class and an absolute part set by the fit.
5. [reading of the records with 3-4] Across chains the loss scales with the chain's gain (the eps^2 part); within a chain
   it looks constant while G shrinks (eps_k^2 grows as the step becomes a longer-range function of the base, plus the
   noise floor); S168's blow-up is the noise term off the pool. The loop rests where G_k (1 - eps_k^2) = noise term.
6. [conj, 55%] From a poor start eps^2 is smaller than from a trained one: at a trained network the step is first-order
   orthogonal to what the class holds (SR stationarity, checked 12-03: share ~0 in the network's own directions); far
   from convergence a large part of the step lies inside the class. If so the stored loop from a poor start gains
   strongly at first and rests near the level the copy's class can represent.
Known case (docs/theory/checks/2026-12-07_copy_loss_toy.py, 4x4 exact, trial = exact state x smooth noise 0.002-0.03):
  law vs exact L/G: 0.433 vs 0.434, 0.870 vs 0.871, 0.381 vs 0.382, 0.824 vs 0.826 (step rms 0.002-0.008); at step rms 0.024:
  0.415 vs 0.400, 0.893 vs 0.870 (third order enters). Broken version (cross term dropped): 0.569, 0.928, 0.517, 0.890.
  Generic eps^2 alone: within 0.03-0.08 of exact. Noise law: 0.024 vs 0.024, 0.008 vs 0.008. A first toy with near-zero
  amplitudes left the second-order regime (G_2nd != G_exact); discarded.
Prior results: 8x8 round 1 held-out ratio 0.125 -> predicted L/G 0.016 + noise; measured (1.3e-4 trimmed minus 1.14(10)e-4)/1.3e-4 ~ 0.12 +- 0.1.
  8x8 round 2 ratio 0.93 -> 0.86; the amp lead's 4.0e-5 of 4.7e-5 is the same formula, so it is not independent evidence.
  The exact 6x6 chains (S51, S58, S109, S114, C9) have graded q_k per round and fit errors on file: the independent check.
Not covered: fixed node on top (the law is for the variational energy); fits not Born-weighted (tempered pool); steps with a
  heavy tail (max|g| >> rms: third order); the 1 + alpha r form against e^{alpha r}; sign changes.
Next rung (existing data, no run): for every stored 6x6 round with an exact grade, q_pred = 1 - eps_k^2 from the stored
  held-out fit error against the measured q_k. PASS: |q_pred - q_k| <= 0.15 on at least 3 of 4 rounds with q_k > 0.3.
  KILL: no relation (rank correlation < 0.5). Between: the noise term or FN matters; read which rounds miss. Prediction: pass, 60%.
Status: NOT DONE (no reviewer yet; existing-data rung not read). Confidence in 1-4: 85%.

## HOW THE SIGN GETS CORRECTED (FN-lead 2026-12-07, takeover deliverable 4; paper account, status NOT DONE: flip weight at the poor start not yet measured)

1. [exact] One step: psi'(x) = psi(x) - alpha [(H - E) psi](x) = (1 + alpha E - alpha H_xx) psi(x) - alpha sum_{y != x} H_xy psi(y).
   The new sign at x is the sign of a weighted sum: the configuration's own value with weight (1 + alpha E - alpha H_xx) > 0, and each connected
   configuration y with weight -alpha H_xy. For H_xy > 0 (the frustrating bonds in the Marshall frame) a neighbour pulls x toward the sign opposite to its own;
   for H_xy < 0 toward its own sign.
2. [exact] In ratio form psi'(x) = psi(x) u(x), u(x) = 1 - alpha (E_L(x) - E). The sign flips exactly where alpha (E_L(x) - E) > 1: the local energy lies
   more than 1/alpha above the mean. Since E_L(x) - H_xx = sum_y H_xy psi(y)/psi(x), this needs |psi(x)| small against its neighbour sum AND the neighbour sum
   opposing psi(x). So a step can only flip configurations whose amplitude is small relative to their neighbours' (next to a node), and only where the neighbours
   outvote them.
3. [cond: alpha from the two-state minimisation] The energy change of the flips alone is the SN - P0 split (S164): gain_flip = sum over flipped rows of the
   wrong-sign cost removed, 4 phi^2 (K_x - V_x) per row (item (a), signed-copy loss). It is bounded by the Born weight of the flipped rows times their mean
   (E_L - E); small flip weight means small flip gain whatever the map does to the count.
4. Records. 6x6 from Marshall, exact map at fixed amplitude: wrong-sign count 4643 -> 124 in 6 rounds, x1.72-2.13 per round, no floor (S163); flip share of
   the gain f = 1.000 there. 8x8 at trained M1: flipped rows carry 1.3e-4 of Born weight, f = -0.06(6) (S164, S166): nothing left to correct. 8x8 stored
   sign-only rounds from a bad sign (A50): 2.6e-3, 5.0e-4, 5.1e-5, ~0 per round. So the correction works exactly at 6x6 and stored at 8x8 from a bad sign; it
   is spent near a trained network.
5. Open, existing-data rung (registered, amp lead ask B): at rb8_prod step 100 the pool gives w_flip (Born weight of u_1 < 0) and the flip-only share f_1 of G_1.
   Decision line written before the number: f_1 < 0.1 -> the stored chain may drop flips at this start, and deliverable 4 rests on A50 + S163 with this account;
   f_1 >= 0.1 -> the stored chain is losing a resolved part of each round, and a sign round (A50 class on psi_k) is specified on paper before any run.
   Prediction [conj 60%]: f_1 < 0.1, because step 100 already has var only 1.78x M1's and the pair-product part fixes most signs early; w_flip ~ 1e-3.
6. Not covered: sign and amplitude stored together from a start bad in both (never run at any size); whether the 6x6 no-floor behaviour holds at 8x8 with
   stored (not exact) flips beyond A50's four rounds.

### CORRECTION to 'WHAT SETS THE COPY'S LOSS' after review (FN-lead 2026-12-07; review: docs/theory/checks/2026-12-07_copy_loss_REVIEW.md)
The algebra (items 1-4) holds with two fixes: Q must be centred, and item 3 needs the copy to be a psi^2-weighted projection. My reading
"generically L/G ~ eps^2" is WRONG. Clean form (reviewer, checked to 5 digits; I re-derived it): L = Q[e] - 2 alpha <s, e>, s = A r - lambda r.
The loss is the curvature of the energy along the ERROR, not the size of the error: L/G ~ eta^2 = Q[e]/G. At fixed eps^2 = 0.05 the reviewer's toy gives
L/G = -0.002, 0.013, 1.66 from the smoothest to the roughest error. So a copy with a small fit error can still lose the whole round if its error varies
strongly between connected configurations, and 1 - eps^2 is an upper bound on the kept share only for errors no rougher than the step.
Consequences: the registered q_pred = 1 - eps_k^2 is kept as a line but is no longer my prediction; the predictor is eta_k^2 (registered by the amp lead,
STORAGE amendment 3, 4k-row Born subsample per round). The stall rule becomes: last useful round is the last k with G_k (1 - eta_k^2) > 3 sigma_diff.
Not covered by the law at all (review caveats i, iv): rows where u changes sign, and the fixed-node energy as the graded functional. Status: NOT DONE.

## THE NEIGHBOUR-SUM SIGN AT THE COST OF THE LANCZOS SIGN (FN-lead 2026-12-07, step back asked by the PI; status NOT DONE: 6x6 existing-table rung outstanding)
1. [exact, STORAGE l.1990] psi = S a, B(x) = sum_{y != x} H_xy S_x S_y a_y / a_x, so E_L(x) = H_xx + B(x). R1 flips x iff B(x) > 0, i.e. iff E_L(x) > H_xx.
2. [exact] The Lanczos sign flips x iff u(x) < 0, i.e. iff E_L(x) > E + 1/|alpha|. Both rules are a threshold on the SAME number E_L(x); R1's threshold is the
   row's own diagonal energy, the Lanczos threshold is one global number. R1 is the step (Lambda - H) psi with the shift Lambda = H_xx chosen per row.
3. [counting] On a STORED amplitude a, B(x) needs a at the neighbours of x only: the one-swap ratios already computed for E_L(x). Cost = the Lanczos sign's
   (~0.5 H100-h per round at 8x8). The recorded 23 H100-h (STORAGE 'SIGN RULE IN THE DESIGN' l.3263) is for R1 on G = a|u|, the amplitude AFTER the current
   round's Lanczos factor and before it is stored: u(y) at every neighbour y needs E_L(y), 1 + z ~ 145 calls per row.
4. So the cheap rule is R1 one round late ("lagged R1"): in round k flip iff E_L[psi_{k-1}](x) > H_xx, with psi_{k-1} the stored state. The |u_k| factor
   enters the sign in round k+1, when it has been stored. Extra cost over the Lanczos sign: none; the pool already holds E_L(x) and H_xx.
5. Scaling [conj 65%]: R1 compares two order-one sums per row (violating against keeping neighbours); no global step size enters, while the Lanczos threshold
   1/|alpha| grows with N. So lagged R1 should keep flipping at 10x10 where the Lanczos sign stops.
6. Prior results. 6x6 exact amplitudes: R1 fixed after round 0 gives N_3 0.368, redone every round 0.359 (S100): the sign changes little from round to
   round, which is what the lag needs. R1 on a stored amplitude: precision/recall 0.991/0.927 (l.1890). 8x8 from trained M1, R1 on gated rows: no gain,
   +1.06(0.55)e-6 (S136), diagnosed cause the amplitude copy (R^2 0.251), start already trained (S138); it does not bind a poor start.
7. Not covered: R1 lowers E_var for single flips; simultaneous flips add 8 sum_{bonds inside F} h_xy (R1a) and the FN penalty term moves too (l.1999).
   Storing the R1 sign in one signed copy with the amplitude is as untested as storing the Lanczos sign.
8. Next rung, existing 6x6 exact tables (CPU, no network): three exact amplitude rounds with lagged R1. PASS N_3 <= 0.45e-6, KILL >= 0.70e-6
   (references: R1 on G 0.368, Lanczos sign 0.373, no flip 0.958). Prediction 0.37-0.42 [65%]. Broken version: threshold E instead of H_xx must differ.
   At 8x8, free from the poor-start pool: Born weight of rows with E_L > H_xx beside the weight of u_1 < 0, and their overlap.
   REVIEW (worker, 12-07; docs/theory/checks/2026-12-07_neighbour_sum_REVIEW.md): items 1-3 hold; item 4 holds on cost (60-125x cheaper than R1 on a|u|), with three
   corrections I accept: (a) the lagged and current signs disagree on rows next to a Lanczos flip (4x4 toy: 0.3 / 2.6 / 10.7% Born weight at alpha -0.002 / -0.01 / -0.05);
   (b) the rule must set the sign absolutely, S_k = sgn(-sum_{y != x} H_xy psi_{k-1}(y)), replacing the Lanczos sign, not toggling after it; (c) the single-flip energy
   guarantee is for psi_{k-1}, and all R1 flips applied at once can RAISE the energy (toy: -1.068 -> -0.922). Item 5 (scaling) unchecked. The 6x6 rung decides (c).

## HOW THE SIGNS GET CORRECTED IN THE LOOP, AND WHERE THAT STOPS (FN-lead, 2026-12-08; paper only, not yet reviewed)

Write the state as psi(x) = s(x) a(x), s = +-1, a > 0, H real symmetric, N = sum a^2.
1. [exact] E[s, a] = (1/N) [ sum_x H_xx a_x^2 + sum_{x != y} H_xy a_x a_y s_x s_y ]. At fixed a, choosing s is an Ising problem with
   couplings J_xy = H_xy a_x a_y on the configuration graph; it is frustrated exactly where H is not sign-free. Local field
   h_x = - sum_{y != x} H_xy a_y s_y; flipping row x changes N E by 4 a_x s_x h_x.
2. [exact] The neighbour-sum rule is s_x <- sgn(h_x): zero-temperature single-spin relaxation of that Ising energy. Applied one row at
   a time it never raises E and stops at any state where no single flip lowers E (a single-flip minimum). Applied to all rows at once
   it is the parallel update, which can raise E and can cycle with period 2 (the 4x4 toy rise -1.068 -> -0.922 is this).
3. [exact] Therefore the rule cannot repair a sign error that needs several rows flipped together (a cluster whose joint flip lowers E
   while each single flip raises it). It is a clean-up of isolated wrong rows, not a driver.
4. [cond: start comes from energy-minimising training] Such a start is already close to a single-flip minimum of its own amplitudes,
   because a row with s_x h_x < 0 is a row where shrinking a_x through zero lowers E continuously, which training does. Measured: 0 of
   449,920 Born rows on the 8x8 bad start (pool_stats.json). So on any trained start the rule has almost nothing to do in round 1.
5. [exact] The Lanczos step psi' = psi - alpha (H - E) psi gives psi'_x = c_x psi_x + alpha h_x-type term with c_x = 1 - alpha (H_xx - E):
   the same field, plus an inertia term proportional to the row's own amplitude. It is linear, so it has no sign minima: iterated
   exactly it converges to the ground state from any start with overlap. Signs change only where the amplitude passes through zero,
   and clusters flip together because their amplitudes shrink together. In the exact loop sign correction never stalls; its rate is
   the rate at which the excited components decay.
6. [conj, 70%] So in the stored loop the signs stall for the same reason the amplitudes do, but decided on the near-node rows:
   a round moves a row's sign only if the step's change of psi at that row exceeds the copy's error at that row. Near the node
   |psi| is small, the copy's relative error is largest (the log-of-a-vanishing-amplitude term), so sign correction stops EARLIER than
   the energy gain does. Stall rule for signs: round k still corrects signs while the step's change exceeds the fit error on the rows
   with |psi| below the fit's absolute error floor; the Born weight of those rows is the sign disagreement that can never be removed.
7. [conj, 65%] Predictions for the bad-sign start, written before it runs: (a) the neighbour-sum rule flips less than a tenth of the
   measured sign disagreement with the best network in round 1; (b) the disagreement falls round by round through the Lanczos step,
   by about the same fraction as the energy gap closes; (c) it levels off at the Born weight of rows below the copy's error floor,
   which for the present class is of order the 8.5e-4 found on the amplitude-bad start (98% of it near the node); (d) each stored
   copy re-introduces isolated wrong rows of about its own near-node error, and these are what the neighbour-sum rule removes
   from round 2 on. Kill: (a) fails if the rule flips more than half of the disagreement; (b)-(c) fail if disagreement stays flat
   while the energy still gains, or falls well below the floor weight.
8. Cost of a wrong sign: N dE = 4 a_x |h_x| per isolated wrong row, linear in the row's amplitude, so a disagreement concentrated
   near the node costs far less energy than its Born weight suggests. Open on paper: the energy held by the floor in item 6 against
   the 1e-5 bar. Not covered: clusters that the linear step is too slow to flip within the rounds we can afford (rate = alpha times
   the excitation energy of that cluster's mode).

### ENERGY HELD BY A SIGN DISAGREEMENT, AND THE TWO OPEN POINTS OF THE SECTION ABOVE (FN-lead, 2026-12-08 evening; paper, not yet reviewed)

9. [exact; convention] The code writes u_k = 1 + alpha_k (E_L - E_k) with alpha_k < 0 (ansatz/code/s3_targets.py l.11; 6x6 record
   alpha_1 = -0.10, delta_today 11-17 23:18). This is item 5's psi' = psi - alpha (H - E) psi with alpha = -alpha_k > 0. A row flips
   iff E_L(x) - E > 1/|alpha_k|. No sign discrepancy between paper and code.
10. [exact] Why every neighbour-sum flip row is a Lanczos flip row. Both rules are thresholds on the same number E_L(x) - E:
    neighbour-sum at H_xx - E (item 1: flip iff B(x) = E_L - H_xx > 0), Lanczos at 1/|alpha|. So the neighbour-sum set is inside the
    Lanczos set for every row iff 1/|alpha| <= min_x H_xx - E. Since H_xx >= -N/4 (classical bound at J2 = J1/2), it is enough that
    1/|alpha| <= N (|e| - 1/4): 15.9 at 8x8, 9.1 at 6x6. The two-state minimum gives 1/alpha = Delta/2 + sqrt(Delta^2/4 + mu_2), with
    mu_2 the energy variance and Delta = mu_3/mu_2 the mean excitation energy of the residual: order one near a good state, at most
    order sqrt(N), against a threshold of order N. So the inclusion holds at every size from 8x8 on [cond: 1/|alpha_1| < 15.9 at 8x8,
    value to be stated by the amp lead], and the neighbour-sum set is the far tail of the Lanczos set.
    Consequence: the rows the Lanczos step flips and the neighbour sum does not are rows with B(x) < 0, where a bare sign flip at
    the old amplitude RAISES the energy. They are right only together with the step's amplitude factor |u| (the amplitude passes
    through zero, item 5). This is the S164 record (flip-only share -0.06) and it means a stored Lanczos sign without its stored
    amplitude is harmful, not neutral.
11. CORRECTION of item 8. "Linear in the row's amplitude, so it costs far less than its Born weight suggests" is wrong near an
    eigenstate: there sum_y H_xy psi_y = (E - H_xx) psi_x, so the vote |h_x| is itself proportional to a_x and the single-flip cost
    is 4 p_x (H_xx - E), p_x the Born weight: no discount for small rows.
12. [exact to leading order in the weight of F] Take K as the reference state (energy E_0) and F a set of rows where a state's sign
    is opposite to K's. Whatever the amplitudes, the lowest energy with those signs is reached by letting the amplitude on F go to
    zero, and  E - E_0 >= <K_F| (G_FF)^{-1} |K_F> / <K|K>,  G = sum_{n>0} |n><n| / (E_n - E_0) restricted to F.
    It bounds the fixed-node grade too: the fixed-node state carries the guide's signs and E_FN >= <psi_FN|H|psi_FN> (ten Haaf).
13. [cond: F rows not strongly connected to one another] G_xx lies between (1 - p_x)^2/(H_xx - E_0) (Cauchy-Schwarz) and 1/gap; a
    basis row's spectral weight sits around H_xx with width sqrt(sum_y H_xy^2), far above E_0, so G_xx = 1/(H_xx - E_0) up to
    (width/(H_xx - E_0))^2 (about 5% at 8x8). Hence
        (E - E_0)/|E_0|  ~=  (1 - <H_xx>_F / E_0) D_K  ~=  (2/3) D_K,
    D_K = K's Born weight on F (NOT the other state's), using <H_xx> = E_0/3 for a singlet.
14. Against the bar. Relative 1e-5 needs D_K <= 1.5e-5. Item 7(c) guessed a floor of order 8.5e-4 for the present class: if that
    weight is also K's weight, the floor holds about 6e-4 relative, sixty times the bar, and my statement to the PI (12-08) that the
    near-node sign disagreement "probably does not block the target" is wrong. It also reopens the reading of the amplitude-bad start:
    its measured disagreement 8.51(40)e-4 is weighted by ITS Born distribution; with K's weight of the same size, signs would force
    up to 5.7e-4 of its 9.6e-4 gap, i.e. it would be sign-limited as much as amplitude-limited (my 14:55 reading rested on a 1e-3
    line that had no conversion to energy).
    Decided by one number from existing data (rows and both log-amplitudes are stored): D_K and sum_F p^K_x (H_xx - E_0)/|E_0| on
    the disagreement set of the 8x8 bad start. Registered before the number: D_K < 3e-5 -> signs hold less than 2e-5, the start is
    amplitude-bad as said, the floor question moves to the bad-sign start; D_K > 2e-4 -> signs force more than 1.3e-4 of the gap,
    the "sign-good start" label is withdrawn and the stall of the SIGN near the node is the binding term for the 1e-5 bar.
    Prediction [conj, 55%]: D_K between 1e-4 and 8.5e-4 (rows near one state's node are near the other's).
    Caveat: K is not the ground state. The bound is exact against the true ground state; against K it holds for disagreement
    weights whose cost exceeds K's own fixed-node error. Two equally good networks may disagree on some weight D* at no energy
    cost to either; D* (two independent best networks, existing data if both are stored) calibrates what "unremovable" means.

### ROUND 1 FLIP-OFF GRADE READ AGAINST ITEMS 12-14, AND WHAT THE COPY MUST DO NEAR THE ZEROS (FN-lead, 2026-12-08 ~16:36; paper, not reviewed)

15. Record (amp lead, delta_today 12-08 16:30): the exact one-step amplitude factor with the start's signs kept lowers the
    fixed-node energy by 1.88(19)e-4 per site = 3.77(38)e-4 relative. Units: the registered G_1 = 3.0e-4 (band 2.0-4.5e-4,
    STORAGE l.3881) is per site and for the flip-on arm; the flip-off arm sits at the band's lower edge, not above it.
    Gap to K after the step: 9.6e-4 - 3.8e-4 = 5.8(4)e-4 relative.
    Reading with item 13: a state that keeps the start's signs cannot go below (2/3) D_K. If D_K were the 8.5e-4 measured in
    the start's own weighting, that floor is 5.7e-4 and the flip-off arm would already sit on it after ONE step, which I do
    not believe (one step does not remove all amplitude error). So I expect D_K well below 8.5e-4 [conj 60%]; the amp lead's
    number decides.
    PREDICTION for flip-on minus flip-off, written before the flip-on grade. Registered 04:32: agree within 2 sigma_diff, 75%.
    Item 13 adds a size for the other branch: the sign part of round 1 is about (2/3) x [K-weight of rows the step moves onto
    K's sign minus K-weight moved off it], at most (2/3) x 3.4e-4 = 2.3e-4 relative if every flipped row were a correction.
    I lower "agree within 2 sigma_diff" to 55%; if they differ, flip-on is LOWER, by 0.5-2.3e-4 relative. Kill for item 13 as
    a guide to sizes: flip-on lower by more than 2.3e-4 relative, or flip-on HIGHER by more than 3 sigma_diff while the
    flipped rows overlap the disagreement set with K.
16. [cond: error uncorrelated from row to row] Cost of a copy error. Copy c, target t, e = c - t. From 'WHAT SETS THE COPY'S
    LOSS' item 1 the loss is Q[e] ~ <e|(H - E)|e>. For an error that is rough on the configuration graph (independent from row
    to row) the off-diagonal part averages out and Q[e] = sum_x (H_xx - E) e_x^2: about (2/3)|E| per unit of squared error,
    21 at 8x8 and growing like N. For a smooth error (a low excitation) the same squared error costs only that excitation's
    energy, order one. Near the zeros the copy's error is of the rough kind (sign and size of small rows are decided row by
    row), so the same squared error costs ten or more times what it costs in the bulk, and that factor grows with size.
17. [exact, from 16] Best copy of an uncertain row. If the row's magnitude a is known and its sign is wrong with probability
    q, the value that minimises the expected cost is c = (1 - 2q) a x (likelier sign): the amplitude shrinks. Expected cost
    4 q (1 - q) a^2 against 4 q a^2 at full amplitude: a factor (1 - q), at most 2 for a coin-flip row. A certainly wrong
    row at full size costs 4 a^2, at zero size a^2. So shrinking is worth at most a factor 2 on honestly uncertain rows: real,
    not a cure. It comes for free from any loss that fits the signed VALUE in absolute terms (posterior mean); a loss on
    log-magnitude plus a separate sign can never do it, because log-magnitude punishes c -> 0 without bound.
18. [conj, 60%] What the fit needs, in order of expected effect: (a) rows near the zeros in the training set at a rate set
    by their NEIGHBOURS' weight, not their own: these are exactly the rows whose value one more step changes most (item 5:
    the neighbours vote); (b) their error counted in absolute terms with the weight of item 16; (c) the shrink of item 17.
    Literature for (a): Wan, Wiersema, Zhang arXiv:2603.18148 (read: abstract, Sec. II.3, III.1, Table 1, Eqs. 5-12):
    "blurred sampling" draws x from the Born distribution and with probability q replaces it by a Hamiltonian-connected
    neighbour; reweighting factors are bounded by 1/(1 - q), effective sample size >= 1 - q at every system size, no extra
    network evaluations in discrete spaces. Their Table 1: the |psi|^alpha broadening (what our tempered pool is) loses
    effective sample size exponentially with N. So our way of reaching near-zero rows is the one that does not scale, and
    theirs is the one that does: this bears directly on the large-size claim. Not in TRIED_IDEAS (F1 is the tempered kind).
    Not yet read: their results section; Misery et al. 2507.05352 and Krinitsin-Schmitt 2605.03930 (worker extracting).
    Decides on paper next: the variance of the fit's loss estimator on blurred rows against tempered rows at 8x8 and 10x10,
    from the bound ESS >= 1 - q against the measured ESS of the tempered pool (existing pool statistics).
    Added ~16:38 (worker extraction, sections read listed in its report; not re-read by me): Misery et al. 2507.05352 sample
    |psi|^alpha with alpha adapted per step from the gradient's signal-to-noise (Eqs. 11-14); on fitting a state (infidelity,
    4x4 Ising, one step) 2^13 broadened samples match what the Born distribution needs more than 2^17 for (Fig. 5); gain at
    6x6 J1-J2 about half an order of magnitude at J2 = 0.5 only. This is the tempered kind (does not scale, per 2603.18148
    Table 1). Krinitsin-Schmitt 2605.03930 put a floor under the sampling weight, q = max(|psi|^2, eps max|psi|^2), eps ~ 1e-3
    (Eq. 17); it removes the bias from zeros in time evolution, demonstrated to 20 spins. Neither paper fits log-magnitude
    or treats the fit at near-zero rows as such; all three only change which rows are drawn. So items 16-17 (how an error
    there is COUNTED) are not in these papers.

### AFTER THE REVIEW OF ITEMS 1-6 (amp lead's blind reviewer, delta_today 12-08 16:40) AND AN EXACT LINE FOR THE FLIP-ON ARM (FN-lead, 2026-12-08 16:43)

R. Review outcome, taken as stated (not re-run by me): items 1-3 hold. Item 4 holds only for an amplitude free row by row; a
   capacity-limited trained state has single-flip-unstable rows, and on those the energy-favoured flip can be AWAY from the true
   sign (4x4 Jastrow). Item 5: the algebra holds; (a) "converges from any start" needs alpha re-optimised each step (a fixed
   alpha above 2/(Emax + E0 - 2E), ~0.025 at 8x8, diverges); (b) at 8x8 the own-amplitude coefficient c_x = 1 - alpha (H_xx - E)
   is NEGATIVE on every configuration (alpha = 0.1756, 1/alpha = 5.69 < 15.88), so "inertia" is the wrong word: the row keeps its
   sign because its neighbours' vote beats |c| psi_x, and a Lanczos-only flip row is one whose vote agrees with it but is too
   weak for its size; (c) the flip-set inclusion is confirmed with the same argument as item 10, whose condition is thereby
   met at 8x8 (and fails at 4x4). Item 6 holds only when the copy's error is an absolute floor; with a RELATIVE error the step
   amplifies the noise in the neighbours' vote and writes wrong signs with no row below a floor, and then the energy levels off
   BEFORE the signs do. My 70% on "signs stall before the energy" drops to about 45%: it depends on which kind of error the
   real copy makes near the zeros, which is a number the amp lead was already asked for (copy error against amplitude).
19. [exact] Gain of the exact step. With the two-state optimal alpha (alpha^2 mu_2^2 + alpha mu_3 - mu_2 = 0) the variational
    energy falls by exactly  E_var[psi] - E_var[psi'] = alpha mu_2.  Both numbers are recorded before any grade (consts: alpha,
    variance), so each round's exact variational gain is known in advance. And 1/alpha >= Delta, the mean excitation energy of
    the residual: when the copy's rough error dominates the residual, 1/alpha climbs toward H_xx - E, the step only removes the
    roughness the last copy put in, and the loop rests. Records agree in direction: 6x6 rounds 1/|alpha| = 10, 14, 24
    (alpha -0.10, -0.070, -0.042; H_xx - E ~ 12); 8x8 first round 5.7 from both the trained and the bad start (H_xx - E ~ 21).
    So 1/|alpha_k| per round, against (2/3)|E|, is a free dial for "how much of this round is repair of the last copy".
20. [cond: recorded variance 2.69e-3 is Var(E_L)/N; recorded alpha is the two-state optimum of the graded state] PREDICTION for
    the flip-on arm, before its grade, replacing the 55% of item 15. Variational energy after the step:
    -0.498223 - 0.1756 x 2.69e-3 = -0.498695 per site. The fixed-node energy of a guide is never above its variational energy,
    so E_FN(flip-on) <= -0.498695: at most 4.9e-4 relative above K, a round-1 gain of at least 5.5e-4 relative, and BELOW the
    graded flip-off arm (-0.498607(16)) by at least 8.8e-5 per site = 1.8e-4 relative, about 4 sigma. I put 75% on "flip-on
    lower than flip-off by more than 1.2e-4 relative". My 04:32 prediction (the two arms agree) was wrong in its reasoning: it
    counted single flips at fixed amplitude, but the flip-off arm keeps the step's amplitude with the old sign on the rows
    where the step's value has crossed zero, an error of twice the row's new value, charged at the rough rate of item 16.
    Kill: flip-on graded above -0.498695 by more than 3 sigma means one of the two conditions fails (unit, or the graded state
    is not the optimal-alpha Lanczos state); then the amp lead states which.
    CORRECTION to item 20 (16:45, after the amp lead's facts, delta_today 16:45): the numbers I used were not the recorded
    ones. Variance 2.66(17)e-3 (one seed, drifting, +-15%), state energy -0.498171(27), so the line is
    E_FN(flip-on) <= -0.498638(41) per site, which is the recorded two-state energy of the step. Against the graded flip-off
    arm (-0.498607(16)) that is a difference of 3(4)e-5: the inequality forces NOTHING between the two arms. The "at least
    1.8e-4 relative, 75%" is withdrawn. What stands: item 19 (gain = alpha x variance, exact) and the cure/spoil count (flips
    net only 6% of the disagreement), which together put me back near the 04:32 prediction: the two arms agree within
    2 sigma_diff, 60%. My error: I wrote a prediction from two numbers taken from a log line before asking what they were.

### HOW THE BLURRED MEASURE WOULD ENTER THE COPY, AND WHAT OUR RECORDS ALREADY SAY ABOUT IT (FN-lead, 2026-12-08 16:49; paper)

21. [exact] Two reasons to count a copy error e_x in absolute terms with a row-independent weight. (i) Energy: item 16,
    (H_xx - E) e_x^2. (ii) Next round's targets: an error e_x changes the local energy of each neighbour y by H_yx e_x / psi_y;
    Born-weighted over y this is e_x^2 sum_y H_xy^2, independent of the neighbours' amplitudes (about 0.39 N e_x^2). So the
    loss that matters is plain squared error of the VALUE; the current signed-residual form (psi_k = psi_{k-1} (1 + d_k), d_k
    fitted with Born weight of psi_{k-1}) is that loss, so items 16-17 are already met in principle. What differs is where
    rows are drawn and how the target is scaled.
22. [exact] In the blurred measure the step is a bounded function. Let S_x^2 be the mean of psi_{k-1}(y)^2 over the N_c
    configurations y connected to x, and r(x) = (1 - q) psi_x^2 + q S_x^2 (the blurred distribution of 2603.18148 Eqs. 6-10,
    up to normalisation). The step's change is Delta_x = -alpha [(H_xx - E) psi_x + sum_y H_xy psi_y], so
        |Delta_x| / sqrt(psi_x^2 + S_x^2) <= alpha [(H_xx - E) + sqrt(N_c sum_y H_xy^2)]   for EVERY row,
    about 14 at 8x8 at most and of order one typically. The present target d = Delta/psi_x is unbounded where psi_x -> 0
    (records D7: the unclipped Lanczos target diverges on the tail; clipping is what made it usable). So: rows drawn from r,
    target g = Delta / sqrt(psi_x^2 + S_x^2), uniform weights, is a fit with bounded target and bounded weights at every
    size, and it includes the rows where the value crosses zero (the sign changes) at their natural size instead of
    as the clipped tail. S_x needs the neighbours' amplitudes of the round's base state, which the local-energy pass has.
    Cost not hidden: for k >= 2 S_x of the stored state would nest; using the start's one-hop ratios (already network
    inputs) avoids nesting but flags only the start's zeros, not zeros that have moved.
23. What our records already say, each under its own conditions (6x6, exact tables):
    S36: target dips below -0.5 carry none of the gain (retention 0.997-1.006 for any clip >= 0.5).
    S49: additive against log target for the spins-only readout: same function (|r| > 1 on 0.000 of rows in the gain decades).
    S60: clipped spikes account for part of the copy error (0.253 -> 0.179-0.20), not most of it.
    So at 6x6 the near-zero rows held almost none of the AMPLITUDE gain, and I expect the same at 8x8 for the amplitude part
    [conj 65%]. Item 22 can then matter in two places only: the sign residue near the zeros (worth at most (2/3) D_K, item 13,
    number pending) and the sampling efficiency at 10x10 and beyond (Table 1 of 2603.18148 against our tempered pool).
    I therefore do NOT propose a run. Decided by existing numbers, asked or to ask of the amp lead: (a) D_K (asked);
    (b) the share of the exact round-1 gain alpha x variance carried by rows with |d| above the present clip, at 8x8
    (asked as "step-weight share of u < 0 rows"; the clipped share is the same pass); (c) effective sample size of the
    tempered pool at 8x8 and, when built, 10x10. Lines: (a) < 3e-5 and (b) < 5%: item 22 is dropped for 8x8 and kept only as
    the 10x10 sampling question; (a) > 2e-4 or (b) > 20%: item 22 goes to the amp lead's reviewer as the next change to the copy.

### DOES THE GAIN OF ONE STEP SHRINK WITH SIZE? (FN-lead, 2026-12-08 16:5x; answers the open risk of 'Step back 2026-12-08')

24. [exact formula; cond for the reading: variance per site v and residual excitation energy Delta do not grow with N]
    Item 19 with mu_2 = N v: gain per site = alpha mu_2 / N = v / (Delta/2 + sqrt(Delta^2/4 + N v)).
    Two regimes: N v << Delta^2: gain per site = v / Delta, independent of size. N v >> Delta^2: gain per site = sqrt(v / N).
    Numbers (amp lead 16:45): 8x8 bad start v = 2.66(17)e-3, 1/alpha = 5.69, so Delta = 1/alpha - alpha mu_2 = 5.66 and
    Delta^2 = 32 against N v = 0.17: deep in the size-independent regime. The crossover N v = Delta^2 is at N ~ 12,000 sites
    for a start of this quality (later for a better one). Delta itself is the same at 6x6 and 8x8 in the records (1/alpha
    5.9-6.0 at 6x6 starts, 5.6-5.7 at 8x8). So "the step size goes like 1/N" does not apply at 10x10 or 16x16: one exact
    step from an equally well trained start gains the same energy PER SITE at every size we can reach. What can still shrink
    the stored gain with size is the copy, not the step. Check on arrival, no run needed: the 10x10 start's recorded alpha
    and variance (its consts) must give 1/alpha within 10% of 5.7 and gain per site v/Delta; if 1/alpha at 10x10 is above 8,
    the cond fails and I say so.
    SECOND NOTE on item 20 (17:0x, amp lead's correction of 17:00): the pool measurement (450k rows, 640 chains) gives
    variance 2.687(59)e-3 and E -0.498223(9), so my original inputs stand and the line is E_FN(flip-on) <= -0.498695(13);
    the seed-1 two-state energy -0.498638(41) is 1.4 sigma above it. Two measurements of the same line, 1.4 sigma apart.
    Status of the prediction: flip-on lower than flip-off, 65%; by at least 8.8e-5 per site if the pool line is the right one.
    Not sent to the PI again before the grade (three versions in one afternoon is noise, not understanding).

### WHY THE SECOND STORED ROUND KEEPS SO LITTLE (FN-lead, 2026-12-08 17:0x; the PI's question for my paper time; mostly a reading of records)

25. [exact] The stored class is psi = B_0 x F(spins, one-hop ratios of B_0 at x). Round 1's target u_1 = 1 + alpha (E_L[B_0] - E)
    is an explicit function of exactly those inputs, so round 1 is a lookup, not a compression (fit error 1.3% at 6x6, 12.5% at
    8x8). Round 2's target needs E_L[psi_1](x) = H_xx + sum_y H_xy (B_0(y)/B_0(x)) F(y)/F(x), and F(y) depends on B_0's one-hop
    ratios AT y, which are two-hop ratios at x: not among the inputs. The class is closed under zero further steps. What it
    keeps of round 2 is only the part of a two-hop function that one-hop data and the spins happen to predict.
    Records: 6x6 exact, 11-18 (STORAGE l.785-790): round 2 loses 34% with fixed one-hop inputs against 1.3% in round 1, "fixed
    inputs do not carry many rounds cheaply; at best 2". 8x8 from M1 (S168): held-out error 93% of the step. Same cause, and
    worse at 8x8.
26. [exact] So the loss of round 2 is an INFORMATION limit of the inputs, not a sampling or small-amplitude limit. Three ways out,
    each with its known price: (A) two-hop inputs: every further round multiplies the per-configuration cost by about the
    number of connected configurations (130 at 8x8, growing with N; measured 137x for the two-hop neighbourhood, STORAGE l.580);
    (B) re-base: fit psi_1 back into a class with cheap one-hop ratios (a new pair product), so that round 2 is again a
    round 1; this is supervised training of the base and competes with plain training of the same parameters (L-SWO, October:
    37% per round, saturated after about 3 rounds; P29: +1.55(56)e-5 at 8x8); (C) let the spins-only part absorb the step:
    measured 6-13% (M-R, AR2), i.e. as hard as training a network.
    [conj, 60%] (B) is the only one that can scale, and it is most favourable exactly in the PI's regime: from a cheaply
    trained start a large part of the step lies inside what the base class can still learn, so the re-based fit loses little;
    near a trained network it loses almost everything (SR stationarity, item 6 of 'WHAT SETS THE COPY'S LOSS').
    PREDICTION for stored round 2 of the running 8x8 bad-start test (design: d_2 of spins and B_0's one-hop ratios), before its
    grade: it keeps at most 35% of the exact round-2 gain, 70% (the amp lead's reading R2: about 15%). If it keeps more than
    60%, the spins part absorbs two-hop content from a bad start and (C) is alive there.
    AMENDMENT to item 26 (after the PI's question "did you check all tried ideas"; I had not): (B) re-base is TRIED_IDEAS rows
    B21, B22, B27, C8, C12, C13, C16, P12, P15, P29, S53, S75: 15-37% kept per round or less, every one from a trained base,
    where C12 shows why (the step has no component the class can absorb at its own optimum). (A) cheap two-hop information is
    rows C14 (closed on cost), D12, P10 (cheap for a plain pair product only), S132 (two-swap ratios 57-71x), W35 (not run).
    What those records do not cover: re-base from a cheaply trained start, and growing the base by one fresh pair product per
    round (P31, 6x6: 0.49 against 0.25, one test). My 60% on (B) is not supported by any record; it is a conjecture about a
    regime we have not tested, and far from the optimum a re-based round is close to an ordinary training step.

### ITEM 23's LINE (b) HAS FIRED (FN-lead, 2026-12-08 17:1x; amp lead's numbers, delta_today 17:03, not recomputed by me)

27. At the 8x8 bad start the exact round-1 gain (alpha x variance, 4.72e-4 per site) sits on a thin tail of configurations:
    58% of it on 0.75% of the Born weight (|d| > 0.3), 26(2)% on 0.055% (|d| > 1), 15(1)% on the 0.034% where the step
    changes the sign. My item-23 conjecture (65%: near-zero rows hold almost none of the amplitude gain at 8x8, as at 6x6
    in S36) is REFUTED for this start; the 6x6 records did not transfer. The registered line (b) > 20% fires, so item 22
    (rows drawn by their neighbours' weight, target scaled by the neighbours' size) goes to the amp lead's reviewer as the
    next change to the copy. The PI's point of 12-08 ("the signal is low there, there must be a way to reward the network
    there") is the right one: these rows have a LARGE correction each, but a Born-drawn fit meets them 1 time in 130 to
    1 time in 2000, so the fit is starved of them, not the target weak.
    What decides next, existing data once round 1's fit exists: the held-out fit error of the stored round 1 in the same
    |d| bands. Registered: if the fit error on |d| > 0.3 rows is above 50% of the step there while below 15% in the bulk,
    the stored round loses at least a third of the exact gain for this reason alone, and item 22 is the fix to test; if
    the tail is fitted as well as the bulk, item 22 is not needed at 8x8. Prediction: starved, 65%.
    Also from the same line: the tempered rows add nothing to Born-weighted estimates (their weight is spent elsewhere);
    whether they cover the |d| > 0.3 rows is the count to ask for with the bands.

### Item 28 (FN-lead, 2026-12-08 17:14): outcome of the blind review of items 21-22 (amp lead, delta_today 12-08 17:11)

- Item 22's bound holds (Cauchy-Schwarz; per-row 14.0-14.7 on the 8x8 pool, ceiling 14.98; broken versions fail). It is loose: true max is ~0.3 of it on 4x4.
- CORRECTION to item 22: my S_x^2 (mean over x's own neighbours) is not the measure of 2603.18148. The paper's r(x) = (1-q) p(x) + q sum_{y~x} p(y)/N_c(y) divides by the SOURCE's neighbour count. With the paper's S the weights stay <= 1/(1-q) and ESS is 0.72-0.76 at q = 0.5.
- CORRECTION to item 21: the present Born fit of d with uniform weight is ALREADY the value-space loss (psi^2 (f-d)^2 = e^2). The blurred scheme changes only which rows are drawn, not the loss. So items 21-22 reduce to one question: are the rare large-|d| rows under-drawn. That is exactly what the approved round-1 band fit measures.
- The premise 'cost = (H_xx - E) e^2' holds only for row-uncorrelated errors (exact/diagonal 1.00-1.05 iid; 0.04-0.20 for smooth relative errors).
- New blocker, quantified: storing psi_k = psi_{k-1} + sqrt(psi^2 + S^2) f needs N_c (128-170 at 8x8) evaluations of psi_{k-1} per row, compounding ~N_c^k. In this form the scheme is a round-1 tool only.
- Status: the blurred fit is not pursued beyond the round-1 band fit (step-back 12-08 evening). If that fit shows the tail is fitted as well as the bulk, the line is dropped; if the tail is starved (my 65% prediction, item 27), the only version worth a test is drawing rows from the paper's r with the unchanged loss, round 1 only.

### Items 29-31 (FN-lead, 2026-12-08 17:19): the copy as a mathematical problem (PI 12-08: "you kept giving up ... it is a mathematical problem and we are good at math and machine learning")

The step-back line "no new copy scheme on paper this week" is OVERRULED by the PI and withdrawn. The copy is the open paper question again.
Stripped form: store g = (a + b H) psi, psi cheap, into a cheap f. Two separate obstacles: where the fit is rewarded (29) and what f has to be faithful in (30).

29. [exact, first order in the step] The step's gain is alpha x variance = |alpha| sum_x rho(x), rho(x) = ((H - E) psi)(x)^2 = psi(x)^2 (E_L(x) - E)^2.
    A copy that stores (1 - eta(x)) of the step on row x keeps the rho-weighted mean of (1 - eta) of the gain. So rho, the residual's own
    Born measure, is the measure in which 'share of the gain kept' is a plain average. The present loss (Born rows, uniform weight on the
    relative change d) has the SAME expectation, sum_x rho eta^2 (review, item 28); what differs is the estimator: its summand is d^2 eta^2
    with d^2 heavy-tailed. Effective sample fraction of a Born pool for this loss: ESS = <d^2>^2 / <d^4>. From the measured shares at the 8x8
    bad start (item 27: 26% of sum d^2 on 0.055% of Born weight, a further 32% on 0.70%): <d^4>/<d^2>^2 >= 0.26^2/0.00055 + 0.32^2/0.0070
    = 123 + 15 = 138, so ESS <= 0.7%. [exact bound given the two measured shares; Cauchy-Schwarz per band]
    Rows drawn from rho have ESS = 1 for the same loss: the same number of rows is worth >= 140 times more for learning the step, gradient
    noise down >= 12x. Drawing from rho costs no extra network calls per usable row (E_L is needed on every training row anyway): a chain
    on |(H - E) psi|^2, or rows from the paper's blurred measure reweighted (ratio bounded, item 28 A). Safe form: mixture m = (Born + rho)/2,
    weights <= 2 on both parts (defensive mixture, Hesterberg 1995).
    Inputs: on rho-drawn rows the one-hop ratios are unbounded (psi(x) -> 0). S61 (reweighted fit, 16x worse) failed for exactly that reason
    (global cubic in unbounded inputs), so it binds only that class. Cure on paper: item 22's scaling, patch normalised to a unit vector;
    then round 1's target is LINEAR in bounded inputs.
    Not in TRIED_IDEAS: drawing rows from rho (W40 names 'residual sampling', never started). S49 (additive vs log target, 6x6) found no
    large-|d| rows at 6x6; item 27 shows 8x8 from a bad start is different.
    Limit: this cures a sample-starved fit only. It does nothing for an information-limited one (items 25-26).

30. [exact, two-state] A copy need not be faithful if the step is stored as an ADDED function with its weight set by energy. Let phi be
    normalised, orthogonal to psi, o = <phi|H|psi>/sigma its overlap with the normalised residual, D = <phi|H|phi> - E. Lowest energy in
    span{psi, phi}: gain = sigma^2 o^2 / (D/2 + sqrt(D^2/4 + sigma^2 o^2)). Exact Lanczos is o = 1, D = Delta (item 24's formula). In the
    regime of item 24 (Delta^2 >> 4 sigma^2): kept share = o^2 x Delta / D. A copy that loses the rough part of the step (D < Delta) keeps
    MORE than o^2; a copy that is rougher than the step keeps less. The weight c comes from a 2x2 problem measured by sampling, so an
    amplitude error of the fit costs nothing; only the direction counts.
    In this form the 'small amplitude' problem disappears as a statement about the object: phi ~ (H - E) psi is not small where psi is
    small; d = phi/psi is. The thin tail of item 27 is the multiplicative representation, not the step.
    Cost: k stored spins-only functions cost k calls per row, and the exact step on top of all of them k x N_c, linear in k, not N_c^k.
    Records: P31 (6x6, one fresh pair product per round restores storage, 0.49 against 0.25); W32 (same at 8x8, staged 11-30, no result);
    AR2 / M-R (spins-only log-additive add-on under Born rows: 0.08-0.13 overall and NEGATIVE on the heavy rows, i.e. the tail was fitted
    worse than not at all, which is what item 29 predicts for a Born-starved tail in log form).

31. [conj, 40%] Stored as an added spins-only function, fitted on rows drawn from rho with bounded inputs, a round's step reaches
    overlap o >= 0.7 with the true step from a cheaply trained start, i.e. keeps about half the exact gain per round, round after round.
    What would decide it on paper: the share of the normalised residual inside the fresh function's reach (tangent share, CLAUDE.md
    point 1), which I have not derived. What argues against: learning a frustrated sign structure from samples generalises badly
    (Westerhout et al. 2020, abstract only), and the residual carries its own sign structure. What argues for: P31, and that the residual
    far from the optimum is dominated by low excitations the class can still reach.
    Existing-data rung, already approved and owned by the amp lead: the round-1 fit error by |d| band says whether the present fit is
    starved in the tail (item 27's registered lines). No run is proposed here.

32. (2026-12-08 17:19) Item 13's bound, exact check at 4x4 (J2 = 0.5, dense ED; script ansatz/code/toys/sign_cost_bound_4x4.py, identity check on a toy,
    no network): single row, exact cost of deleting it = p/G_xx to 1e-4 relative (3.1598e-7 vs 3.1598e-7; 1.03361e-5 vs 1.03361e-5;
    7.4540e-4 vs 7.4552e-4). Sets F: cost of the bound relative to D_K |E_0| is 0.61-0.85 for the smallest-amplitude rows (20-400 rows)
    and 0.49-0.58 for random rows, so '(2/3) D_K' is right to +-30% and smaller when the rows are many. The energy of the state with the
    signs actually flipped at unchanged amplitudes is 4.0-5.2 times the bound (4.65e-7 vs 1.06e-7; 6.61e-1 vs 1.27e-1): the bound is a
    lower bound, the variational cost of a true flip is about 3 D_K. Item 13 is no longer paper-only at 4x4; the fixed-node grade sits
    between the two (not checked here).

### AMENDMENT to items 29-31 (2026-12-08 17:21; PI: "check first if we have tried it before or not"; my first grep was too narrow)

- Item 29 (draw rows where the step is large) is NOT new in substance. The copy pools have over-drawn small-amplitude rows since October:
  S1 (6x6 copy draws configurations equally per amplitude decade -5..-13), B29 (decade-stratified tail-weighted fit: fails / inconclusive,
  no arm converged), P26 and P33 (tempered and decade-balanced pools, pool_comb 2.12M rows), A48 (importance-weighted), S23 (the 6x6
  add-on target: 20% of orbits, 1.9e-5 of the weight, 32% of the variance, "a Born-sampled fit cannot see"), S61 (p_mix reweighting: fails,
  unbounded inputs). What no row does: draw by the step's own size |(H-E)psi|^2 and bound the inputs by the patch norm. That is a
  refinement of an existing practice, not a new idea. My sentence to the PI "our training set is worth under 1% of its size" holds for
  Born-drawn rows only; the 8x8 pools are not purely Born, and whether their tempered rows cover the large-|d| rows is the count already
  asked for with the band fit (item 27).
- Item 30/31 (step stored as an added component, weight by energy) IS in the records: P22 (6x6 two pair products: stores 0.49 against 0.046),
  P31 (fresh third: 0.49 against 0.25), W41 (grow a sum, one fresh component per round + final exact step; Astra 11-30, 40%), S151 (2x2
  optimum used). At 8x8 it has two results, both weak: P33 (gain -1.20(23)e-5 per site against a sealed -4.6..-8.3e-5; stored fraction
  0.145(19) where the tangent share allowed 0.51-0.90; "the linear map fails at the high-weight near-node rows, |d ln B/d theta| 34x the
  median, d ln|P_1| ~ 1/P_1; NOT UNDERSTOOD which term limits f") and S1_PP (12-02: one added pair product, held-out error 2.038e-2 ->
  2.010e-2, -1.4%, barely moves). S156: one added term flips a row only where |P_2/B_0| > 10, on 1e-4 of the Born weight.
- So the open question is not a missing idea. It is the one the records mark "not understood": at 8x8 the added component WAS shown the
  near-node rows and still stored 15% of a step of which 51-90% lay within its reach. The term to derive: the fit moves ln B, whose
  derivative grows as 1/P_1 at the node, so the Gauss-Newton step is set by the near-node rows' curvature, not their target. S30 (paper,
  OPEN) compared plain square, relative square and log near a cancelling row; no 8x8 fit of the VALUE (not the log) of an added component
  is recorded. Item 31's 40% is withdrawn until that derivation exists.

### SECOND AMENDMENT to items 29-31 (2026-12-08 17:24; PI: "we already also tried not fitting the log"). The PI is right; my bet is refuted by our own records.

- The log's 1/B at near-node rows was diagnosed on 11-17 (S25, 8x8: stiffness = cancellation of the 256 symmetry images, corr -0.93). Remedies
  that leave the log: plain and relative square (S30, the PI's own "(T - copy)^2", 11-17), asinh (P34: weak), saturating variable (P35:
  rejected), trust regions (P36, P37: fail / stall), frozen-target relative loss L_rel (S53, 11-19), additive target (S49), and the frozen
  base x bounded head with no moving 1/B (S29), which IS the present stored class (S124: its 8x8 round-1 fit works).
- What the records conclude instead (S53, STORAGE 'REFRESH-THE-BASE CHECKS, RESULT' l.1099, 6x6): the residual of a full refit sits where
  the TARGET is small and the copy failed to follow it down (copy too large: 30.4% / 8.4% of the residual; copy too small, where the log's
  1/B acts: 1.8% / 10.9%). "The deciding property of a refit class is whether it can place the target's near-zeros."
- So neither sampling (first amendment) nor the loss is the open term. The open term is placing the step's new near-zeros: approximation
  of a function with prescribed zeros. Caveat that stays: S53's deciding check is 6x6 only; at 8x8 the same split (too large / too small)
  of P33's and S1_PP's residual has not been computed.
- Three times this evening I proposed from memory what the records hold (re-base, sampling, log). From now: grep the CAUSE I name, not
  only the remedy, before a sentence reaches the PI.

### Item 33 (FN-lead, 2026-12-08 17:46): proposal, how to compress the neighbour information (PI: "we are working on solving it; you are not a butler")

Records read first (map docs/theory/2026-12-08_copy_causes_map.md, G3; STORAGE 'ASTRA AS SOLVER' l.3034, 'FULL CONTRACTION INPUTS' l.3051 and its
correction l.3089; S150, S144, W35, P10, S132, D9). Greps for resolvent, generating function, sufficient statistic, message passing: empty.

33a. [exact, signed loop] Since 12-07 the loop is signed and linear: psi_k = prod_j (1 + alpha_j (H - E_j)) B_0. So psi_k(x)/B_0(x) =
     sum_{j<=k} a_j mu_j(x), mu_j(x) = (H^j B_0)(x)/B_0(x), with x-INDEPENDENT a_j. The whole neighbour information of round k is the k numbers
     mu_1..mu_k at x. No per-neighbour kink |u(y)| exists in this form; that kink is what capped the 11-30 pooled-moment test (S150, old
     unsigned map: q_2 0.75, 0.83 with exact r_1*; "what words cannot make", l.3058).
33b. [exact, determinant lemma / Wick; = the G, R, Q tables of l.3053] For a pair product, the ratio B_0(pi x)/B_0(x) for ANY k exchanges
     is a minor of size ~2k of three N x N tables computed from the one inverse the base already holds at x. So the tables T(x) are a
     sufficient statistic for the entire z^k neighbourhood: N^2 numbers, not z^k. And T(y) at a neighbour is a rank-2 update of T(x),
     O(N^2): the inputs are 'hop-updatable', which is the property the present inputs (one-hop ratios, z base calls at every argument) lack
     and the reason every round nests.
33c. [exact] mu_2 from T(x): z^2 minors of size 4, arithmetic only (P10: cheap for a plain pair product; S132). So on a pure pair-product
     base rounds 1 and 2 need no copy at all. mu_k, k >= 3: a degree-2k polynomial in T(x), sum over k-bond minors. Exact cost grows as
     N^O(k) (it must: the full generating function <x|e^{-tau H}|B_0> is the sign problem; phase-averaging identity
     E_s det(1 + t D_s M) = sum over bond sets of minors, s = +-1 per bond, is auxiliary-field QMC).
33d. [structure] Expanding the minors into cycles, the sum over bonds is a contraction of copies of T along diagrams. Chain / ring diagrams
     at order k are matrix products of masked tables: O(N^3) per order, all orders at once from one eigen-decomposition (resolvent). The other
     topologies cost more and are the remainder. Not derived: how large the remainder is for projected exchange (no small parameter is known
     to me; unprojected hopping would be rings only).
33e. PROPOSAL. Head input = T(x) (edge features on the SITE graph), not ratios to neighbouring configurations. Layers = products of masked
     tables (each layer one more hop of chains; this is the matrix-product graph layer of Maron et al. 2019, PPGN, from memory), readout =
     bond-pooled bilinears. Rounds 1-2 exact and explicit (33c); the head learns only mu_k, k >= 3, minus its chain part. Message passing
     moves from the configuration graph (z^k) to the site graph (N^3 per layer, flat in k). Polynomial layers keep T(y)'s low-rank update,
     so the head at a neighbour costs O(N^2 2^L), not N^3 L.
33f. Conditions and what is not new. Needs a base that is a (symmetrised sum of) PURE pair products; an RBM factor breaks 33b for sums
     (path-wise ratios stay cheap, sums no longer factor). That is why W35 / 'contraction words' (Astra route 2, 30%, 11-30) was never run:
     the 6x6 base is a complex Pfaffian times a fitted add-on (l.3091), "loop words stay open only on a pure pair-product base" (l.3094).
     New here: 33a (linear in the signed loop, no kink), 33b's hop-update as the reason for nesting, 33d-e (chain resummation, layer form).
     Other fields with the same form: mixed estimators of H and H^2 from the mixed Green function in auxiliary-field QMC; moment
     propagation in nuclear statistical spectroscopy (French); connected-moments expansion (Horn-Weinstein, Cioslowski). From memory, not read.
33g. [conj, I would bet modestly] On a pure pair-product start the head on T(x) holds round 3 where S168's class (93% error at round 2)
     fails. What decides it on paper: the size of the non-chain remainder of mu_3 on 4x4 (exact enumeration, a toy the equations cover).
     Kill: if chains carry less than half of the connected part of mu_3 on 4x4, the layer form has no advantage over a generic network on T.

### Item 34 (FN-lead, 2026-12-08 17:57): the exact third round in terms of M(x), and what matrix-product layers capture (PI's question)

Status: derived tonight, not reviewed. Two toy checks pass (ansatz/code/toys/mu3_minor_and_diagram_check.py, no network): the minor identity
to 2.7e-14 on 600 random cases (broken version, direct term dropped: 0.75 off), and the diagram enumeration below (36 classes).
Setting: one pair product psi_0(x) = det F, F = f[U, D] (U up sites, D down sites, n = N/2 each), W = F^-1. Sign convention of the exchange
absorbed in g_b = +-J_b/2. Symmetry images and an RBM factor are NOT covered (33f).

34a. [exact] M(x) = [[R, X], [W, Q]], an N x N matrix, blocks n x n with rows on D and columns on U:
     R = f[D,D] W, Q = W f[U,U], X = f[D,D] W f[U,U] - f[D,U]. For ANY set I of m up sites and J of m down sites exchanged,
     psi_0(x')/psi_0(x) = det M[(J,J),(I,I)], a 2m x 2m minor. (33b made precise: one matrix, 64 x 64 at 8x8.)
34b. [exact] psi_3/psi_0 = a_0 + a_1 mu_1 + a_2 mu_2 + a_3 mu_3, a_k the elementary symmetric combinations of (alpha_j, 1 - alpha_j E_j).
     mu_k(x) = sum_{m<=k} sum_{I,J} C^(k)_{IJ}(sigma) det M[(J,J),(I,I)], where C^(k) is a CLASSICAL path weight: the sum over all length-k
     words in the diagonal energy d and the bond exchanges that turn x into x^{I->J}, of the product of d's and g's. It depends on the spins
     near I and J only, never on the wave function. For m < k the weights are products of masked coupling matrices (chains of exchanges give
     an effective exchange between sites up to k steps apart).
     The only piece new at third order: m = 3, C = 6 g_b1 g_b2 g_b3 for three disjoint antiparallel bonds (six orderings), minors 6 x 6.
34c. [exact] Diagram form. A term of a 2m x 2m minor is a product of 2m entries of M; rows belong to J sites, columns to I sites, each site
     twice. With the coupling edge g between the two sites of a bond, every term is a cubic bipartite graph on the 2m sites: A = 1 + P_1 + P_2
     (bond matching + two table edges per site, P_1, P_2 permutations of the m bonds). A sum over sites of such a product can be done with
     matrix products and elementwise products of N x N arrays if and only if the graph has no K_4 minor (series-parallel reduction).
34d. [exact, enumerated] m = 1, 2: every graph reduces. So mu_1 and mu_2, including all diagonal-energy insertions (each adds at most one
     edge) and all exclusion terms (pairs sharing a site: identify two sites), are captured exactly by one or two matrix-product layers.
     m = 3: of the 36 classes (P_1, P_2), 34 reduce: disconnected products, rings Tr[(g o T) T' (g o T) T' (g o T) T'], rings with one
     chord. Exactly 2 do not: P_1 = cyclic shift, P_2 = its inverse, A = all ones = K_3,3. In words: the product of six entries of M, one
     from each of the six off-diagonal blocks between the three bonds, none inside a bond.
     K33(x) = sum_{b1,b2,b3} g g g sum_{slots} +- prod_{a != c} M_{s s'}[j_a, i_c].
     This term is MISSED by matrix-product layers of any depth (they are bounded by treewidth 2; from memory: the 2-FWL limit of PPGN).
34e. [exact] Cost of the missed term done explicitly: build V_a[i_a, i_b, i_c] = sum_j g[j, i_a] M[j, i_b] M[j, i_c] (n^4), then contract three
     V's (n^3): O(n^4) per slot choice, about 1e8 multiply-adds at 8x8, against z^3 ~ 3e6 full determinant evaluations by brute force.
     So round 3 is exact without any network for a single pair product, at n^4. Order k: worst diagram K_{k,k}-like, cost n^(k+1).
34f. Not derived: the SIZE of the K_3,3 term relative to the rings. That number decides whether matrix-product layers suffice or the layer
     must contract three-index objects. It is computable exactly on 4x4 (identity check on a toy).

### CORRECTION to item 34d-e (2026-12-08 18:00; question put by the PI: "why can't you group the six factors into three pairwise Hadamard products and contract them as a triangle?")

34d's "missed by matrix-product layers of any depth" is true ONLY for layers whose arrays are indexed by SITES. It is wrong as a general
statement. Between bonds a and b the fully crossed term has the two factors M[j_a, i_b] and M[j_b, i_a]. They sit on two different site
pairs that share no site, so their product is not an elementwise product of two site-indexed matrices; it is a four-site object, and three
of them in a triangle is K_3,3 on the six sites. But the coupling ties i_a to j_a (each site has at most 8 partners), so the pair (i_a, j_a)
can be made ONE index, the bond. Then P[a,b] = M_B[a,b] M_B[b,a] with M_B[a,b] = M[j_a, i_b] is an ordinary elementwise product of the
z x z bond-indexed matrix with its transpose, and
    K_3,3 = (1/6) sum over slot states of Tr[(D P)^3],  D = diag(g x sign of the slot state), P masked to disjoint bonds.
Slots: each bond carries 4 states (which block row feeds the next bond, which block column is fed by the previous one); the sign of the
permutation factorises over the three bonds. Disjointness is pairwise, so the mask is exact.
Toy check (ansatz/code/toys/k33_bond_triangle_check.py, 12 bonds, 95 disjoint triples): direct sum of the fully crossed permutation terms
-58.921841500636, bond-space triangle -58.921841500636, ratio 1.0000000000; broken version (elementwise product of the SAME entry, i.e.
ignoring that the two factors sit on different site pairs): ratio 1.50.
Consequences. (i) With bond-indexed arrays, rounds 1 to 3 are captured exactly by matrix products, cost (4z)^3, about 2e8 at 8x8, the same
order as 34e's n^4 (it is the same sparsity used differently). (ii) The obstruction moves up one order: at round 4 the term in which all
four bonds are pairwise linked is K_4 in bond space (example of the eight entries: a->b, a->c, b->c, b->d, c->d, c->a, d->a, d->b), which
bond-indexed matrix products cannot contract; exact cost z^4. In general round k first needs arrays with about k-2 bond indices.
(iii) 33e's layer should therefore act on bond-indexed arrays (line-graph of the lattice restricted to antiparallel bonds), not on sites.

### Item 14 RESULT (2026-12-08 18:01; amp lead's number, delta_today 12-08 18:00, not recomputed by me)

D_K = 8.22(43)e-4 on K's own Born rows (prediction 1e-4..8.5e-4 at 55%: inside, at its upper edge; registered line > 2e-4: the bad start is
SIGN-LIMITED, 4x above the line). Direct bound G = mean 1[F](H_xx - E_K)/|E_K| = 5.91(31)e-4 relative, against (2/3) D_K = 5.5e-4.
Reading with the two grades already in hand: the start sits 9.6e-4 above K; the exact step with the signs kept (flip-off) lands at
5.8(4)e-4 above K. That equals the sign bound within errors. So at this start about 6e-4 of the gap is the price of B_0's wrong signs and
about 4e-4 is amplitude; one exact step with fixed signs removed the amplitude part and sits on the sign floor. [inferred from three
numbers; the floor is a lower bound, and item 32 says a true flip can cost more than the bound.] The flip-on grade now measures how much of
the 6e-4 the step's own sign changes recover; registered prediction (items 19-20) unchanged.


### Item 35 (FN-lead, 2026-12-08 18:06): the sign error, known / inferred / unknown (PI's request), and the pure pair-product start

KNOWN, counted directly on Born rows (amp lead's files, not recomputed by me):
 - rb8_prod step 1000 (the cheap start, NOT a pure pair product: RBM factor, 256 images) disagrees in sign with K on 8.22(43)e-4 of K's Born
   weight, 8.51(40)e-4 of its own; 98% near the node; on the larger-|K| half 4.4(4.4)e-6.
 - One exact step from that start flips 3.36e-4 of the weight: 1.93e-4 toward K's sign, 1.42e-4 away. Net 0.51e-4, i.e. 6% of the
   disagreement removed in round 1; 58% of the flips go the right way.
 - Marshall sign against K: 1.5e-2 (1.95e-2 on K's rows). Training repairs signs within the first 100 steps (7.5e-4 at step 100).
INFERRED from energies plus the bound (items 12-14, 32):
 - 'Signs cost about 6e-4 of the start's 9.6e-4 gap': the bound gives 5.91(31)e-4; the fixed-sign exact step lands at 5.8(4)e-4.
   Two loopholes. (i) K is the reference, not the truth: K's fixed-node energy is 2.4e-4 above Hu's extrapolation and ~5e-4 above the DMRG
   one, so part of the disagreement can be K's own error and the bound does not apply to that part. (ii) The bound is a lower bound,
   checked exactly only at 4x4, where a true flip costs 4-5x more than it.
 - 'The fixed-sign step removed the amplitude error': follows only if the 5.8e-4 left is all signs; not measured separately.
UNKNOWN: the sign disagreement of a PURE pair product with K; what rounds 2 and 3 do to signs from any start; nothing counted yet.
Reading for the PI's question: on the one start we have counted, the exact step is a weak sign repairer (6% net). The published energies
(PLAN, PI TASK of 2026-12-08 18:06) say the energy keeps improving for two steps from a projected fermionic state, slower each time. Whether that
energy gain comes with sign repair is exactly what stage A counts.


### Item 36 (FN-lead, 2026-12-08 18:08): our loop against conventional Lanczos from the same pure pair product (PI's follow-up)

36a. [exact] With exact rounds and no copy, our k rounds give psi_k = prod_j (1 + alpha_j (H - E_j)) psi_0, each alpha_j chosen greedily.
     That is one particular element of the Krylov space span(psi_0, H psi_0, ..., H^k psi_0). Conventional p = k Lanczos is the variational
     optimum of that same space. So E_var(loop, k) >= E_var(Lanczos, k) for every k, with equality at k = 1. The exact loop is steepest
     descent; Lanczos is its accelerated form. Record: the repeated step keeps 78% of the optimal p = 2 gain (D9, 6x6, ViT base).
36b. What the loop can still offer beyond conventional Lanczos, as open questions and nothing more:
     (i) the fixed-node energy is not ordered by 36a: it depends on the node and on amplitude ratios across it, and the polynomial that is
         best variationally need not give the best node. Unmeasured.
     (ii) reach: conventional Lanczos stops at p = 2 because of cost. Going further needs either an exact cheap contraction (item 34: p = 3
         on a pure pair product; this helps conventional Lanczos just as much, it is not specific to the loop) or the stored copy, which is
         the loop's own idea and the part that does not work yet (map, G3-G4).
     (iii) cost: a greedy step needs moments one order lower than the joint optimum at the same p. Small.
     My view: from a pure pair product with exact rounds the loop is a weaker Lanczos on variational energy, and its only possible edge
     is (i). If the fixed-node energies of the two arms agree, the loop adds nothing there, and its case rests entirely on (ii).
36c. [derived, cond: flips follow the threshold rule of item 10] Signs under the loop's step flip where E_L - E > 1/|alpha|, with
     1/|alpha| = Delta/2 + sqrt(Delta^2/4 + mu_2) >= Delta. As the state improves the spread of E_L (mu_2) falls while the threshold stays
     of order Delta, so the weight beyond the threshold shrinks at least as fast as the variance. Sign changes therefore SATURATE by
     construction unless the remaining wrong signs sit exactly in the high-E_L tail; the one count we have says they mostly do not
     (58% of flips right, net 6%, item 35). Prediction registered in PLAN. Not derived: the sign changes of the jointly optimised
     polynomial, which has no single threshold.


### Item 37 (FN-lead, 2026-12-08 18:16; UNREVIEWED): what of the matrix representation survives a correlation factor and a symmetry sum (PI's question)

Records checked first (TRIED_IDEAS grep: contraction, minor, determinant lemma, cumulant, hidden, per-image, tables as input): P10 (one Jacobi
level via the determinant lemma: "cheap for plain PP only; backflow base breaks it"), W35 (contraction tables as head inputs: never run, the
6x6 base carried a fitted add-on), S82 / S114 (exact step as input). Nothing on the questions below. Base form (FOUNDATIONS l.4):
B = sum_g phi_RBM(z_g) [det f_1 + lam det f_2], 256 images, complex.
Toy: ansatz/code/toys/dressed_projected_ratio_check.py (4x4, under a minute).

37a. SUMS (symmetry images, several determinants). [exact; toy k = 1,2,3 max rel. error 3e-14; broken (uniform weights) 1.85]
     psi(x) = sum_t c_t phi_t(x), t = (image g, determinant d). H is linear and commutes with the lattice symmetries, so
       mu_k^psi(x) = sum_t w_t(x) mu_k^(t)(x),   w_t = c_t phi_t(x) / psi(x),   sum_t w_t = 1.
     Each term keeps its own table and its own exact contraction. Survives: everything. Price: cost x number of terms (512 for our base), and
     the weights are signed (complex for us): any error eps made per term is multiplied by Lambda(x) = sum_t |w_t| >= 1, which diverges at the
     nodes of psi. In absolute terms |delta psi_k(x)| <= eps sum_t |c_t phi_t(x)|: finite, but not small relative to psi_k near its nodes.
     This is the 256-image cancellation of S25 in a new place. (Toy, random pairing, 16 translations: Born mean of Lambda 2.0, 99th pct 139.)
37b. TWO-BODY JASTROW exp(sum v_kl s_k s_l). [exact; toy 6 flips to 1e-12]
     Ratio for a flip set F = prod_(k in F) u_k(x) * prod_(k<l in F) w_kl, u_k = exp(-2 s_k h_k(x)), h = v s, w_kl = exp(4 v_kl s_k s_l).
     Pair functions of sites are pair functions of bonds: an entrywise dressing of the bond-indexed arrays of item 34's correction. Table:
     M(x) plus the N-vector h(x), updated in O(N) per hop. Survives: everything through round 3.
     Stated plainly so it is not oversold: w connects the otherwise disconnected terms, so every third-order class costs n_b^3; and in bond
     space order k costs n_b^k, the same exponent as enumerating k-exchange sets. The matrix form removes the per-neighbour evaluation of the
     state and vectorises; it does not change the exponent in k.
37c. RBM FACTOR prod_h 2 cosh theta_h(x), theta = b + W s.
     (i) [exact] theta(x) is a finite table: ratio(F) = prod_h cosh(theta_h - delta_hF)/cosh(theta_h), delta_hF = 2 sum_(k in F) W_hk s_k.
     (ii) [exact] It is NOT a product of pair functions of the flipped sites: every hidden unit couples all of them.
     (iii) [exact; toy 1e-15] ratio(F) = sum over hidden spins of p(h|x) prod_(k in F) t_k(h), t_k = exp(-2 s_k sum_h h W_hk), p a product
          weight. In the enlarged space (x, hidden spins) the RBM is a two-body factor and 37b holds term by term: each hidden configuration
          is a pure pair-product contraction with rows and columns of M rescaled. What is lost is exactly the sum over hidden spins: 2^M terms,
          and with complex W the weight p is not a probability, so it cannot be sampled either.
     (iv) [cond: weak weights] log ratio = -sum_h tanh(theta_h) delta_hF + (1/2) sum_h sech^2(theta_h) delta_hF^2
                                           - (1/3) sum_h tanh(theta_h) sech^2(theta_h) delta_hF^3 + ...
          First term: single-site. Second: a pair factor with an x-dependent matrix Gamma(x) = W^T diag(sech^2 theta(x)) W, so 37b applies.
          First dropped term: three-site. Toy (random real W, 32 hidden, 16 sites; relative error of the ratio at 2 / 4 / 6 flips):
          weight scale 0.05: 0.4% / 0.9% / 0.5%; 0.1: 0.3% / 15% / 15%; 0.2: 29% / 77% / 86%. An approximation for weak factors only.
          [conj, 65%] For our trained 8x8 base the pair truncation is off by more than 10% at four flips. Deciding number, existing data
          only: the dropped term |sum_h tanh sech^2 delta^3 / 3| on Born rows for the two- and four-flip sets of rounds 1-2; usable if < 0.05.
37d. DEEP FACTOR, BACKFLOW. [exact] No finite table beyond the first layer; with backflow f depends on x and M(x) has no rank-2 update
     (record P10). Fundamentally lost.
37e. OUR 8x8 BASE: 512 terms by 37a, each an RBM times a determinant (37c). Tables exist (512 M-tables and 256 theta-vectors per x), the outer
     sum is exact, and the single non-pairwise piece is the RBM's hidden sum.
37f. LEARNING THE CONTRACTIONS, NOT THE WAVE FUNCTION (PI's idea), as an approximation problem. The hard objects are fixed functions of the
     tables: Phi_k : (M, theta, classical bond pattern) -> mu_k of ONE term. [exact] properties:
     (1) the same function for every image, determinant and parameter value: a property of H and of the class, not of the state;
     (2) exact labels on any row by brute force (cost n_b^k), so no label noise and no dependence on a previous copy;
     (3) no node of psi to represent: psi's nodes come from the exact outer sum 37a; the term's own nodes are poles of M, removed by
         working with det * M (cofactors);
     (4) only the remainder is learned: orders <= 3 and the pair part are exact.
     Error budget: rel. error of psi_k(x) <= Lambda_k(x) * (share of the learned remainder in the term) * (network's rel. error on it).
     Unknown: the share (size of the fourth-order term; RBM part beyond pairs) and Lambda on Born rows at 8x8.
     [conj, 45%] With the exact parts in place the learned share is below 10% at 8x8 for a pure pair product through round 4.
     Difference from S82 / S114 / P10 / W35: there the tables or the exact step were INPUTS to a network that still output the wave
     function, so it still had to carry the nodes and the image cancellation; here the network outputs a contraction and the wave function
     is assembled exactly around it.
     What would ground approximability (next equations, not derived; fourth order waits on the pair-product test, PI): (alpha) low rank of
     the bond-space pair matrix P (rank r makes the fourth-order complete-graph term cost r n_b^3); (beta) decay of M's entries with
     distance, which makes far-apart exchanges factorise so that only connected clusters remain (linked-cluster form).


### REVIEW OUTCOME for items 33-34 and the correction (amp lead, 2026-12-08 18:16; blind reviewer, scripts 143b125)
- 34a minor identity HOLDS (4x4 m = 1,2,3 incl. shared-site and repeated-bond paths; 6x6 sampled), with two conditions I had not written:
  the minor is over the NET flipped sets (A = up->down, B = down->up, k = |A| <= m) and the sign is (-1)^k, not (-1)^m.
- BROKEN in 34a/34b: "the exchange sign is absorbed in g_b = +-J_b/2". Paths whose exchanges share a site (m = 2, net k = 1) need the
  opposite sign; no per-bond sign fixes it. My toy drew disjoint positions only and never tested this. WITHDRAWN; mu_k must be organised
  by net flipped sets with (-1)^k.
- Bond-indexed triangle identity HOLDS for the fully crossed term on site-disjoint triples. But that term is a subset: it is 0.48, -2.9,
  -32 times the full connected three-bond part on three 4x4 states, and shared-site / repeated-bond paths are -11% to +220% of the full
  three-exchange sum. So round 3 is built on the full minor with net sets, checked against brute force at 4x4, never on the triangle alone.
- Consistent with item 38a below (not checked against each other): with the eps convention each exchange is the operator identity
  P_b psi_f = -psi_(f pi_b), sign constant; the x-dependence found by the reviewer sits in the ratio of eps.

### Item 38 (FN-lead, 2026-12-08 18:22; UNREVIEWED): the copy re-posed in the pair-product family (PI: "rethink the copying step itself")

Records checked first (grep: sum of pair products, second PP, size consistency, linked cluster, compress): P22, P23, P31, P32, P33, W41, D4, D10.
Toy: ansatz/code/toys/exchange_maps_pp_to_pp_check.py.

38a. [exact; toy 4x4, random pairing: max abs error 4e-12 on scale 2e3; broken (sign flipped) 1e4]
     psi_f(x) = eps(x) det f[U,D] (FOUNDATIONS l.2). The spin exchange on bond b gives  P_b psi_f = - psi_(f pi_b),  f pi_b = f with the two
     sites of b swapped in rows and columns. Hence
        H psi_f = - sum_b (J_b/2) psi_(f pi_b) - (sum_b J_b/4) psi_f .
     One round on a pair product is EXACTLY a sum of pair products; k rounds, a sum over products of at most k site swaps. The same holds with
     a factor in front: P_b (J phi) = (J pi_b)(phi pi_b), e.g. an RBM with its visible weights permuted.
38b. [cond: f invariant under the lattice group up to a character; NOT toy-checked] The sum over a symmetry orbit of bonds is the symmetry
     sum of one representative, so H psi_f lies in span(psi_f, P_sym psi_(f pi_J1), P_sym psi_(f pi_J2)): round 1 on a symmetric pair product
     is exactly three symmetry-summed pair products with unconstrained pairing. That is the class of our 8x8 base's backbone
     (sum over images of det f_1 + lam det f_2, f free).
38c. THE COPY RE-POSED. Store = sum_t c_t P_sym psi_(f_t), T terms. After a round the exact state is sum_t sum_b (...) P_sym psi_(f_t pi_b):
     T n_b KNOWN pair products. Copy = compress them into T' free ones.
     - Store and target are the same kind of object.
     - Every stored term has its table (37a), so the next rounds' neighbour information is exact by construction. The term the causes map
       blames (G3-G4: the round's own step at the neighbours, one hop further per round) is not in this copy's error at all; what is left
       is the approximation error of a short sum.
     - Mathematical form: best T-term approximation in a nonlinear dictionary (canonical low-rank form; greedy version = matching pursuit).
       Elsewhere: symmetry-projected few-determinant expansions and resonating Hartree-Fock in quantum chemistry / nuclear structure
       (from memory, NOT looked up; owed before any design).
38d. RECORDS, and a candidate mechanism for a row marked not understood. P22: second pair product stores r 0.49 against 0.046 for one (6x6).
     P31: one fresh pair product per round restores 0.49. P32: tangent and Hessian directions explain none of it: "storage mechanism NOT
     UNDERSTOOD (nonlinear finite move)". P33: at 8x8 0.14-0.26 of the prediction. W41 (Astra, 40%): grow a sum of pair products; not run.
     [conj, 55%] 38a is P32's missing mechanism: the round correction is a sum of pair products whose pairing differs from f by a finite
     site swap, not by a tangent vector, so only a free extra pair product (a finite move) can align with it. Deciding equation on paper:
     the overlap of the best single free pair product with sum_b psi_(f pi_b) after projecting out psi_f, at 6x6 with exact tables.
38e. WHAT CAPS IT. (i) [exact] The exact sum grows by a factor of the number of bond classes per round. (ii) [exact] A sum of a fixed number
     of terms is not size-consistent; the same holds for any fixed number of Lanczos steps. Record D4: global Lanczos gains not diluted below
     1e3-1e4 sites with good guides, so this need not bind at 8x8-14x14. Record D10: a Chebyshev-filtered Jastrow guide "fails size consistency".
     (iii) Copying into ONE pair product is stochastic reconfiguration: its fixed point is the optimised pair product. The class must grow
     per round (linear cost) or be multiplicative.
     [conj, 50%] The form that scales: (short sum of pair products) x exp(sum of connected local functions of table entries), the local
     functions being the cumulants of the round (far-apart exchanges factorise when M decays). Next equation: the connected part of the
     two-exchange minor as a function of bond separation for a pair product, i.e. how fast M(x)'s entries decay.


### Item 39 (FN-lead, 2026-12-08 18:31; UNREVIEWED): size-extensivity of the pair-product sum, and a family closed under the loop with signs (PI's questions)

Records checked first (grep: hidden fermion, ancilla, Fredholm, determinantal, enlarged, principal minor, backflow; PLAN_pfaffian class lines):
backflow rows (G3, G4, C11, P2, P10) only; nothing on a fixed-coupling hidden-orbital pair product or a generating determinant. Classes
on record: 6x6 = complex unconstrained f (36x36), 576 images; 8x8 = unconstrained f, 256 images. Toy: ansatz/code/toys/swap_gas_determinant_check.py.

39a. WHERE THE SIZE PROBLEM IS, from 38a. [exact counting]
     Round 1 on psi_f = one swap at each of the n_b = 4N bonds. One pair product holds a swap at ONE place.
     (i) f symmetric: the symmetry sum copies it everywhere; three symmetry-summed pair products hold round 1 exactly at ANY size (38b).
         No extensivity problem in round 1.
     (ii) f not symmetric (our 6x6 and 8x8 classes): the image sum of psi_(f pi_b0) puts, on image g, the swap at the single bond g^-1 b0;
         the round needs every bond on every image: n_b |G| terms against |G|. The held share is between 1/n_b (images unrelated) and 1
         (images equal); it is set by how alike the images are, and its lower end falls like 1/N.
     (iii) From round 2 on, for any f: swaps at two places at once, all relative positions: ~N distinct symmetry-summed terms; round k:
         ~N^(k-1). A state near convergence carries swaps at finite density, so the number of patterns is exponential in N.
     So the PI's sentence ("a global sum struggles to represent independent local corrections occurring simultaneously") is exact for (iii),
     and holds for round 1 only through (ii).
     On the records: P22 (0.49, 6x6, round 5, stored share) and P33 (0.14-0.26 of the predicted gain, 8x8, round 1, fixed-node gain) are
     different quantities on different rounds; they are consistent in direction with (ii)/(iii) and cannot separate them. [conj, 60%] the
     fall is this counting. Deciding number (existing exact tables): the share of one round held by one extra symmetry-summed pair product,
     same round, at 4x4 / 6x6 / 8x8.
39b. WHY A LOCAL FACTOR ON TABLE ENTRIES. [exact] A product over places of local factors holds corrections at many places at once with a
     number of parameters independent of N; the local swap amplitude at bond b is a 2x2 minor of M(x), available at every bond from one table.
     Constraint from the loop's signs: a positive factor (Jastrow, exp of anything real) cannot move a node. The local factors must be
     allowed to change sign.
39c. A SIGNED, EXTENSIVE OBJECT BUILT FROM THE TABLE: the generating determinant.
     [exact; reviewed part: the m-exchange ratio is a minor of M(x) (item 34a review). Toy here: for 4 disjoint bonds on 4x4, all 15 swap
      sets equal the principal minors of the 8x8 bond block A(x) on full-bond slots, max rel. error 6.5e-14]
     det(1 + u A(x)) = sum over ALL subsets S of slots of u^|S| det A_S(x): one determinant sums exponentially many simultaneous patterns
     with product weights; its log is extensive when A decays; it changes sign.
     [exact] It is a pair product with extra fixed orbitals (Schur complement: psi_f(x) det(D + C W(x) B) = eps det of the enlarged matrix),
     so it has its own table and 38a applies to it again: a swap maps a member of the family to a member with permuted couplings.
     Candidate family closed in form under the loop: PAIR PRODUCTS WITH FIXED HIDDEN ORBITALS (two per bond).
39d. WHAT IS WRONG WITH THE PLAIN VERSION. [toy] Subsets with unpaired slots are not spin swaps (they are hop-type, tangent-like terms) and
     they dominate: at u = 0.05 / 0.2 / 0.5 the swap part is 0.90 / -0.70 / -15.0 and the rest -0.97 / +0.20 / +30.1 (random pairing).
     The pure swap sum is the plain determinant averaged over one sign per bond: 2^m terms, the exponential again.
     [conj, 50%; derived on paper only] A Pfaffian removes them at no cost: Pf(Lam + K(x)) with K = [[0, A],[-A^T, 0]] and Lam pairing the
     two row-slots (and the two column-slots) of each bond; by the Pfaffian sum rule only whole-bond subsets survive. It then contains,
     besides swap sets, rearrangements between different bonds (rows from one bond set, columns from another): physical spin
     configurations, weights not yet understood.
     Also open: shared-site sets (review: sign (-1)^k on NET flips); what the copy of a round into this family costs (adding two orbitals per
     bond per round is linear growth; refitting at fixed size is the copy).
     Literature owed before any design: hidden-fermion determinant / Pfaffian states exist in the NQS literature with network-valued hidden
     rows (from memory, not looked up); ours would have fixed couplings, i.e. a plain pair product in a larger orbital space.


### Item 40 (FN-lead, 2026-12-08 18:39; UNREVIEWED): the bond projection; relation to hidden-fermion states; what is realistic (PI's questions)

Toy: ansatz/code/toys/generating_det_is_a_pair_product_check.py. Literature read as ABSTRACTS ONLY: 2111.10420 (Moreno, Carleo, Georges,
Stokes), 2311.09450 (Liu, Clark), 2111.14148 (Ohsaka, Matsuoka). Wiki not searched beyond the index grep.

40a. CORRECTION TO 39c. [exact; toy: 20 configurations x 2 weights, max rel. error 1.3e-13; other slot-sign choices off by 40-140x]
     For a dimer covering C with hopping matrix k_C:
        psi_f(x) (1-u^2)^(parallel dimers of x) det(1 + u A_C(x)) = psi_f'(x),   f' = (1 + u k_C)^T f (1 + u k_C).
     The generating determinant is a one-body (Thouless) rotation of the pairing: it is just ANOTHER PAIR PRODUCT of the same size, no
     hidden orbitals needed. The 'unpaired-slot' terms are single hops onto an occupied site (a doublon and a hole): the unprojected state's
     amplitudes. So the 'family of pair products with fixed hidden orbitals' of 39c is the pair-product manifold itself, whose fixed point
     under the loop we know (the optimised pairing). WITHDRAWN as a new family. General statement [exact]: any single determinant or
     Pfaffian with configuration-independent couplings is a free-fermion transformation; with fixed hidden couplings the hidden block
     integrates out to a modified pairing f - B D^-1 C.
40b. THE PROJECTION, named (PI: 'retain minors only when both entries of a bond participate'). [exact] It is the Gutzwiller projection of
     the INTERMEDIATE state: swap = hop, hop back through a doubly occupied site (superexchange). The average over one sign per bond is a
     discrete Hubbard-Stratonovich field for the exchange; summing it is the auxiliary-field sign problem on a projected BCS state.
40c. THE PFAFFIAN FIX OF 39d FAILS. [derived on paper, not toy-checked] By the Pfaffian sum rule, Pf(Lam + K) with within-bond pairing of
     row slots and of column slots sums det A over (row bond set S_r, column bond set S_c) of equal size with a PRODUCT OF SINGLE-SITE
     weights: all spin flips of the designated sites at fixed S^z, uncorrelated between the two ends of a bond. That is a site-dependent
     spin rotation of the pair product (a general Pfaffian state of the same size), not a swap gas. DEAD.
40d. NO EXACT WAY AROUND IN GENERAL. [reduction mine; hardness theirs, abstract only] For A = [[0,B],[C,0]] the bond-paired sum is
     sum_S (+-u^2)^|S| det B_S det C_S, the normalising constant of a product of two determinantal point processes: #P-hard in general
     (Gillenwater, cited in 2111.14148), and computable in k^O(k) n^O(1) when the matrices have rank or treewidth k (2111.14148 result 3).
     So the structure of our matrix can help in exactly two ways: LOW RANK of the bond-to-bond part, or LOCALITY (entries decaying with
     distance: treewidth ~ L x range in 2D, or clusters).
40e. THE REALISTIC VERSION. Family: psi(x) = psi_f(x) prod over clusters c of F_c(x), F_c = sum over swap sets inside the cluster of
     w_S det A_S(x) (the exact, signed, bond-projected sum inside a cluster of <= c bonds, 2^c terms), weights translation-invariant.
     [exact] signed; extensive; one table; neighbours by rank-2 update; parameters = one weight per cluster shape, so the copy of a round
     is a small refit at fixed cost.
     Not killed by AR2 (local add-ons in SPIN coordinates explain 0.08-0.13): there locality was demanded of the spins; here the
     non-locality is carried by the table, and the factor is local in table coordinates only.
     Tension, stated: one round is a SUM of single-bond terms (linear step); a product of local factors holds it only up to the
     disconnected two-swap terms. The loop in this family converges to the family's own fixed point, not to the exact rounds.
     Deciding number (existing data, CPU, no training): decay of |M(x)| entries (and of the connected two-swap minor) with bond separation
     on Born rows of a pair product. Usable if the connected two-swap part falls below 10% of the disconnected part within 2-3 lattice
     spacings. [conj, 40% that it is]; a gapless (Dirac-type) pairing would give a power law and slow convergence in cluster size.
40f. RELATION TO THE TWO PAPERS (abstracts only). 2111.10420: Slater determinants in an enlarged space with hidden fermions, projected by
     a constraint parametrised by a neural network. 2311.09450: such a state = backflow with an r x r determinant factor and a rank-r
     additive correction to the orbitals. Ours: (i) with fixed couplings it is the degenerate corner of theirs and collapses to a plain
     pair product (40a); (ii) a table-built cluster factor is formally inside their class (a small determinant factor with
     configuration-dependent entries), with the network replaced by entries of the reference's own table; (iii) [exact] a swapped pair
     product f pi_b is a rank-2 change of the orbitals, i.e. exactly their low-rank correction with the swap fixed, so a backflow network
     can be read as choosing, per configuration, which swaps to apply: one determinant in place of the sum over swaps. What differs is what
     is kept: theirs gives up the table (every neighbour is a network evaluation; record P10), ours keeps it and gives up expressiveness.


### Item 41 (FN-lead, 2026-12-08 18:43; UNREVIEWED): the connected two-exchange term and the cluster expansion (PI's questions)

Records checked (grep: connected, factorise, independent exchanges, Mayer, cluster expansion): nothing. Toy:
ansatz/code/toys/connected_two_exchange_decay.py (d-wave BCS pairing, t = 1, Delta = 0.5, 16x16, antiperiodic in x; a short Metropolis walk,
3 configurations, low acceptance: ILLUSTRATIVE, not our state and not equilibrated).

41a. [exact; Schur complement; toy: checked on 200 bond pairs to 1e-8] For two site-disjoint exchanges a, b with 2x2 table blocks
        R_ab / (R_a R_b) = det(1 - T_ab),   T_ab = A_bb^-1 A_ba A_aa^-1 A_ab,
        connected share  f_ab = R_ab/(R_a R_b) - 1 = - tr T_ab + det T_ab.
     The connected part is a PRODUCT of one 'there' block A_ab and one 'back' block A_ba. If single entries fall like g(r), the connected
     part falls like g(r)^2: twice the exponent of a power law. The PI's hypothesis holds exactly; my 40e named the wrong quantity.
     Toy (relative sizes, medians): separation 1 / 2 / 3 / 4 / 5 lattice spacings: f_ab = 0.35 / 0.18 / 0.054 / 0.024 / 0.013, equal to the
     there-times-back block product within 15% at every separation; fitted exponents: product -2.4 (so single entries about -1.2), with
     periodic images flattening the last shells (2 to 5 spacings alone: about -2.8).
     Caveat that survives: in 2D the number of partner bonds at distance r grows like r (about 12 r), so the summed |f_ab| per shell is
     2.0 / 1.2 / 0.8 at 3 / 4 / 5 spacings in the toy: it converges, slowly. What enters the expansion is that sum times the swap weight.
     Also: T contains A_aa^-1, so a nearly vanishing single-swap ratio amplifies the connected share.
41b. THE CONNECTED-CLUSTER EXPANSION FROM THE DETERMINANT. [exact for a site-disjoint swap set S with invertible diagonal blocks]
        log R_S = sum_(a in S) log R_a + Tr log(1 + D^-1 O) = sum_a log R_a - (1/2) sum_(a != b) tr(T_ab-type 2-loops) + (1/3) 3-loops - ...
     D = diagonal blocks, O = off-diagonal blocks restricted to S. Every connected term is a CLOSED LOOP of blocks through distinct bonds:
     the 2-loop is 41a, the 3-loop is the bond-space triangle of item 34's correction. The linked-cluster theorem here is the cycle
     expansion of Tr log.
     The sum over swap sets is then a classical lattice gas of swaps: activity z_a(x) = (weight) x R_a(x) (signed), hard core for bonds that
     share a site, pair interaction e^(v_ab) = 1 + f_ab, three-body terms from 3-loops. Its Mayer expansion:
        Z(x) = prod_a (1 + z_a) * prod_(a<b) (1 + p_a p_b f_ab) * ...,   p_a = z_a / (1 + z_a),
     product form kept so that the factors can change sign. The Mayer bond is exactly the PI's R_ab - R_a R_b, normalised.
     Convergence is controlled by  kappa_a(x) = sum_b |p_b f_ab|  (Kotecky-Preiss type criterion, from memory, not looked up).
41c. WHERE IT MUST FAIL. [derived] p_a diverges where a single factor 1 + z_a vanishes, and R_a = psi_f(x_a)/psi_f(x) is large where
     psi_f(x) is small. So the gas is dilute and weakly interacting on typical configurations and dense near the reference's nodes, which
     is where the loop's sign corrections happen (items 10, 35: flips sit in the high-E_L tail). Locality is the right principle for the
     bulk; near the nodes the normalised expansion is not small. Unnormalised quantities (psi_f * R) stay finite there but do not factorise.
41d. IF THE CONNECTED PART STAYS LONG-RANGED: two other structures.
     (i) [exact] One determinant sums ALL closed loops, of any range, at cubic cost (40a): long-range correlation between hops is the cheap
         part. What is hard is the bond pairing (40b), and that constraint is strictly local (one sign per bond). So: long range by one
         global determinant, the constraint by exact sums inside clusters, coupling between clusters by cumulants in f_ab.
     (ii) [conj, 50%] A slowly decaying tail is smooth, hence carried by few long-wavelength modes: the far part of the bond-to-bond matrix
         is of low rank, the second tractable case of 40d (cost k^O(k) in the rank k). Split as in Ewald sums: near part by clusters, far
         part by a few collective variables. Deciding equation: the singular values of the far part of A(x).
41e. Deciding number (existing data; registered in PLAN before it is asked for): median f_ab by separation and kappa_a on Born rows of the
     symmetric 8x8 pair product, separately on the rows where round 1 flips the sign.


### Item 42 (FN-lead, 2026-12-08 18:47; UNREVIEWED): singular modes near a node, and the bond-pairing constraint (PI's hypothesis)

Records checked (grep: singular value / mode, condition number, deflation, rank-one): only S25 (cancellation between images). Toy:
ansatz/code/toys/singular_mode_split_check.py (same d-wave 16x16 toy as item 41: ILLUSTRATIVE).

42a. [exact] F(x) = f[U,D] = sum_k sigma_k p_k q_k^T, so W(x) = sum_k q_k p_k^T / sigma_k and psi_f(x) = +- prod_k sigma_k. A node of the pair
     product is sigma_min -> 0; generically ONE singular value vanishes there (a node is a surface of codimension one). All four blocks of
     M(x) inherit the same split: M = (1/sigma) a b^T + M_reg, with a = (f_DD q; q), b = (p; f_UU^T p).
42b. [exact; toy: second difference of 200 random minors 2e-13] A rank-one part enters any minor AT MOST LINEARLY:
        R_S = R_S^reg + (1/sigma) b_S^T adj(A^reg_S) a_S.
     This also holds under the average over bond signs (the average is linear), so for the bond-paired sum
        Z(x) = Z_reg(x) + (1/sigma) Z_1(x),   Z_1 = d/d eps Z[A_reg + eps a b^T] at eps = 0,
     and Z_1 is a RESPONSE FUNCTION of the regular swap gas, computed by the same cluster machinery. With psi_f proportional to sigma:
        psi_new(x) = psi_f(x) Z(x)  ~  ( sigma(x) Z_reg(x) + Z_1(x) ) x (the other singular values).
     The 1/sigma blow-up that made the swap gas dense near nodes (41c) is gone: the corrected amplitude is the old distance to the node,
     sigma, plus a shift Lambda = Z_1/Z_reg built from the regular part. THE SIGN CORRECTION IS A SHIFT OF THE NODE BY Lambda(x).
     Round 1 as the special case, no bond pairing needed: psi_1 ~ sigma (1 + alpha (E_reg - E)) + alpha Lambda_1, with E_L = E_reg + Lambda_1/sigma;
     the flip rule of item 10 (E_L - E > 1/|alpha|) is sigma < -alpha Lambda_1 / (1 + alpha (E_reg - E)).
     For rank K: a polynomial of degree <= K in the 1/sigma's with K-point response functions as coefficients: the 'tractable in the rank'
     case of 40d, made explicit. So locality (typical configurations) and low rank (near a node) are complementary, as the PI proposed.
42c. WHAT IT DOES NOT DO. [toy] On typical configurations there is no isolated small singular value: the five smallest are 0.063, 0.089,
     0.115, 0.145, 0.182 (median 3.7, largest 413): a continuum. Removing the K smallest modes lowers the far entries of W only modestly and
     then saturates: rms entry at 8 lattice spacings relative to 1 spacing: 0.30 (K = 0), 0.22 (1), 0.13 (4), 0.12 (16); fitted exponent
     -0.5 -> -0.9. So the split removes the node-specific divergence and returns the problem to the typical-configuration problem; it does
     not make the typical table short-ranged. In the toy the remaining tail comes from the long range of the pairing function itself (the
     decay theorem for inverses of banded, well-conditioned matrices, Demko-Moss-Smith, from memory, needs a short-ranged F).
     So my guess of 41d(ii), that the Ewald-type far part and the small singular modes are the same thing, is only partly true: [toy] a few
     modes carry about half of the far tail, not all of it.
42d. TWO KINDS OF NODES. [exact] (1) The pair product's own node: singular F, rank one, 42b applies. (2) A node of a symmetry-summed state:
     cancellation between images with every F(gx) regular (37a, S25): there is no singular mode to separate; the cure there is to keep the
     terms separate and never divide by the total. Our 8x8 states have mostly kind (2); a single symmetric pair product has only kind (1).
42e. Deciding number (existing data, registered in PLAN): the ratio sigma_2/sigma_min of F(x) on the rows where round 1 flips the sign.


### Item 43 (FN-lead, 2026-12-08 18:53; UNREVIEWED): can the node shift be absorbed into the pairing; how to store it (PI's questions)

Records checked (grep: node shift / displacement, absorb into the pairing, re-optimise the pairing): no row. Related recorded fact: the
pair product's tangent space holds 0-4% of a round's residual (PLAN_pfaffian l.39, P16), on image-summed states whose nodes are of the
cancellation kind (42d). Toy: ansatz/code/toys/node_shift_absorbable_check.py (d-wave 16x16, J2/J1 = 0.5 bonds, 160 configurations from a
short walk; typical configurations, sigma_2/sigma_min 1.4: ILLUSTRATIVE).

43a. THE NODE SHIFT OF ONE EXCHANGE, exactly. [exact; toy: R_b = R_b^reg + Lambda_b/sigma to 1e-12, and against brute-force determinants]
     For an antiparallel bond b = (i up, j down) the swapped pairing matrix is F + Delta_b with Delta_b of rank two (row i and column j):
     Delta_b = U_b V_b^T. Then R_b = det(1 + G_b), G_b = V_b^T W U_b (2x2), and with W = q p^T/sigma + W_reg:
        Lambda_b(x) = y_b^T adj(1 + G_b^reg(x)) x_b,     x_b = V_b^T q,  y_b = U_b^T p .
     In words: the singular mode sits at one end of the bond and a REGULAR table entry at the other end.
     A fixed change of the pairing shifts the node by p^T df[U,D] q (first-order perturbation of the smallest singular value): the same
     singular-mode factors times a CONSTANT. So 'absorb the node shift into the pairing' means: replace the regular entry at the other end
     of the bond by a configuration-independent number. That is the mean-field decoupling of the exchange (from memory: the fermionic
     mean-field theory of the Heisenberg exchange); re-optimising the pairing each round does exactly this part.
43b. WHAT CANNOT BE ABSORBED. [exact] The part of adj(1 + G_b^reg(x)) that varies with the configuration. In general no fixed pairing holds
     it: if the improved state's nodes were pair-product nodes for every round, fixed-node on the best pair-product nodes would be exact.
     [toy] Share of the round-1 node shift reproduced by a fixed pairing change (uncentred, two-fold held-out): the natural direction
     df* = sum_b g_b (f pi_b - f): 0.00; a free translation-invariant change of range <= 2 (12 parameters): 0.34 (in-sample 0.60);
     range <= 3 (24 parameters): 0.33 (in-sample 0.70). About a third, on a toy with few configurations.
43c. STORING THE REST WITHOUT LOSING THE TABLE. The shift is not stored as a function; it is GENERATED by a local rule on the reference's table:
        Lambda(x) = sum_b w_b y_b^T adj(1 + G_b^reg(x)) x_b  (+ cluster terms: the response Z_1 of 42b),
     with one weight per bond type or cluster shape. The reference stays an ordinary pair product with a fixed pairing and its compact
     table M(x); added per configuration: its smallest singular triple (sigma, p, q), obtainable from W by power iteration, O(N^2).
     The corrected state  psi = (sigma + Lambda) Z_reg x (other singular values)  is not a pair product: formally it is a
     configuration-dependent rank-two change of the orbitals (the form of 2311.09450), but its configuration dependence is computed from
     the reference's table instead of being a free network. Neighbours: rank-two update of M, then re-evaluate the local rule.
43d. THE COPY, RE-POSED (my approach). Each round: (1) absorb the average part into the pairing (a pair-product refit; keeps the table);
     (2) refit the few weights of the node-shift rule; (3) the positive amplitude part goes into Z_reg's local weights. Three small fits of
     fixed size, with the sign information confined to (1) and (2).
     NOT DERIVED, and the real test of 'repeatable': whether a round applied to this stored form gives the same form again with new weights
     plus terms of a higher cluster order, and how large those are. Next equation: (1 + alpha (H - E)) applied to (sigma + Lambda) Z_reg
     near the shifted node.
     Caveat (42d): cancellation nodes of symmetry-summed states have no singular mode; this construction is for a single symmetric pair
     product or for each term separately.


### Item 35 UPDATE (2026-12-08 18:53): round-1 flip-on, INTERIM (amp lead 18:51; 2 of 8 chains; the 8-chain grade stays the record)
- E_FN after one exact signed round on the poor start: 3.4e-4 relative above K (start about 1.0e-3). Round-1 gain 6.96(50)e-4 relative.
  Sign part (flip-on minus flip-off, 8 flip-off chains unpaired) 3.2(4)e-4 relative; amplitude part about 3.8e-4 relative.
- My registered lines: 'flip-on lower than flip-off' (65%): HOLDS. Gain 3.0e-4/site: MISSED low (measured 3.47(25)e-4/site, 2.4 sigma).
- REFUTED: my inference in item 35 that the fixed-sign step sat on a sign floor of about (2/3) D_K. Flip-on is 3.4e-4 above K while the
  Born-weight sign disagreement with K changed by only -6% net (D about 7.7e-4, 'floor' 5.1e-4). Named term that was wrong: a UNIFORM cost
  per unit of disagreeing Born weight. The flips happen where E_L - E > 1/|alpha| (item 10), i.e. where the cost per unit weight is largest;
  the bound of items 12-14 holds per row but its (2/3) prefactor is an average and does not apply to this selected set. Also K is a
  reference, not the truth. Consequence: Born-weight disagreement with K is NOT the measure of sign quality; the energy-weighted one is.
- Consistent with item 42b: the sign correction is a node shift concentrated where sigma is small, carrying about half of a round's gain.


### Item 44 (FN-lead, 2026-12-08 18:57): stop constructing, what to test, and the prediction written before it (PI: 'settle on the simplest promising construction')

44a. COUNTING PREDICTION for the pair-product-sum copy (38c) from a symmetric start. [exact counting; cond: classes nearly orthogonal, equal norm]
     Round 1: exact with three terms (38b): kept share 100%, the known case.
     Round 2's new part: symmetry classes of pairs of swaps (b0, b'): b0 one of two representatives, b' any of 4N bonds modulo the
     stabiliser of b0 (order 4), cross-type pairs merged: about N/2 classes each of types J1J1, J1J2, J2J2 with weights^2 1, 1, 1/16:
     total about 1.03 N. One added term holds one class: share per added term about 1/(1.03 N) = 6% (4x4), 2.7% (6x6), 1.5% (8x8).
     Orthogonality is plausible, not derived: <P_b> = 2<S.S> + 1/2 is about -0.17 on a nearest-neighbour bond of a good state.
44b. THE RECORD DISAGREES. P22 / P31 (6x6, rounds 5-6, unsymmetric image-summed base, share of the fixed-node gain): one added free pair
     product keeps 0.49 against 0.05 without it. A factor of about 18 above 44a at 6x6. Different round, base and metric, so not a
     refutation; but it means my account of this copy does not reproduce a number we already hold, and P32's 'not understood' stands:
     my 38d (the round is a sum of finite swaps) explains WHY tangent directions fail, not why one free term holds half.
     Candidate reasons, none derived: the fixed-node gain sits in a low-dimensional part of the correction (P23: 'a smooth multiplicative
     factor over the bulk'); the classes are far from orthogonal; a free pairing aligns with a superposition of classes.
44c. ASSESSMENT. Tonight five of my own steps were withdrawn within the hour (sign rule of 34, the 'closed family' of 39c, the Pfaffian fix,
     Ewald = singular modes, the sign floor of 35). One identity is reviewed (34a minor), one more is exact and toy-checked (38a). Items
     39-43 are unreviewed constructions on an illustrative state. Further construction before a test would be drift.
     There is no remaining mathematical question that blocks a test. There are two derivations of its outcome that disagree by a computed
     factor (44a vs 44b), which is the condition under which a test is worth running (CLAUDE.md point 9).
     Simplest promising construction: the pair-product sum. Nothing unproven is needed; round 1 is a built-in known case; on a pure pair
     product rounds 1-3 are exact, so every copy is graded against the truth and not against a proxy; the start is already being prepared.
     The test is specified in PLAN and waits for the PI's word. If it fails by counting, the local construction is justified by a number.

### Item 45 (FN-lead, 2026-12-09 18:2x): what the exact 6x6 rounds say, and the 8x8 round-2 prediction
Data (amp lead, exact, PLAN 'RESULT 2026-12-09 18:04'): same pure pair product, loop arm and joint-Lanczos arm, rounds 1-4.
- (45a) [measured, exact] FN error / variational error = r, with r = 0.66 (start), loop 0.69, 0.71, 0.71, 0.72, Lanczos 0.69, 0.69, 0.68, 0.67.
  The fixed node removes about 30% of the variational error at every round and in both arms. Consequence: the ordering theorem of item 36
  (variational, exact) carries over to the fixed-node energies in practice, with FN difference = 0.74-0.77 of the variational difference.
  This contradicts my registered guess that the fixed node would halve the arm difference. No theorem orders FN energies; this is a measurement.
- (45b) [measured, exact] sign disagreement with the ground state falls every round in both arms (loop x7.5, 2.8, 1.9, 1.8; Lanczos x7.5, 4.2,
  4.4, 3.8), spoil 3-5% of cure. Accumulation, with the greedy arm slowing: the loop fixes its early coefficients, Lanczos re-optimises all.
- (45c) [cond: r and the size factor carry from 6x6 and Hu et al. to our 8x8 state; conj] 8x8 round 2, FN above K: loop 1.9e-4, Lanczos 0.8e-4,
  difference 1.0e-4 (PLAN 'PREDICTION 2026-12-09' has the model, bands and the term each miss would name).
- (45d) [conj] the exact loop has no advantage over exact Lanczos at equal rounds, at any round (36 + 45a). Its case is cost alone: an exact
  round k needs k-exchange ratios in either arm (measured: three-exchange guide 3.0x the two-exchange one at 8x8), so only a STORED round,
  at constant cost per round, can beat Lanczos. The deciding comparison is at equal cost: the stored loop after k rounds against the deepest
  exact Lanczos step affordable at that cost. Exact 6x6 scale for it: the loop needs three rounds to pass Lanczos p = 2 (1.19e-4 against
  1.59e-4) and more than four to pass p = 3 (7.55e-5 against 5.70e-5), before any loss in the copy.

### REVIEW OUTCOME for items 37-43 (2026-12-09; blind Opus worker, numpy brute force up to 4x4 and Born samples of an 8x8 d-wave pair product)
Report: docs/theory/REVIEW_items37-43_2026-12-09.md (37 identity rows, 22 prose objections); scripts docs/theory/review_items37_43_scripts/.
I read every row. Verdicts I take over, each checked on its face against the reviewed minor identity (item 34a review) or a textbook expansion:
- 38a HOLDS exactly [REVIEWED]: P_b psi_f = -psi_(f pi_b) and the form of H psi_f, any f, any bond, 1.4e-14 at 4x4 J1-J2. Conditions: the eps
  convention of FOUNDATIONS and the UNROTATED basis (in the Marshall-rotated frame each J1 term changes sign).
- 38b CORRECTED: 'three symmetry-summed pair products hold round 1 exactly' needs a symmetry group that maps every J1 bond onto every other
  and every J2 bond onto every other (the lattice rotations). With translations alone it takes FIVE terms (three leave 62% of H psi_f). If f
  carries a character chi, psi_f carries chi^(N/2) sgn(g), and the symmetry sum must be built with that. Reused in 39a(i) and 44a: the
  'T = 3' of the FIXED arm and the known case 'round 1 = 100%' of the 4x4 copy test hold only with rotations in the sum (the amp lead found the same at 4x4 on 12-08 19:50: translation-only start leaves a 3-term residual of 1.8).
- 39b, 39c, 43a CORRECTED (sign): amplitude ratio = (-1)^k det A_S; one bond: -det(1 + G_b). 37c(iv): third-order term is +1/3, not -1/3.
  Same class as the withdrawn 34a/b absorption; 40a and 41a unaffected. The running code uses the reviewed identity with (-1)^k.
- 41b WITHDRAWN as written: only log R_S = sum_a log R_a + Tr log(1 + D^-1 O) as a DETERMINANT is exact. The loop series runs over closed
  walks that revisit bonds ('distinct bonds' is false from fourth order) and diverges where the spectral radius of D^-1 O reaches 1: on
  11-13% of three-bond sets on Born samples of an 8x8 d-wave pair product (11% of nearest-neighbour pairs), before any node. The product
  (Mayer) form is first order only. Consequence: 41c ('dilute, weakly interacting on typical configurations'), 40e's and 41e's deciding
  numbers and 41d's 'exact sums inside clusters' lose their basis and drop to [conj, unsupported]. If the local construction is reopened it
  starts from the determinant form (41a, 40a hold exactly), not from a cluster expansion.
- 42a holds for REAL F only (complex F: conjugates, det F = phase x prod sigma). 42b: the split removes only the 1/sigma_min part; Z_reg
  keeps 1/sigma_2, ..., and 42c's own toy has no gap (sigma_2/sigma_min about 1.4), so 'the node correction is a shift by Lambda' holds
  only where sigma_min is isolated; the flip-rule form needs 1 + alpha(E_reg - E) > 0. 43a's Lambda_b formula holds exactly.
- 43b '[exact] no fixed pairing holds it' -> [conj] (the argument assumed its conclusion). 43c: rank one suffices; the cost left out a
  re-solve of the singular triple at every neighbour, with slow power iteration when there is no gap.
- 38c overclaim CORRECTED: after compression into T' terms the tables are exact for the compressed state, not for the exact round; the
  neighbour error is relabelled as approximation error, it does not vanish.
- Not checked by the reviewer: 40d (#P-hardness, known to me from an abstract only), 37f (error budget; 'share' undefined): both stay [conj].

### Item 46 (FN-lead, 2026-12-09 19:2x; UNREVIEWED): which copy errors the next round amplifies, and whether the number of terms can stay fixed
PI (verbatim in PLAN): neighbours 'correctly by construction, rather than merely consistently'? a physical reason for a manageable number of terms?
- (46a) [exact] The PI is right (and the 12-09 review, objection 4): the tables of a compressed sum are exact for the COMPRESSED state. What the
  next round needs is stated by linearity: copy = psi + delta gives after a round (1 + alpha(H - E)) psi + (1 + alpha(H - E)) delta. An error
  component at energy Delta above E is multiplied by 1 + alpha Delta (alpha < 0): damped for 0 < Delta < 2/|alpha|, amplified above.
  8x8 pure pair product: alpha = -0.272 (round 1), -0.200 (round 2), so the line is Delta = 7.4 J and 10 J (total-energy units).
- (46b) [exact; cond: psi a singlet, noise uncorrelated between exchange neighbours] A multiplicative error delta(x) = n(x) psi(x) with n
  uncorrelated has energy <H_xx> under psi^2 = E/3 (S^z S^z part of a singlet), i.e. Delta = (2/3)|E|, extensive. 8x8: Delta = 21 J,
  1 + alpha Delta = -4.8 (round 1), -3.3 (round 2): norm^2 of that error grows 23x and 11x per round, and the factor grows with N.
  Identity check (docs/theory/item46_toy/toy.py, 4x4 J1-J2 exact ground state, 200 noise draws): Delta 5.649(8) against (2/3)|E0| = 5.639.
  This is the equation behind 'log / exp(net) copies fail and fail faster at 8x8' as far as their error is uncorrelated; the part of a
  network's error that is smooth between neighbours sits lower. [conj: which share is uncorrelated; existing copies could tell.]
- (46c) [exact for one exchange; cond for k] An error made of single exchanges on psi, delta in span{P_b psi}, has energy within the
  change of the <= 2z bond terms touching b: O(J), independent of N (P_b is unitary). Same toy: P_b psi sits 1.1-1.4 J above E0, the whole
  single-exchange span (63 dimensions, orthogonal to psi) between 0.55 and 4.26 J above, against a spectrum 20.5 J wide. Below the 7.4 J line:
  such errors are DAMPED by the next round. k-exchange residuals: <= about k times that [conj]; from round 2 on they approach the line.
  So the expectation 'a determinant-sum copy preserves what the next round needs' is this: its residual is a low-energy, local object
  (dropped or merged exchange terms), not that neighbours are 'correct'. NOT shown: that a nonlinear fit of the pairings leaves only such a
  residual; the fit's loss is an overlap, which does not weight by energy. If needed, the fit can add the energy of the residual to its loss
  (both are exact from the tables).
- (46d) [exact counting + physics] Number of terms. Round 1 is three symmetric terms at any size. From round 2 the exact state holds pairs of
  exchanges at every relative position: ~N classes, N^(k-1) at round k. Those at short separation influence each other (connected; their
  number is set by the decay of the connected part, 41a, not by N); the rest are products of independent corrections, each small but ~N of
  them, total weight growing with N. A plain sum must list each one; a pair product holds products of independent corrections only for
  corrections that are changes of the pairing (det(F + dF) = det F exp tr ln(1 + W dF)), and at the optimised pairing the round's
  correction is orthogonal to those (the energy gradient vanishes there; 43b toy 0.00-0.01). So no physical reason for a FIXED number of
  terms; a reason against, the same one that makes fixed-length determinant expansions lose accuracy with molecule size (not size-extensive).
  Manageable by physics: the connected terms. Consequence if the FIXED arm fades with size: store connected corrections as terms and
  independent ones as a product. The product form is what the network-with-table-ratio-inputs class was, whose error is of kind (46b).
  The open design question is therefore a product form whose error stays of kind (46c). No proposal yet.
- (46e) [exact to first order in the error's norm^2 eps, incoherent part only] With the step RE-OPTIMISED on the contaminated state (what the
  loop does), let m_k = <(H - E)^k> in the error, a = mu3/(2 mu2), s = sqrt(a^2 + mu2), |alpha| = (s - a)/mu2 of the clean state. Energy cost
  of the error before the round: eps m_1. After: eps [ m_1 + ( |alpha| (m_3 - 2 a m_2) - m_2 ) / (2 s) ]. For an error at one energy Delta
  the ratio is 1 + (Delta/2s)(|alpha|(Delta - mu3/mu2) - 1): below 1 for Delta < Delta* = 1/|alpha| + mu3/mu2, growing like Delta^2 above.
  8x8 pure pair product, round 1 (alpha -0.272, variational gain 0.118 J gives mu2 0.434, mu3 1.55): Delta* = 7.2 J; uncorrelated noise at
  21 J: ratio >= 22; an exchange error at 2 J: 0.25.
  Check (item46_toy/toy2.py; 4x4, trial = J2 = 0 ground state under the J2 = 0.5 Hamiltonian, eps 1e-5, +- pairs): exchange errors ratio 0.33
  measured, 0.31-0.35 formula; uncorrelated noise 2.88 measured against 1.19 from the one-energy form: the noise has a wide energy spread,
  so m_2, m_3 must be used, not Delta alone; the one-energy number is a LOWER bound for noise. Terms linear in the error's amplitude
  (coherent with psi) are not in this formula; for a dropped term they are the 'kept share' itself.
- (46f) [conj] Fixed-node grading. One graded round ignores bulk amplitude errors (only signs and the ratios on sign-violating bonds enter).
  But the NEXT round's signs are sgn(1 + alpha(E_L - E)), and the error of E_L under psi^2 has mean square eps m_2: the same high-energy
  content decides the false flips, through the tail of the E_L error (heavy-tailed for exp(net) copies, S168). Not derived as a number.
- (46g) [conj] Across many rounds: a damped kind of error injected at every copy reaches a floor (injection / (1 - ratio)); an amplified
  kind compounds geometrically and ends the loop within one or two rounds. Record to compare: S168 (stored round 2 at 8x8 pathological),
  kept share per round 58% -> 16% (memory note 'copy metric per round').
- (46h) EXISTING-DATA RUNG, number written first (asked of the amp lead 12-09): on 6x6 exact vectors of copies we already have, the residual
  delta = copy - (its projection on the exact round): eps, m_1, m_2, m_3, and the state's Delta*. PREDICTED: network copies (exp(net) class)
  m_1 between 5 and 12 J (uncorrelated limit (2/3)|E| = 12.1 J) and above Delta*; the two-pair-product copy below Delta*, 1-5 J. If a network
  copy's m_1 is below its Delta*, 46b is NOT the mechanism of the stored-round failures and the claim to the PI is withdrawn.
- (46i) [conj; for the PI's question on a factorised form] psi prod_b (1 + c_b r_b(x)), r_b = one-exchange ratio from the table, holds all
  products of distant corrections; at a neighbour the r_b are ratios of 2x2 to 1x1 minors of the SAME table, so a configuration with all
  its neighbours costs O(N^2), like the plain pair product. Where it fails: r_b ~ 1/psi near a near-zero amplitude, so m large factors
  overshoot the exact (finite) sum by psi^(1-m); there R_ab != R_a R_b (41a's det(1 - T) -> 0; the review's divergent 11-13%). Regular
  alternative: corrections inside the determinant, det(F + dF(x)) = det F exp tr ln(1 + W dF), size-extensive and finite at near-zeros, but
  a partial rank-two change gives 1 + k tr G + k^2 det G, not the exchange's 1 + k tr G + k det G: exact only as an average over a hidden
  0/1 variable per bond (39d, reviewed). No construction yet that is both regular and cheap.

### Item 47 (FN-lead, 2026-12-09 20:2x; UNREVIEWED): the factorised form of a layer of exchanges, without division
PI (verbatim in PLAN): exploit the independence of distant corrections without making amplitudes and neighbours expensive again? Then: 'proceed'.
- (47a) [exact; rests on 40a (reviewed) and 39d row 16 (reviewed); toy docs/theory/item46_toy/toy3.py: N = 6, 8, random f, three coverings,
  deviation 2.5e-16 to 1.3e-15; without the average the deviation is 0.56 to 10] For a set C of site-disjoint bonds and any pairing f,
      prod_{b in C} (1 - u^2 P_b) psi_f  =  2^-|C| sum_{s in {+1,-1}^C} psi_{f_s},   f_s = T_s^T f T_s,  T_s = 1 + u sum_b s_b (E_ij + E_ji).
  With u^2 = tanh(tau J_b / 2) the left side is proportional to exp(-tau H_C) psi_f. So a whole layer of simultaneous exchanges on a pair
  product is a UNIFORM average (positive weights) over one +-1 field per bond of ordinary pair products with locally dressed pairing.
  It is regular (no ratio, finite where psi_f vanishes), size-extensive (a product over bonds), and holds every product of distant
  corrections. Several layers (4 J1 and 4 J2 coverings on the square lattice): T = product of the layers' T_s, still one pair product per field.
- (47b) [exact] Where the earlier objects sit in it. Expanding the average in the number of exchanged bonds gives the determinant SUM (linear,
  not size-extensive: the loop's and Lanczos's form). Replacing the average by independent factors gives the RATIO PRODUCT of 46i (singular
  where psi_f -> 0). Keeping ONE field configuration per x gives a configuration-dependent pairing (backflow / hidden-fermion kind): regular,
  but a single member is 1 + u s tr A_b + u^2 det A_b per bond, and only the average removes the term linear in u; that linear term is a
  hop into double occupancy of the unprojected state, not an exchange. This is the equation behind 43b's toy (best fixed change of the
  pairing holds 0.00-0.01 of the round) and a mechanism candidate for the October backflow record (G3/G4/C11): a deterministic dressed
  pairing reaches the exchange only at second order, behind a first-order term the round does not contain. [conj for the record's cause]
- (47c) [conj; standard result I rely on from memory] No closed cheap form of the average in general: sum over bond sets of paired principal
  minors = <prod_b (1 + g n n)> in a free-fermion state, a Gutzwiller-type sum. So 'cheap and exact' is not available; the choices are
  (i) exact field sums on small clusters, (ii) sampling the fields together with the configurations, (iii) one table-determined field per
  configuration (saddle point), (iv) the ratio product with the near-singular mode split off (42, where sigma_min is isolated).
- (47d) [conj, order of magnitude] (ii) has a sign problem of its own: at fixed x the members fluctuate by ~ u sqrt(n_bonds) |tr A| around a
  mean correction ~ u^2; with u^2 ~ 0.13 (tau ~ |alpha|) and n ~ N/2 per layer this is of order one at 8x8 and grows with N. And a
  fixed-node guide must be a number per configuration, not a sampled average. So (ii) is for variational energies at best.
- (47e) Literature (abstracts only): the form 'average over auxiliary fields of dressed mean-field states, optimised variationally' is known
  for the Hubbard model (Sorella 2101.07045; Levy, Morales, Zhang 2308.08594). One arXiv search for the same on Gutzwiller-projected pair
  states / frustrated Heisenberg models returned nothing; I do not claim it is new.
- NEXT EQUATION (paper): for one bond and then one layer, the error of (iii) and of (iv) against the exact average, as a function of
  psi_f(x) -> 0: which of the two cheap forms stays bounded there, and at what order in u each first departs from the exact layer.

### Item 48 (FN-lead, 2026-12-09 20:5x; UNREVIEWED): the two cheap evaluations of a layer near a vanishing amplitude (47's NEXT EQUATION)
Notation: for an antiparallel bond b, e_b(x) = psi_f(x_b) (exchanged amplitude) and t_b(x) = psi_f(x) tr A_b(x) = the two single-hop amplitudes of
the unprojected pair state; both are finite determinants, no ratio. One member of the average: psi + s u t_b - s^2 u^2 e_b (one bond, real s).
- (48a) [exact] ONE bond: the single dressed pair product equals the exact exchange psi - u^2 e_b for the real field
      s*_b(x) = r - sgn(r) sqrt(r^2 + 1),  r = t_b / (2 u e_b),   |s*| <= 1,
  a function of two finite table quantities; nothing is singular as psi(x) -> 0. Toy (item46_toy/toy4.py, N = 8, random f, 1600
  configurations): deviation <= 3e-13 in every amplitude bin, max |s*| 1.00.
- (48b) [exact algebra; toy] TWO bonds. Ratio product: error = u^4 [ psi(x_ab) - e_a e_b / psi(x) ], which diverges like 1/psi(x). Single
  dressed pair product with the two one-bond fields: error = s_a s_b u^2 (mixed two-slot amplitudes, finite) + higher, bounded as psi -> 0.
  Toy, median error relative to the exact layer, by |psi|/median: below 0.03: ratio product 5.3 (max 1e4), dressed pair product 0.08;
  0.03-0.1: 0.72 against 0.15; at typical amplitude (0.3 and above) both 1-5%.
- (48c) [toy, random f = no locality, the harsh case] THREE bonds: below 0.03: ratio product 26, dressed pair product 0.41; typical: both
  2-12%. So the dressed pair product stays bounded where the ratio product fails, but independent one-bond fields degrade as bonds are added
  (0.08 -> 0.41): the fields of nearby bonds must be solved together.
- (48d) [conj] What remains after independent fields is made of two correlated single hops on different bonds: a local object; by 46c the
  benign kind of error, if f decays. Not shown.
- Meaning: a configuration-dependent pairing with the field DERIVED from the table (not learned) is the regular cheap form; this reopens,
  on paper only, the class I stopped in the 12-09 step back, now with a target. The ratio product is out as it stands.
- NEXT EQUATION: stationarity equations for all fields of a layer (one equation per bond), their range for a decaying pairing, and the cost
  of re-solving them at every exchange neighbour.

### Item 46h RESULT and item 46j (FN-lead, 2026-12-09 20:0x): the existing-data rung, and what it withdraws
Data (amp lead 19:53, 'COPY ERROR ENERGY RESULT'; /scratch/a/A.Otaifi/ansatz_runs/copyerr/result.json, code ansatz/code/copyerr/copyerr.py; 6x6
exact, five copies; known cases pass: random noise m_1 = 12.131(23) against (2/3)|E| = 12.091; exchange error 1.40 J; two broken versions fail).
- MEASURED: error energy m_1 of the copies: exp(net) copies 8.2 and 8.4 J; pair-product copies 6.1, 6.9, 6.8 J. The states' line
  Delta* = 20.3-24.3 J (alpha -0.08 to -0.10, mu3/mu2 = 10.2-12.1 J). m_1/Delta* = 0.27-0.40 for ALL five. With the full m_2, m_3 the
  error energy after a round is 0.23-0.49 of before: DAMPED, both kinds. The coherent term 2<psi*|(H-E)|delta> is as large as eps m_1
  and of either sign.
- AGAINST MY REGISTERED LINES (46h): 'network m_1 between 5 and 12 J': held. 'network copies above Delta*': MISSED (0.37-0.40 of it).
  'pair-product copy 1-5 J': MISSED (6.8 J). By 46h's own rule: 46b is WITHDRAWN as the mechanism of the stored-round failures on
  record, and the contrast 'network copies leave high-energy errors, determinant copies low-energy ones' is withdrawn for the copies we have:
  the two kinds differ by 8.3 against 6.5 J, both about half-way to the uncorrelated limit.
- (46j) [exact in the limit mu2 << (mu3/2mu2)^2, from 46e; matches the data: R1b 0.22 against the amp lead's 0.23-0.49 with full moments]
  ratio = (1 - Delta/Delta_s)^2,  Delta_s = mu3/mu2 = the energy of the STATE'S OWN dominant error (then |alpha| = 1/Delta_s).
  A round removes errors at the energy it is tuned to, leaves lower-energy errors nearly untouched, amplifies only errors above 2 Delta_s.
  Two regimes follow. (i) Near-converged network states: their own error is noise-like, Delta_s = 10-12 J at 6x6, close to the
  uncorrelated limit 12.1 J; every copy error sits below 2 Delta_s and is damped; the loop stalls there because the gain per round has
  shrunk to the size of the error each copy injects (S168: 4.7e-5 against 4.0e-5), a matter of MAGNITUDE. (ii) A mean-field start:
  8x8 pure pair product, Delta_s = 3.6 J, line 7.2 J: errors like the measured ones (6-8 J at 6x6, about half the uncorrelated limit,
  so 11-15 J at 8x8 if that share carries [conj]) would be AMPLIFIED, by (1 - 13/3.7)^2 ~ 6 per round. There the kind matters, and
  the copies measured so far, of either kind, are on the wrong side.
- Not covered by this data: copies of a pair-product loop's own rounds (the copy test now running); a dropped-term residual as in 46c.
  The targets here were stored fixed-sign states, not exact rounds.

### REVIEW OUTCOME for items 46-47 (2026-12-09; blind Opus worker; 4x4 exact, rings 8-20, d-wave pair products to 10x10)
Report: docs/theory/REVIEW_items46-47_2026-12-09.md (42 claims, 12 prose objections); scripts docs/theory/review_items46_47_scripts/.
- 46e's formula is WRONG (mine, never tested in its m_1, m_2, m_3 form). Correct to first order in eps, for an error orthogonal to psi, H psi,
  H^2 psi, H^3 psi: cost after = (eps/2s) [ mu2 + (3a - s) m_1 + (|alpha|(s - a) - 2) m_2 + |alpha| m_3 ], a = mu3/(2 mu2). Consequences: errors
  very low in energy (below ~0.4 J) are amplified, not damped; the upper line (7.4 J at 8x8) survives within 2-10%. 46j's (1 - Delta/Delta_s)^2
  was derived from my form and is WITHDRAWN until re-derived from this one.
- 46b/46g: the amplification picture holds only for eps << mu2/m_2 (about 1e-3 at 8x8). For larger errors a re-optimised round loses at most
  its own gain (noise at eps = 0.1 eats 56-59% of it); for exchange-type errors the term LINEAR in the error's amplitude dominates below
  eps ~ 1e-2. So 'noise is amplified, exchange errors are damped' is not established at the error sizes our copies have (eps 4e-6 to 1e-4
  at 6x6 is inside the small-eps range, and there the measured copies were all damped: 46h RESULT stands on the amp lead's full-moment numbers,
  which used my wrong formula: TO REDO with the corrected one; asked).
- 47a HOLDS exactly (4e-15), for site-disjoint bonds and layers applied in the stated order. 47b's per-bond member holds for ONE bond only:
  a layer's member is det(1 + u S A_C) with cross-bond minors (median deviation 25% d-wave, 94% random f); the linear (double-occupancy hop)
  term is large (median 1.37 against the exchange ratio 0.71). My link of that term to 43b and to the October backflow record does not follow.
- 47d is WRONG in kind: for the d-wave pair product the members of the field average keep ONE sign at fixed x (average sign 1.000 at L = 4-10;
  4x4 exhaustive: opposite-sign weight 1e-4). What grows is their spread: std/mean 1.3, 1.8, 3.1, 6.5 at L = 4, 6, 8, 10 for one layer (3.0 to
  9.6 for four layers): a variance problem, not a sign problem. Sampling the fields for VARIATIONAL energies is therefore open, not closed.
- Not checked by the reviewer: 46d (pair product and products of distant corrections), 47c (no cheap closed form), 46h, 47e.

### Item 49 (FN-lead, 2026-12-09 21:xx): the simplest configuration-dependent pairing with a PHYSICAL pairing (PI: 'not random ones')
Toys docs/theory/item46_toy/toy5b.py, toy6.py, toy7.py: 4x4 J1-J2 exact, d-wave BCS pairing (antiperiodic in x, Delta = 2.0 best of a grid,
3% random perturbation to lift the symmetric state's exact zeros; start 3.3e-2 above exact, sign disagreement 5.9e-2; exact Lanczos round
1.54e-2, sign 5.7e-3). A poor start with many near-zero amplitudes (a fifth of the configurations below 0.03 of the median): a harsh case.
- (49a) ONE LAYER of 8 site-disjoint J1 bonds, independent one-bond fields (48a): overlap with the exact layer 0.9988 (unchanged start 0.878),
  sign disagreement with the exact layer 8e-7 (start 4e-4); error 2.6% at typical amplitudes, 42% (bounded) below 0.03 of the median.
  Ratio product: overlap 0.0006 (destroyed by the near-zero amplitudes).
- (49b) ALL 64 bonds in one T (overlapping): FAILS, energy 0.22-0.92 above exact (worse than the start at every step scale).
- (49c) FULL ROUND as 8 layers chained with frozen fields (each layer's fields from the current dressed pairing of the same configuration):
  half step: exact layered round keeps 76% of the Lanczos round's gain, sign disagreement 2.5e-3; the chained pair product has overlap 0.972
  with it, sign disagreement 1.9e-2 (a third of the start's), and its ENERGY IS WORSE THAN THE START (5.9e-2). Full step: overlap 0.57.
  The simplest full-round version keeps part of the sign improvement and none of the energy improvement; errors compound over the layers.
- (49d) [exact counting] Chaining without freezing: layer l needs the state of layer l-1 at the exchange neighbours, whose fields need their
  own neighbours' tables: the reach grows by one exchange per LAYER, eight per round: worse than the exact round. Solving nearby fields
  jointly is the same problem plus an O(n^3) solve at every neighbour. The only version with constant cost per round stores the fields as
  a local rule of the configuration; then every neighbour needs a fresh determinant unless few bonds change (record P10: 36x the plain pair
  product for 3x3 backflow).
- Alternatives kept open (PI): (1) the short sum of pair products (copy test running at 6x6); (2) sampling the field average for variational
  energies (no sign problem for the d-wave pair product per the review; spread grows with size); (3) exact field sums on small clusters;
  (4) fields stored as a local rule, trained on the one-layer target that 49a shows is accurate.

### Item 50 (FN-lead, 2026-12-09 20:37): the field average as a sampled object (PI: what is sign-free, how the spread scales, neighbours jointly)
Configuration-dependent pairing (items 48-49) PARKED on the PI's word after 49c.
- (50a) [exact] Phi(x) = prod_{b in C}(1 - u^2 P_b) psi_f(x) = 2^-|C| sum_s psi_{f_s}(x). The measure over s is uniform coin flips: no sign
  by construction. What the review measured is a property of the ESTIMATOR: at fixed x the members psi_{f_s}(x) share the sign of Phi(x).
- (50b) [exact, given same-sign members at x] Phi(x')/Phi(x) = sum_s p(s|x) r_s, p(s|x) = psi_{f_s}(x)/sum_s psi_{f_s}(x) >= 0,
  r_s = psi_{f_s}(x')/psi_{f_s}(x). So a neighbour's ratio is the average, over fields drawn with the amplitude as weight, of ONE pair
  product's ratio: every neighbour of x comes from the same field sample and the same table, at the plain pair product's cost per sample.
  Likewise <Phi|H|Phi>/<Phi|Phi> = average over (x, s, s') with weight psi_s(x) psi_s'(x) >= 0 of the local energy of member s'.
- PREDICTIONS written before toys 8-9 (4x4 exhaustive; L = 4-10 sampled, d-wave pairing of the review, u^2 = 0.135):
  (i) amplitude estimator under uniform fields: var(ln member) proportional to the number of bonds, about 0.07 per bond (from the review's
      std/mean 1.8, 3.1, 6.5 read as log-normal), layers additive [conj]: relative variance exponential in bonds x layers;
  (ii) ratio estimator r_s under p(s|x): std of order 0.3-0.6 of a typical ratio, the same within 30% at L = 4, 6, 8, 10 (local) [conj];
  (iii) opposite-sign members sit in the lowest-amplitude bin of Phi and on the configurations where Phi and psi_f differ in sign; a single
      member's signs are therefore no better than psi_f's own on that set [conj].

### Item 50 RESULTS (2026-12-09 20:57; toys docs/theory/item46_toy/toy8.py-toy11.py; d-wave pairing of the review, tau = 0.272)
- (50c) 4x4 exhaustive, ONE J1 layer (256 fields): identity 2e-15. Opposite-sign members by amplitude of the layer's output (|Phi|/median):
  0.35 below 0.01, 0.11 at 0.01-0.1, 0.04 at 0.1-0.5, 0.003 at 0.5-2, 0.000 above 2; total weight 9.5e-5. They sit on the configurations
  where the layer changes the start's sign (5.8% of members there, 0.0000 elsewhere). Prediction (iii) HELD for where they sit; its last
  clause MISSED: a single member's signs agree with the layer's output far better than the start's (disagreement median 4.2e-5, best 9e-7,
  worst 6.7e-4, against 9.1e-4 for the start).
- (50d) Amplitude estimator under uniform fields, J1 layers: var(ln member) = 1.2, 3.5, 7.5, 8.0 for one layer at L = 4, 6, 8, 10
  (0.15-0.24 per bond; at L = 8: 1.8, 4.7, 7.5 for 8, 16, 32 bonds), and 6.0, 11.3, 19.8, 26.7 for four layers. Prediction (i): proportional
  to bonds HELD, coefficient MISSED (0.15-0.24, not 0.07: std/mean from 400 samples of a log-normal underestimates). Layers add sublinearly.
  The amplitude at a fixed configuration is not estimable by plain sampling at 8x8 and beyond.
- (50e) Neighbour ratio r_s under p(s|x) (Metropolis over fields, 4 configurations x 5 neighbours, 60 sweeps, autocorrelation not measured):
  std/|ratio| of one sample 0.58, 0.58, 0.55, 0.47 for one J1 layer at L = 4, 6, 8, 10; 0.91, 0.89, 0.93, 0.82 for four. Prediction (ii) HELD:
  local, size-independent. 4x4 exhaustive: median 0.88; ratios below 0.05 need ~9 samples to fix their sign.
- (50f) THE FRUSTRATING LAYERS BREAK IT (the review tested J1 layers only). Members with the sign opposite to the start's, typical
  configurations, uniform fields: 4 J1 layers 0.0000 at every L; 4 J2 layers 0.14, 0.26, 0.36, 0.40 at L = 4, 6, 8, 10; full round (4 J1 + 4 J2)
  0.32, 0.44, 0.50, 0.51. Average sign of the fields at fixed x under weight |member| (Metropolis, 4 configurations, 40 sweeps: rough):
  one J2 layer 1.00, 1.00, 1.00, 0.94; four J2 layers 0.81, 0.66, 0.47, 0.30; full round 0.74, 0.29, 0.11, 0.08. 4x4 exact, one J2 layer:
  average sign for energies 0.991, against 1.000 for a J1 layer. So 'sign-free' is a property of the unfrustrated exchanges on this pairing
  (the Marshall-rule part); with J2 = 0.5 one round at 8x8 already costs ~1/0.11^2 ~ 100 in samples, and it falls with size and rounds.
  [not derived: why the J1 layers are sign-free; no theorem; random pairings are not (review)].
- VERDICT on the sampled average for this model: PARK. Not a route at J2/J1 = 0.5 beyond 6x6; it would be one for an unfrustrated model.

### Item 51 (FN-lead, 2026-12-09 20:57): a fixed-node walk that carries the fields cannot beat the best single pair product
- (51a) [exact] Extended space (x, s), H_ext = H (x) 1 + lam L, L = Laplacian of the hypercube of fields (L >= 0, L const = 0), so the ground
  energy of H_ext is E_0. Guide G(x, s) = psi_{f_s}(x). Without sign violations the walk's mixed distribution is G(x, s) phi_0(x), whose sum
  over s is Phi(x) phi_0(x): the walker needs member ratios only (one table, plain pair-product cost, plus field flips).
- (51b) [exact] With the fixed-node rule in the extended space, H_ext^FN = (+)_s H^FN[psi_{f_s}] + lam L^FN and <F|L^FN|F> >= <F|L|F> >= 0, hence
  E_ext(lam) >= min_s E_FN[psi_{f_s}] for all lam >= 0, nondecreasing in lam. Every member is an ordinary pair product (pairing T^T f T), so the
  field-carrying walk is bounded below by the fixed-node energy of the best pair product. The gain of FN[Phi] over that bound is lost in the
  configurations where members disagree in sign (the 'thick node'), however small their weight.
- (51c) [counting] Imposing the constraint on the sign of Phi itself needs M field replicas per walker (ratio of means): cost ~M x (plain +
  field refresh), M >= 10-30 from 50c/50e for J1 layers alone, and a sign problem on top for the J2 layers (50f).
  Toy docs/theory/item46_toy/toy12.py (4x4, 3 bonds, 8 sectors): result appended below when it finishes.

### Item 52 (FN-lead, 2026-12-09 20:59): the line chosen while the PI is away, and predictions for the running pair-product-sum copy test
QUESTION (one): how many pair products does round k need, and how does that number grow with the lattice? It decides whether the determinant
compression can reach 10x10, which the 6x6 test cannot say.
- (52a) [exact, records 38e(iii), STORAGE_PROBLEM 1090] A FIXED class with a least-squares copy in the Born metric: the loop's fixed point obeys
  <d_i Phi|(H - E)|Phi> = 0, the variational stationarity of the class. So the FIXED-T arm converges to (at best) E*_T, the variational
  optimum of T symmetry-projected pair products, and can never pass below it; rounds add nothing a direct optimisation of the class lacks.
  Reading rule: FIXED-T energies must approach the control arm's E*_T from above. A FIXED energy below the control's is an unconverged control.
- (52b) [literature, same mathematical form: n non-orthogonal symmetry-projected determinants, fully optimised] Rodriguez-Guzman, Jimenez-Hoyos,
  Scuseria, arXiv:1408.2567, Sec. III.1 (text read; Fig. 3 not inspected), 2D Hubbard, U = 4t, half filling: share of the correlation energy
  6x6: 98.57% (n = 1), 99.46% (n = 10), 99.81% (n = 120); 8x8: 96.05% (n = 1), 97.90% (n = 10), 99.07% (n = 108).
  Computed from these: missing share falls as n^-0.42 (6x6) and n^-0.34 (8x8) between n = 10 and n ~ 110; at fixed n it grows from 6x6 to 8x8
  by 2.8 (n = 1), 3.9 (n = 10), 4.9 (n ~ 110), i.e. faster than the number of sites squared (1.78^2 = 3.2). Their words: 'with increasing
  lattice size, we need to increase the number n'. Assumption our problem may break: Slater determinants with spin and space-group projection
  on the Hubbard model, variational energy; ours are pair products on a frustrated spin model graded by fixed-node energy.
- (52c) PREDICTIONS for the 6x6 copy test, registered before any round >= 2 result (round 1, the 5-term known case, is in: kept 1.000).
  Variational error relative to exact, start 3.55e-3, exact rounds 7.14e-4, 2.99e-4, 1.67e-4, 1.05e-4.
  (i) control arm, class optima: E*_T proportional to T^-0.4 (band -0.3 to -0.5): E*_3 : E*_5 : E*_6 : E*_7 = 1.23 : 1 : 0.93 : 0.87.
  (ii) FIXED T = 5: plateau E*_5 in [4e-4, 7e-4] [conj, my bet 5e-4]: it keeps at most ~half of round 2's exact gain and stops by round 3
       (the 30% rule fires at round 3 or 4). FIXED T = 3 plateaus above the round-1 energy and fires first.
  (iii) GROWING T = 5 -> 7: never below the exact round-2 energy 2.99e-4 (from (i): 0.87 x 5e-4 = 4.4e-4).
  (iv) by the same law, holding exact round 3 or 4 at 6x6 needs T of order 10^2 (5 x (E*_5/1.67e-4)^2.5 ~ 80 for E*_5 = 5e-4), and ~4 times
       the missing share at 8x8 for the same T.
  Terms that would be wrong on a miss: the n^-0.4 law does not transfer from Hubbard determinants to pair products with a local-defect
  structure (then (i) fails first, in the control arm); or E*_5 lies far below the constructed round-1 state (then (ii) fails, FIXED T = 5
  holds round 2 at > 60%, and the sum is better than its literature cousin: the result that would keep this route alive).
- (52d) [counting, mine] Cost. A term whose pairing is not translation invariant needs the symmetry sum: |G| full tables per term (144 at 6x6
  for translations x C2 x spin flip, 256+ at 8x8) unless it is 'an invariant pairing with one local defect', whose translates all come from one
  table as local minors; then the guide's neighbour ratios need two-defect minors, the cost of the exact round-1 guide per term. A sum of T
  translation-INVARIANT pair products cannot hold a round: sum_b D^2_{g_b} needs the q != 0 pairing directions in pairs (g_q, g_-q).
  Asked of the amp lead: the per-step cost of the fitted T-term guide against the plain pair product and the exact round-1 and round-2 guides.
  Item 51 toy12.py: NOT FINISHED (solver too slow twice, stopped by its time limit; no number). 51b stands as a derivation only; its
  numerical check is claim 4 of the running review (REVIEW_items50-52), not repeated by me.

### REVIEW OUTCOME for items 50-52 (2026-12-09 21:59; blind Opus worker, own code, broken version per claim)
Report: docs/theory/REVIEW_items50-52_2026-12-09.md; scripts docs/theory/review_items50_52_scripts/.
- 50f HOLDS, and is WORSE than I measured: average sign of one full round at fixed typical x (4 independent chains per x, fields decorrelate
  in ~1.5 sweeps) 0.66, 0.40, 0.16, 0.04 at L = 4, 6, 8, 10, about exp(-0.035 N) (mine: 0.74, 0.29, 0.11, 0.08). Unchanged by layer order,
  Delta 0.1-5, t', mu, extended-s, sublattice-sign pairing. Imaginary u gives sign 1.000 but implements FERROMAGNETIC J2. Rule found: members
  keep one sign exactly when every bond factor is sign-free in the Marshall basis; the antiferromagnetic J2 factor is not. PARK stands.
- 50c WITHDRAWN in its sign statements: my 4x4 'opposite-sign J1 members near the zeros' were np.sign of amplitudes that vanish by symmetry
  (~1e-26). For the BCS d-wave pairing psi_f and every single J1 member are exactly Marshall-signed at 4x4 for any u; so the J1 layer changes
  no sign there, and my 'a single member has the layer's signs 20x better than the start' is void. Not a theorem of d-wave symmetry: random
  d-wave-symmetric pairings give average sign 0.90-0.99.
- 50d: var(ln member) grows with bonds within a layer, layers do NOT add; the log-normal reading overstates the true 4x4 relative variance
  10-60 times. 'Exponential in bonds x layers' and 'not estimable at 8x8' DO NOT FOLLOW and are withdrawn; the true spread above 4x4 is open.
- 50b/50e: algebra holds; one-sample spread of a neighbour ratio ~0.5 for one J1 layer, size-independent (HOLDS); four layers 1.2-1.4
  (mine 0.82-0.93 was low). My cost wording FAILS: every field sample has its own table; an independent sample costs ~n_layers N^3/2, and
  the estimator needs 25-140 samples per x. 'All neighbours of x from one sample' is true per sample, not 'at the plain cost' overall.
- 51b HOLDS (proved: the fixed-node field Laplacian >= the plain one >= 0; 4x4 numerics). The walk is far ABOVE the bound: at lam = 100
  above even the worst member (-7.987 vs -8.012). At tau = 0.272 FN[Phi] (-8.039) is itself above the best member (-8.043): at 4x4 there is
  no gain to lose; at tau = 1.5 the walk loses the gain of 0.22 plus ~0.7. 51a holds exactly.
- 52a HOLDS WITH CONDITIONS: amplitude least-squares copy (equivalently Born-weighted ratio fit) with a free scale; then exact for any alpha,
  attracting for alpha < 0. A Born-weighted LOG fit moves the fixed point in proportion to alpha (8e-4 above the optimum at alpha = 0.1);
  a fixed scale breaks it. So the reading rule 'FIXED-T approaches E*_T' holds for the amplitude-L2 copy the test uses, to be confirmed
  with the amp lead.
- 52b: the six percentages and my exponents are right, but the reference energies' own errors (+-0.01 t, +-0.03 t) move the 6x6 exponent
  between 0.32 and 0.61 and the 8x8/6x6 ratio at n ~ 110 between 2.7 and 11; the paper states no size law.
- 52d FAILS as an exact statement: with all four boundary twists allowed, the 4x4 round-1 target lies inside the 81-dimensional span of
  translation-invariant pair products (4e-15); two terms suffice on rings of 8 and 10. It holds only if every term keeps f's own twist
  (8% stays outside). So invariant terms of other twists are a CHEAP family worth knowing: no symmetry sum, plain cost per term.
AMENDMENT to 52c, 2026-12-09 21:59, before any round >= 2 result exists (checked: delta_today has only the round-1 line): prediction (i) widened to
  E*_T ~ T^-x with x in [0.3, 0.6]; (iv) '~4 times at 8x8' replaced by 'between 3 and 11 times, weakly supported'. (ii) and (iii) unchanged.

### Item 53 (FN-lead, 2026-12-09 22:00): a cheaper family for the copy, from the review's counterexample to 52d
- (53a) [exact] A translation-invariant pairing with another boundary twist is, in f's frame, f'_ij = F'(i - j) e^{i phi.(r_i + r_j)}; every site
  sits in exactly one pair, so the phase is prod_i e^{i phi.r_i}, the same for every configuration. psi_f' is therefore an ordinary
  translation-symmetric spin state built on a shifted momentum grid: no symmetry sum, the plain pair product's cost, exact neighbour ratios.
- (53b) [review, 4x4] The four twists together span the round-1 target exactly (rank 81); one twist leaves 8% outside; a single fitted term
  leaves 18%. Where my 52d argument failed: it was a tangent-space argument at f, and terms far from f are not bound by it (the same lesson
  as record P32, 'nonlinear finite move'). 4x4 cannot decide how many terms are needed (the span is a large part of the sector there).
- (53c) PREDICTION, registered before the amp lead is asked: at 6x6, T translation-invariant pair products with free twists, fitted to the
  exact round-1 state, keep UNDER 50% of the round's exact energy gain for every T <= 8 [conj, my bet 60%; kept share at T = 8: 20-45%].
  Reason: the exact round is 4 classes x 36 translated defects, and the span of invariant terms per twist grows with the number of
  independent pairing amplitudes (~N/2), not with the sector's dimension, so the 4x4 inclusion should not survive at 36 sites.
  Lines: KEEP ALIVE if T <= 8 holds >= 80% of round 1 (then this family, at T x the plain cost, replaces the symmetric sum in the FIXED arm,
  and rounds 2-3 are run with it); KILL if T = 8 holds < 50%. Term wrong on a miss: 'span grows with the pairing amplitudes only'.
  Cost: one extra arm on the existing sample set and fit code, inside the copy test's approved line (<= 30 H100-h-eq, CPU).

### Item 52c, FIRST RESULT (2026-12-09 22:29): prediction (iii) MISSED
Amp lead, COPY TEST RESULT 6x6 grow round 2 (runs/j1j2/ppsum_6x6/grow.json, fn_grow_r2.json): T = 6 symmetric pair products keep 1.014 of
the exact round-2 energy gain (0.945 by norm): variational error 2.935e-4 against the exact round's 2.992e-4, fixed-node 2.105e-4 against
the exact loop's 2.12e-4 (Lanczos 1.59e-4); sign disagreement 6.35e-5 (exact loop 6.3e-5).
My line 'GROWING to 7 never passes exact round 2 (2.99e-4); 0.87 x 5e-4 = 4.4e-4 expected' is wrong already at T = 6. Term that failed, as
named: the slow n^-0.4 law of Hubbard determinant sums does not transfer; one added symmetric pair product holds one whole round at 6x6.
Consequences: (iv) ('T of order 10^2 for rounds 3-4') is void; (i) and (ii) are still open (control and FIXED arms not in) but (ii)'s
basis is weakened: E*_5 may lie well below the constructed round-1 state. What the result does NOT yet show: FIXED size (the PI's
question), rounds 3+, 8x8, and the cost of a symmetric term (asked).

### 8x8 round-2 grades against the registered prediction (2026-12-09 22:30; amp lead, runs/j1j2/pp8_pure/r2_grades)
Fixed-node above K: Lanczos p=2 1.22(12)e-4 (pred 0.8e-4, band 0.2-1.9e-4: HELD); loop 1.80(16)e-4, chain-scatter error, gate NOT QUOTABLE
(pred 1.9e-4, band 1.2-2.6e-4: HELD); loop - Lanczos +5.9(2.0)e-5 (pred +1.0e-4, band 0.6-1.4e-4: at the lower edge, inside within its
error). Variational above K: loop 6.2(1.4)e-4, Lanczos 5.3(1.5)e-4. Model term that was off: FN error / variational error above exact =
(1.80+2.4)/(6.2+2.4) = 0.49 and (1.22+2.4)/(5.3+2.4) = 0.47, against 0.69(3) at exact 6x6 (item 45a): the fixed-node step removes a larger
share of the error at 8x8 from this poorer start. The ratio is not size-independent; item 45a holds at 6x6 only.
Item 52c, SECOND RESULT (2026-12-10 00:06): GROWING round 3, T = 7: kept 0.994 by energy (0.864 by norm); variational 1.516e-4 (exact round 1.507e-4),
fixed-node 1.075e-4 (exact loop 1.19e-4, Lanczos 5.70e-5), sign disagreement 2.86e-5. One added symmetric pair product per round holds
three rounds at 6x6; the copy drifts from the exact round state (norm share 1.000, 0.945, 0.864) without losing energy, as expected of a
class that is optimised and not merely matched (52a). Open: FIXED size, control optima, invariant arm, cost per term, 8x8.
Item 52c, THIRD RESULT (2026-12-10 01:02): FIXED T = 5, round 2: kept 0.991 by energy (0.874 by norm); variational 3.031e-4 (exact 2.992e-4),
fixed-node 2.190e-4 (exact loop 2.12e-4, Lanczos 1.59e-4), sign disagreement 6.7e-5. Prediction (ii) MISSED (plateau 4e-4 to 7e-4, at most
half of round 2). Term that failed, as named in 52c: E*_5 lies far below the constructed round-1 state (E*_5 <= 3.03e-4 < 7.14e-4): the five
pairings of round 1 were fixed by construction, and freeing them is worth a whole round. By 52a the FIXED arm must still stop at E*_5;
the test of fixed size is now round 3 (exact 1.67e-4) and round 4 (1.05e-4), and the control's E*_5.
Item 52c, FOURTH RESULT (2026-12-10 02:03): FIXED T = 5, round 3: kept 0.850 by energy (0.594 by norm) of the exact step from its own stored state;
variational 1.558e-4 (exact step from the copy 1.299e-4; exact loop round 3 1.67e-4), fixed-node 1.128e-4 (exact loop 1.19e-4, Lanczos
5.70e-5), sign disagreement 2.7e-5. Gains per round of the FIXED arm: 2.83e-3, 4.11e-4, 1.47e-4, with kept shares 1.000, 0.991, 0.850 and
fit losses 1.9e-7, 1.6e-4, 3.1e-4: the pattern 52a predicts on approach to E*_5 (the tangent share of the step falls as the state nears the
class optimum). Not yet a stall. Note: the exact step from the optimised 5-term state (to 1.299e-4) is larger than the exact loop's own
third round (to 1.67e-4): freeing the pairings changes which errors remain.
Item 52c, FIFTH RESULT (2026-12-10 02:43): CONTROL T = 3, fitted to the exact 6x6 ground state (not energy-optimised, so an upper bound on E*_3):
variational 4.52e-5, fixed-node 2.87e-5, overlap 0.999938, sign disagreement 1.9e-6. Hence E*_3 <= 4.5e-5 and E*_5 <= E*_3: prediction (ii)'s
plateau (4e-4 to 7e-4) is wrong by an order of magnitude; (i) (ratios of class optima) awaits T = 5, 6, 7. Reading by 52a: the FIXED arm at
1.56e-4 after three rounds is far from its floor; the falling kept share (0.991, 0.850) is then NOT the approach to E*_5 that I wrote in
the fourth result but a property of the round-by-round fit (norm share 0.874, 0.594; fit loss rising): withdrawn, open.
[conj] The decisive unknown is the size dependence of this class: one term holds 4x4, three hold 6x6 to 5e-5; how many at 8x8 and 10x10?
Item 52c, SIXTH RESULT (2026-12-10 02:46): FIXED T = 3, its 'round 2' (the first exact step from the start, 3.599e-3 -> exact 7.292e-4): kept 1.000 by
energy (0.975 by norm), variational 7.298e-4, fixed-node 5.07e-4. Three free symmetric terms hold the first round that needs five by
construction. My line 'FIXED T = 3 plateaus above the round-1 energy and fires first' is not yet tested (next rounds).
Item 53c, FIRST RESULT (2026-12-10 03:14): invariant arm, T = 1 (best of 4 twists): worse than the start (kept -0.65 of round 1 by energy; variational
5.38e-3 against the start's 3.55e-3). Consistent with the prediction's direction; T = 2, 4, 8 decide. Cost fact from the amp lead: the
symmetry sum of the test is 16 images, so a symmetric term costs 16 determinants and a T-term symmetric sum 16 T (the start itself: 16).

### Item 52c, RESULTS of the night and item 54 (2026-12-10 04:33)
- CONTROL T = 5 fitted to the exact 6x6 ground state: variational 8.89e-6, fixed-node 5.84e-6, overlap 0.999988, sign disagreement 1.8e-7
  (runs/j1j2/ppsum_6x6/control.json, fn_control_T5.json). With T = 3 at 4.52e-5: E*_5/E*_3 <= 0.20. Prediction (i) (T^-0.4, ratio 0.81)
  MISSED: the class converges as about T^-3 at 6x6. Placement (ketworks pointers, not checked in the papers): 8.9e-6 relative is
  -0.503806/site against the best published -0.503807 and exact -0.503810.
- FIXED T = 3, round 3: kept 0.893, variational 3.98e-4 (runs/j1j2/ppsum_6x6/fixed3.json). INVARIANT arm: T = 1 keeps -0.65, T = 2 keeps
  0.23 of round 1 (prediction 53c: < 0.5 for T <= 8; T = 4, 8 pending).
- All four of my 52c lines were wrong in the same direction. The common failed term: I transferred the behaviour of sums of Slater
  determinants (uncorrelated terms, Hubbard) to sums of projected pair products, whose single term is already a correlated spin state
  3.5e-3 from exact; and I took the constructed round-1 pairings as near the class optimum.
- (54a) What 6x6 now says: a short FIXED sum of symmetric pair products can represent the ground state to 1e-5; the rounds reach only
  1.5e-4 in three steps. The representation is not the bottleneck at 6x6; the route to it is. Since 52a makes the loop an optimiser of the
  class, the fair competitor is direct energy optimisation of the same class.
- (54b) What it does not say: size. 4x4: one term exact. 6x6: T = 3 -> 4.5e-5, T = 5 -> 8.9e-6. Record P33: at 8x8 a second pair product
  stored 0.14-0.26 of what the 6x6-calibrated model predicted (6x6: 0.49). 6x6 alone is not a verdict.
- (54c) PREDICTION for 8x8, registered before asking for it: T symmetric pair products fitted to our best 8x8 network K on its own samples.
  T = 1 must reproduce a single pair product's known gap to K (known case). For T = 5: infidelity to K >= 1e-3 (6x6 against exact: 1.2e-5)
  and variational energy >= 3e-4 relative above K's [conj, my bet 60%]. Basis: P33's factor 2-3.5 loss of storage from 6x6 to 8x8, the
  sector growing from ~1e7 to ~1e15 states while the parameters per term grow by 3.2, and 1408.2567's direction. Lines: ALIVE if T <= 8
  comes within 1e-4 relative of K's variational energy (then: energy-optimise the sum and grade it by fixed-node against K); DEAD for
  10x10 as a stand-alone guide if T = 8 stays above 1e-3. Term wrong on a miss: 'expressive power per term falls with the sector size'.
Item 53c, RESULT (2026-12-10 05:34): invariant arm, T = 8 (best of 10 twist assignments): keeps 0.460 of round 1 by energy (0.334 by norm), variational
2.25e-3, fixed-node 1.49e-3 (exact round 1: 4.94e-4); T = 1, 2: -0.65, 0.23 (runs/j1j2/ppsum_6x6/invariant.json). Prediction HELD (< 50% for
T <= 8; my range 20-45% was slightly low). KILL line met: translation-invariant pair products without a symmetry sum do not hold a round
at 6x6 at up to half the start's cost; the 4x4 inclusion was a small-lattice effect, as argued in 53c. Family closed.

### Item 54c, FIRST RESULT (2026-12-10 07:10): 8x8, ONE symmetric pair product fitted to K
Amp lead (runs/j1j2/ppsum_8x8_fitK/fit_T1.json): 1024 symmetry images, fitted on 60000 of K's Born rows, graded on 180032 held-out rows:
infidelity to K 5.74(27)e-3 (to K's A1 part 3.63e-3; K itself has A1 weight 0.99788, so 2.12e-3 is the floor for any symmetric state);
variational energy by reweighting on K's rows -31.91385(100), i.e. 6.1(4.4)e-5 relative ABOVE K's; sign disagreement with K 3.3(4)e-4;
cost 1024 determinants per amplitude = 8 x K. Broken version (shuffled target) rejected (overlap 0.004).
Against 54c: the infidelity line (>= 1e-3) holds trivially (floor 2.1e-3: my line did not allow for K's asymmetry, a defect of the
prediction); the energy line (>= 3e-4 above K's for T = 5) is heading for a MISS: T = 1 is already at 6(4)e-5, inside the ALIVE line (1e-4)
within its error. NOT YET ACCEPTED as a number: (a) the energy is a reweighted estimate on K's samples, to be confirmed by sampling the
fitted state itself; (b) my known case (the unfitted pure pair product's known gap to K under the same estimator, with and without the
1024-image sum) has not been run, so it is not known whether the gain comes from the symmetry sum or from the fit. Both asked.
If confirmed: the size-dependence worry of 54b is answered at 8x8 for T = 1 (the class with the full symmetry sum is within 1e-4 of K
variationally at 8 x K's cost), and the next steps are the fixed-node grade against K and direct energy optimisation of the sum.

### Item 54c, SECOND RESULT and item 55 (2026-12-10 11:48)
**Data (amp lead, runs/j1j2/ppsum_8x8_fitK/fit_T3.json).** 8x8, T = 3 symmetric pair products fitted to K on 180000 Born rows: train loss
1.73e-3 (T = 1: 1.86e-3), but on 180032 held-out rows infidelity 6.2(2.3)e-2, reweighted energy 5.4(2.7)e-2 above K's, effective sample
size 1507 of 180032, sign disagreement 1.07(9)e-3. T = 5 stopped on budget. T = 1 check (own-sample energy, known case) not in yet.
**6x6 closing statement (amp lead summary 11:45).** FIXED T = 5 keeps 1.00/0.99/0.85 per round, FN after round 3 1.13e-4 (exact loop
1.19e-4, Lanczos 5.7e-5); GROWING 1.00/1.01/0.99, FN 1.07e-4. Second start of the control: T = 3 3.4e-5 (first 4.5e-5), T = 5/6/7
1.33/1.26/1.28e-5 (first 0.89/0.86/0.85e-5). WITHDRAWN (mine, 54a): 'the class converges like T^-3 at 6x6'. From T = 5 to 7 the fitted
energy is flat in both starts and the starts differ by 50%: what is measured is an upper bound ~1e-5 on the class optimum for T >= 5,
fit-limited or class-limited not known. FIXED T = 3 round 1 was a fitter stall (no accepted step), not a capacity number; that arm is void.
Cost per fitted term: 36 x the plain projected pair product at 6x6 (576 images against 16); counted 64 x at 8x8, 100 x at 10x10.

**55a. Reading the T = 3 failure [derived from the two numbers, two-level model of the weights].** r(x) = psi_T(x)/K(x) on K's Born rows.
The fit minimises var(r)/|<r>|^2 on the train rows (1.7e-3: r is flat there). On held-out rows <|r|^4>/<|r|^2>^2 = n/ESS = 119. If a
fraction p of rows carries |r|^2 = R times the typical value: p R^2 = 119 and (infidelity) ~ p R = 0.06, so R ~ 2000, p ~ 3e-5: about
FIVE held-out rows where |psi_T| is ~45 times K, and they carry the whole 6% and the whole energy shift. The same five-in-180000 exist
in the train set and were fitted away one by one (12k+ parameters). So the number is NOT a capacity of the class; it says the fitted
function has rare spikes relative to K that K's own samples cannot police. T = 1 has n/ESS = 1.03: no spikes.
Candidate terms [conj]: (i) cancellation: the three terms are individually much larger than their sum on typical rows, and the
cancellation fails on rare rows; decided by kappa = <sum_t |c_t D_t|^2>/<|psi_T|^2> on K's rows (kappa >> 1: cancellation; ~1: not).
My bet kappa >= 10 [conj, 65%]. (ii) K is small on those rows (near K's nodes) and a sum of three determinants is not: decided by where
the five rows sit in K's amplitude distribution. Both are readable from fit_T3.npz (existing data, rung 2). Status of the T = 3 line by
CLAUDE.md point 2: NOT UNDERSTOOD until kappa and the five rows are seen; no T > 1 fit to K runs until then (T = 5 stays stopped).
Structural remark [exact]: a loss sampled only from K cannot bound psi_T where K has no samples; energy optimisation samples from psi_T
itself and has no such blind side. This is one more reason (54b) that the fair probe of the class at 8x8 is direct energy optimisation,
started from the T = 1 fit; the fit to K is only a cheap first look and it has now given what it can for T > 1.

**55b. K's symmetry handicap [exact identity, then conj on the size].** H commutes with the point group. P = projector on the fully
symmetric sector, w = ||P K||^2/||K||^2 = 0.99788(18) (measured). Then E_K = w E_A + (1 - w) E_R, with E_A the energy of the projected
state P K and E_R that of the remainder, hence
   E_K - E_A = (1 - w) (E_R - E_A),   relative to |E| = 31.9:  6.6e-5 x (E_R - E_A)/J1.
The remainder lives at zero momentum in the other point-group sectors; their lowest levels at 8x8 are a few tenths of J1 above the
ground state and the remainder is an average, not the lowest level, so I expect E_R - E_A between 0.5 and 3 J1: the projected K lies
3e-5 to 2e-4 BELOW K [conj, 70% for >= 3e-5]. Two consequences. (1) The 54c line 'within 1e-4 of K' was measured against a benchmark
that carries this handicap; the T = 1 state at 6(4)e-5 above K is then roughly 1e-4 to 2.5e-4 above K's symmetric part, i.e. the ALIVE
reading is weaker than the gate says. (2) Projecting K on the point group (8 x K's cost, the same 1024 evaluations as the T = 1 state)
is a candidate better guide in its own right; not in TRIED_IDEAS (A51 is about the sign network). E_A needs no new samples:
E_A = <(PK/K)^* E_loc^K>_K / <PK/K>_K on the rows that gave w (rung 2). Its fixed-node energy is a separate question: the sign
disagreement between K and P K on the same rows says how many signs the projection changes; also T = 1 against P K instead of K.
Prediction registered now: E_A - E_K = -(3 to 20)e-5 relative; sign disagreement K vs P K below T = 1 vs K (3.3e-4), i.e. most of the
3.3e-4 is NOT K's asymmetry [conj, 55%].

**55c. Two derivations of the T = 1 fixed-node energy against K that disagree (so a grade would be informative, CLAUDE.md point 9).**
(A) ratio: fixed-node error / variational error above exact is 0.47-0.49 for the 8x8 loop states (item 52c block), so
FN(T1) - FN(K) ~ 0.5 x 6(4)e-5 = 3(2)e-5. (B) signs: if the 3.3e-4 sign disagreement is T = 1's error, the 6x6 pairs (sign weight, FN
error) = (2.9e-5, 1.08e-4), (6.4e-5, 2.1e-4) extrapolate to 5e-4 to 1e-3 above K. They differ by a factor 15-30. 55b's sign number
moves (B): the part of the 3.3e-4 that is K's asymmetry does not count against T = 1. No grade asked yet: first the T = 1 check and 55b.

### Item 55 RESULTS and item 56 (2026-12-10 13:14) (amp lead, runs/j1j2/ppsum_8x8_fitK/check2.json, vmc_fit_T1.json, known.json)
**T = 1 confirmed at the 1e-4 level.** Own-sample energy of the fitted single symmetric pair product: 1.16(38)e-4 relative above K's
(reweighted 6.1(4.4)e-5; with later burn-in 1.4-1.6e-4): the gap to K is 0.6-1.6e-4, not resolved below that. Known case reproduced:
the unfitted pair product is 4.14(3)e-3 above K (record 4.16e-3); with the 1024-image sum and no fit 4.05(6)e-3. So the symmetry sum
alone gains 1e-4 and the fit under the sum gains 3.9e-3: optimising AFTER projecting is worth 40 times projecting after optimising.
54c: the energy line (>= 3e-4 above K for T = 5) MISSED already at T = 1; fifth miss in the same direction. Failed term: I took the
optimised unprojected pair product as the measure of what one pair product can do. Our own record said otherwise and I did not use it:
TRIED_IDEAS G2, 6x6, full projection: pair product alone 6.3e-5 against 4.74e-5 with the network factor.
**55a: my bet MISSED (kappa = 1.02-1.13, no cancellation); candidate (ii) is the cause.** The ten heaviest held-out rows are K's smallest
amplitudes (rank 1-25 of 180032, ln|K| 8-11 below the median); there the two added terms are 10-90 times K. Top 5 rows carry 3.8% of the
weight, top 100 5.5% (T = 1: 0.04%, 0.25%). Mechanism [named term]: the loss is a ratio psi_T/K on K's samples; near K's zeros the
ratio is singular, such rows are rare (3e-5), the fit removes the few it sees and nothing constrains the rest. It is the project's old
mechanism (a ratio or log at a vanishing amplitude) in the fit loss. Consequence: the T = 3 number is no statement on the class; a T > 1
probe of the class at 8x8 must sample from the fitted state too (energy optimisation, or a mixed-sample loss). T > 1 fits to K closed.
**55b: direction right, size above my range.** K's symmetric part P K lies 2.98(18)e-4 relative BELOW K (predicted 0.3-2e-4; the
remainder sits 4.5 J1 above, more than the 0.5-3 I allowed); identity checked on the same rows. Signs K vs P K differ on 7.8(3.6)e-5 of
K's Born weight (bet 'below 3.3e-4' held). Fitted T = 1 against P K: infidelity 3.4e-3, signs 2.0(6)e-4, energy 3.1(5)e-4 above P K.
So at 8x8: K_var = reference; P K -3.0e-4; fitted T = 1 +1e-4; unfitted pair product +4.1e-3.

**Item 56. Does the symmetric part of K give a better FIXED-NODE energy? [predictions registered here, before any grade is asked]**
Numbers: E_var[K] = -31.9158 (from the T = 1 pair), E_FN[K] = -31.93222, so K's fixed-node gain is 5.1e-4 relative and, with K's
fixed-node energy 2.4e-4 above exact (estimate), K's variational error is 7.5e-4 and its ratio FN error / variational error rho = 0.32.
56a [exact]: E_FN[P K] <= E_var[P K] = E_var[K] - 3.0e-4, which is still 2.1e-4 ABOVE E_FN[K]: no guarantee from the bound.
56b [conj, ratio model]: P K has variational error 4.5e-4; with rho between 0.32 (K's own) and 0.49 (loop states) its fixed-node error
is 1.4-2.2e-4, i.e. E_FN[P K] - E_FN[K] = -(0.2 to 1.0)e-4.
56c [conj, sign model]: the projection changes 7.8e-5 of the signs; the 6x6 pairs (sign weight, FN error) put the largest possible
effect of that many signs at ~2.5e-4, either direction; if they are corrections, a gain up to 2.5e-4.
The two agree on the sign (gain) for different reasons and differ in size by up to 10x. Kill line for 'P K is a better guide': fixed-node
energy of P K not below K's by more than 3 sigma at error 3e-5. Rung 2 first: the same question exactly at 6x6 (stored network with the
simple projection against its full projection, exact fixed-node energies of both; G2 has the variational pair 4.74e-5 / +1.8e-5).
Prediction for 6x6: FN gain / variational gain of the projection between 0.3 and 0.7 [conj, 60%].
Cost note (amp lead): P K is 8 x K per step; a grade at the round-2 error ~67 H100-h-eq, at error 3e-5 about a quarter of that.

### Item 56 RESULT at 6x6 (exact, rung 2) and the 8x8 prediction updated (2026-12-10 21:39) (amp lead, runs/j1j2/symK_6x6/symK_{A,PP,B2,known}.json)
Three stored 6x6 states trained with the simple projection, projected on the full point group with no retraining, exact tables.
Per site above exact, before -> after: network+pair product: variational 8.39e-5 -> 4.74e-5, fixed-node 6.08e-5 -> 3.53e-5; pair product
alone: 1.234e-4 -> 6.30e-5, 8.99e-5 -> 4.77e-5; an early loop copy: 2.38e-4 -> 1.55e-4, 1.82e-4 -> 1.22e-4. Weight in the symmetric
sector 0.99975 / 0.99958 / 0.99942. Fixed-node gain / variational gain = 0.700, 0.698, 0.721 (predicted 0.3-0.7: HELD at its upper edge;
the third is just outside). Signs: the projection changes 4e-6 to 1.4e-5 of the weight and halves the disagreement with the exact ground
state (2.1e-5 -> 1.1e-5, 4.4e-5 -> 2.4e-5, 1.4e-4 -> 9.2e-5): the flips are corrections, as 56c assumed. Known cases pass (projected
ground state unchanged, broken signs +1.1e-3).
Reading [measured at 6x6]: the gain ratio of the projection equals the state's own ratio fixed-node error / variational error (0.72-0.76
here). So the projection moves the state along the same line as everything else at this size.
8x8, updated [conj, 65%]: variational gain 2.98(18)e-4; with the ratio between K's own 0.32 and 6x6's 0.70,
E_FN[P K] - E_FN[K] = -(1.0 to 2.1)e-4 relative. Kill line unchanged (not below K at 3 sigma, error 3e-5). Both rungs recommend the
grade; asked with an in-run stop (3 sigma separation from K or error 3e-5), cap 20 H100-h-eq, under the PI's 'pick a line and proceed'.
Note on fairness: P K costs 8 x K per step; a network TRAINED under the full projection would gain more than projecting afterwards
(the pair product gained 40 x more that way, item 55); that is a training question, queued, not asked.

### Item 57 (2026-12-11 11:33): the PI's two directions, my own derivation BEFORE reading Astra (job cj-f2261279faf7, mechanism question)
**57a. Direction 1, a sampling distribution that resolves the nodes. Form of the problem: importance sampling with an unbounded weight;
solved in rare-event simulation by the defensive mixture (Hesterberg 1995): sampling from q = sum_j a_j q_j bounds every weight
p_j/q by 1/a_j, so all moments exist.** Two different blind sides, each with its own component:
 (i) target side, loop round: target Phi = (1 + alpha(H - E)) psi does not vanish at psi's zeros; on Born samples of psi the weight
     |Phi/psi|^2 = (1 + alpha(E_L - E))^2 is unbounded. Component q2(y) = sum_x |psi(x)|^2 |H_yx| / d_x (draw x from psi^2, hop over one
     bond chosen with probability |H_yx|/d_x, d_x = sum_y |H_yx|). [exact, Cauchy-Schwarz] |(H psi)(y)|^2 <= d_y sum_x |H_yx| |psi(x)|^2
     <= d_y d_max q2(y), so with q = (psi^2 + q2)/2: |Phi|^2/q <= C(alpha, E, N J) everywhere. Cost: one more amplitude per sample to
     draw; q2(y) itself needs psi on y's neighbours, which the target Phi(y) needs anyway. So the target-side repair is free.
 (ii) fit side (what broke T = 3 at 8x8): the fitted psi_T is large where the sampling density is small. No fixed density can police a
     function that is still moving; the component must be psi_T^2 itself. [exact] Two-sided overlap
     F = <psi_T/Phi>_{Phi^2} <Phi/psi_T>_{psi_T^2}: a share p of psi_T's weight sitting where Phi ~ 0 lowers the second factor by p; both
     factors have finite variance (second moments are norms). Known form: Sinibaldi et al. arXiv:2305.14294 (abstract-level recall, to be
     read before use). Cost: a walk on psi_T every fit iteration (measured 0.65 core-s per own sample at 8x8, T = 1).
 Honest limit: this repairs the ESTIMATOR. It does not touch the D1 failure (round 2 in the base-input class), which is a class limit.
**57b. Direction 2, does the fixed-node step bring directions outside the Krylov space?** H_FN[psi] = H without the sign-flip bonds
 sf(x) = {y: psi_x H_xy psi_y > 0}, plus V_sf(x) = sum_{y in sf(x)} H_xy psi_y/psi_x on the diagonal; phi its ground state, rho = phi/psi.
 [exact] H_FN psi = H psi, so the first step is Krylov. Second step: (H_FN - H) H psi = D,
     D(x) = sum_{y in sf(x)} H_xy psi_y (E_L(x) - E_L(y)):   the first direction outside span(psi, H psi, H^2 psi).
 [exact] rho >= 0: every such direction keeps psi's signs. The fixed-node step cannot repair a sign; it moves amplitudes only.
 [exact, checked by finite differences to 6 digits on 4x4, toy13.py] The fixed-node energy depends on amplitudes only through the ratios
 across sign-flip bonds, and its gradient at fixed signs is
     dE_FN/dpsi_z = g(z) = sum_{y in sf(z)} H_zy psi_y (rho_y^2 - rho_z^2),   g.psi = 0.
 [first order in projection time] rho ~ 1 - tau(E_L - E) gives g ~ 2 tau D: the first non-Krylov direction of the fixed-node step is the
 leading term of the fixed-node energy's own gradient. D needs no walkers: psi and E_L on x and on its sign-flip neighbours.
 [toy, 4x4, guide = ground state at J2 = 0.4 used at 0.5, toy15.py; total energies above exact]: fixed-node 6.7e-2; ONE sign-preserving
 step along the natural gradient -g/psi: -4.6e-2; along the walker-free surrogate -D/psi: -1.2e-2 (cosine with the true gradient 0.92
 Born-weighted, 0.36 unweighted); guide replaced by phi itself: -1.5e-2. Lanczos p = 1: 1.27e-2, then one gradient step: -6.6e-3;
 Lanczos p = 2: 1.76e-3, then one gradient step: -1.24e-3 (70% of what was left). A noise-perturbed guide gave cosine 0.09 unweighted
 (toy13). 4x4 is no verdict (signs are nearly trivial there).
 What this says about the PI's reasoning. (1) 'Our loop' in exact form is a product of linear factors in H: with free step sizes it
 spans the same quadratics as Lanczos p = 2 (real roots), so it can beat variational Lanczos in fixed-node energy only by the CHOICE of
 coefficients, never by a new direction. (2) The fixed-node step does carry new directions, but they are amplitude-only: they cannot be
 the reason a sign-repair loop beats Lanczos; they are a separate, additive gain that Lanczos states leave on the table (toy: large).
 (3) So the answer to 'when could the loop outperform Lanczos' is: when each round also takes the amplitude step along g, which a
 polynomial in H does not contain. At equal cost the question is the price of g: it needs rho on x and its sign-flip neighbours.
 Records: exact gradient works at 4x4 (E1, C14: 75-86% of the gap), walker estimates of it fail at 8x8 (C15: signal-to-noise; E2),
 two-hop training closed for cost (C14); one round's rho is ~92% one scalar times a Jacobi factor at oracle sign (PLAN 'Test L', P7).
 New here: the identification g ~ 2 tau D (walker-free, sign-flip neighbours only, ~15 of 34 bonds at 4x4) and the size after Lanczos.
 Predictions registered for the exact 6x6 tables (rung 2, not asked yet): for the stored network and for the pair product after Lanczos
 p = 1, one sign-preserving natural-gradient line step removes >= 30% of the fixed-node error [conj, 55%]; the surrogate D keeps >= 20%
 of that gain [conj, 40%]. Kill line for the direction: < 10% at 6x6 for the stored network.

### Item 58 (2026-12-11 11:46): Astra on the mechanism of the copying failure (docs/theory/astra_copyfail_20261211/ANSWER_mechanism.md, job cj-f2261279faf7) and what I change
**Astra's verdict.** Two separable failures, not one. (A) the next correction is not approximated in the class: with psi_1 = b f,
 E_L[b f] = E_L[b] + C_b[f]/f, C_b[f](x) = sum_y H_xy (b_y/b_x)(f_y - f_x); round 2's target is the base term plus the commutator term
 v_2 = alpha_2 C_b[f]/f, which needs the first correction on the neighbours. (B) finite Born samples leave rare small-amplitude
 directions unconstrained: the population loss var_K(psi_T/K) is a regular amplitude distance, the term that blows up is its sampling
 variance, sum_x psi_T^4/K^2 (fourth moment over the reference probability). (B) is ESTABLISHED for the 8x8 T = 3 fit (Astra rebuilt the
 ratios: one row carries 90% of the fourth moment; 78% of the residual sits at ln|K| more than 8 below the median); (A) is NOT
 established as a class limit for the 8x8 round 2.
**Where Astra breaks what I and the amp lead wrote, and I accept it.**
 1. D1 round 2: 'the class sees one exchange, the target needs two' is a statement about how the target is computed, not a bound on the
    class: the network's inputs include the spins, so no information is missing; what could be missing is finite complexity, a good
    fit (train residual 0.73 against held-out 0.87, four regularisation settings only), or the first copy's own errors fed back through
    E_L[u + delta] - E_L[u] = ((H delta) - E_L[u] delta)/(u + delta). The cause is therefore [conj], not 'structural'. CORRECTION owed
    to the PI: I wrote 'the reason is structural, not a matter of fitting harder'.
 2. 'kept 0.24' is 1 - 0.87^2, a prediction from the residual, not a measured retained gain; the copy was never graded. At 6x6 the
    fixed T = 5 round 3 kept 0.59 by norm and 0.85 by energy, so the norm share is not the energy share.
 3. 55a wording: 'the loss is singular at K's zeros' is wrong as a statement about the loss; right about its estimator. 'Five rows
    carry it all' is too strong: 61% of the residual; without them the infidelity is still 2.5%.
 Agreed: 52a's stationarity (necessary condition only, no convergence claim), withdrawal of the determinant-count law, 55b-56.
**Astra's separator, adopted:** eta_k = (E_FN[copy_k] - E_FN[target_k]) / (E_FN[psi_k] - E_FN[target_k]) per round and size; this is our
 per-round kept share in fixed-node terms (1 - eta_k). Conditional floor: an absolute copy penalty b with contraction kappa of the exact
 rounds gives a resting error b/(1 - kappa) (this is the 'resting energy' of this file, item 1, in Astra's notation).
**Three checks on stored data that decide D1's cause (rung 2), predictions registered now.**
 (a) split the round-2 target into base term and v_2: I expect v_2 to carry > 70% of the target's squared norm and > 80% of the
     residual [conj, 65%]; if the residual sits in the base term instead, the fit is at fault.
 (b) where the residual's weight sits: share of sum w e^2 in the 1% of rows with the smallest |f| or |psi_1|. I expect < 30% [conj, 60%]
     (the failure is not of the rare-row kind); > 60% would make it mechanism (B) and repairable by sampling.
 (c) the first copy's error fed back: correlation of the round-2 residual with the round-1 residual pushed through the formula in 1.
     No number predicted; reported as a share of the residual.
 D1 stays NOT DONE; the wording of its cause changes from 'structural' to 'not established: class, fit or inherited error'.

### Item 58 RESULTS and item 59 (2026-12-11 11:52) (amp lead, runs/j1j2/r8x8_poor/round2/ANALYSIS_D1R2_CAUSE.md; stored data)
(a) The round-2 target is a near-cancellation: base term alpha_2(E_L[b] - E_2) rms 0.101, neighbour term v_2 rms 0.107, their
    correlation -0.977, sum (the target) rms 0.023: a 4.3-fold cancellation. My bet ('v_2 > 70% of the target') has no reading: void.
    The fit is a shrunken copy of the target: residual = -0.55 x target (train), -0.70 x (held-out); 41% / 32% of it outside both parts.
(b) Smallest 1% of |f|: 0.355 / 0.307 of the residual (bet '< 30%': borderline miss on train, pass on held-out). Held-out residual is
    carried by few rows (effective number 20.6; top 5 rows 42%, with LARGE |f| up to 7.2; dropping them gives 0.78 instead of 0.87);
    rows from the broadened sampling rung carry 75-86% on 16% of the weight. (c) not computable from stored rows. (d) one width, one
    seed, four regularisation values. Amp lead's reading, which I share: class, optimisation and inherited error are NOT separated.
**59a. The term this adds [measured ratio; cond on how the class computes].** Under psi_1's sampling,
    rms(target) / rms(base term) = sigma(E_L[psi_1]) / sigma(E_L[b]) = 1/4.3:
 round 2's correction, written in the base's one-exchange quantities, is a small difference of two large terms. Round 1's target is
 exactly linear in those inputs and was still fitted only to 0.106. If the neighbour term is fitted to the same relative accuracy, the
 residual relative to the round-2 target is 4.3 x 0.106 = 0.46 at best [cond: the network builds the target from the base inputs with a
 round-independent relative error]; measured 0.73 (train), 0.78-0.87 (held-out). In round k the factor is sigma(E_L[b])/sigma(E_L[psi_k-1])
 and grows as the state improves. Form: catastrophic cancellation; the textbook remedy is to stop expanding around the old origin
 (re-base), which here means a class that represents the state itself each round (the symmetric pair-product sums of the 6x6 test,
 where no base term appears) or inputs taken from psi_k-1 (which costs what the exact step costs: the 12-04 reach rule).
 This is a statement about conditioning in base coordinates; it is NOT a lower bound for a network that learns the target directly from
 the spins, so D1's cause stays 'not established'. It does say why round 1's success predicted nothing about round 2.
**59b. Prediction registered (not asked): the same round-2 fit with a 4 x wider network and 3 seeds gives held-out residual 0.6-0.8
 [conj, 60%], not below 0.5. Below 0.5 would reopen the grade of D1 round 2 in this class; above 0.8 on all seeds supports 59a.**

### Item 60 (2026-12-11 11:58): Astra on the alternatives (independent draft only; the job hit its usage limit before the final answer) and my decision
Source: docs/theory/astra_copyfail_20261211/INDEPENDENT_alternatives.md (written BEFORE it read item 57; job cj-b9a2a315b283 failed at
the quota, retry owed after 16:27 for the part 'read item 57 and break it').
**Astra's position.** Ranking by expected fixed-node gain per cost, 'a judgment under missing timings': (1) direct variational
optimisation of the same fixed-cost class; (2) the repaired copy; (3) a stored fixed-node projection; (4) direct differentiation of the
fixed-node energy (last, because it needs the pure distribution: C15/E2). Recommended single step: repair the determinant-sum fit with
an envelope h = t^2 + sum_j u_j^2 over target AND the candidate's individual terms ((c - t)^2/h <= T + 1, Cauchy-Schwarz; defensive
importance sampling), tested first on the plain fit to K at T = 3, not on a loop. It keeps the repeated copy as a falsifiable objective;
abandon if coverage is controlled and eta still reaches 1, or the fixed-cost frontier loses to Lanczos and to direct optimisation.
Reminder it gives, which I accept: an exact small-step copy in a smooth class IS natural-gradient energy optimisation of that class
(52a); the copy's novelty can only be finite steps, other minima, or cost.
**On the second direction Astra and I agree independently** (its (i)-(iii) = my 57b): loop inside the Krylov space; fixed-node
directions keep the signs; the same gradient formula (its log-amplitude form equals my g psi). Two exact statements it adds:
 E_FN[sign(g) u] <= E_var[sign(g) u] = E_FN[g] - u^T D u <= E_FN[g]  (the fixed-node state as next guide never raises the energy), and
 Q(a'|a) = u(a)^T F[a'] u(a) >= E_FN[a'] with equality at a' = a, convex in free log-amplitudes (a majorisation: any decrease of Q is a
 certified decrease of the fixed-node energy at fixed signs). Both need the pure distribution u^2; that is why it ranks them last.
 It had not yet seen the walker-free surrogate D of 57b.
**My decision (the PI left the choice to me): the amplitude step at fixed signs first, on exact 6x6 tables (rung 2), then the envelope fit.**
 Why this order. (a) Equal cost: at 8x8 the fitted single symmetric pair product is 3.1e-4 above the symmetrised K at the same 1024
 determinants per amplitude, and a T-term sum costs 8T x K; the repaired fit is a better probe of that class but K fitted cannot beat K,
 so its best outcome is a costlier copy of K. The class's own worth at 8x8 is a direct-optimisation question (Astra's rank 1; queue).
 (b) The amplitude step costs nothing at evaluation time: the guide stays K times a stored positive factor. Storing a positive bounded
 factor does not have failure (B) (no ratio to a vanishing reference) and its target each round is the whole exponent, not a small
 difference of large terms (59a). (c) Paper estimate of the prize [conj]: with the old empirical law 'fixed-node cost of wrong signs
 ~ 0.8 x their Born weight per site' (items near line 684), the stored 6x6 network (signs wrong on 2.1e-5, fixed-node error 6.1e-5
 per site) owes ~1.7e-5 to signs and ~4.4e-5, about 70%, to amplitudes across sign-flip bonds: removable without touching a sign.
 What could break it: (1) the walker-free surrogate D is only the leading term of the true gradient (4x4: 27% of the line gain; a
 noise guide gave cosine 0.09 unweighted); (2) D/psi is unbounded at the guide's zeros, the same place C16's seven storage designs
 died ('non-local near-node structure'); it must be clipped and the clip may cost the gain; (3) the labels need the state on a
 configuration's sign-flip neighbours and theirs (two exchanges, training only): counted ~n_sf x (d + 1) ~ 6500 amplitudes per row at
 8x8, guessed 20-30 core-h per round for 1e4 rows.
 Predictions for exact 6x6 (stored network A and its symmetrised form; in addition to item 57's): the amplitude-only optimum at fixed
 signs (iterating the exact majorisation) removes >= 60% of the fixed-node error [conj, 55%]; the iterated clipped surrogate reaches
 >= 25% [conj, 40%]. Kill line for the direction: optimum < 25%, or iterated surrogate < 10%.

## Item 61 (2026-12-11 16:35): what the best amplitudes at frozen signs are (written before Astra's answer to the same question, and before the 6x6 amplitude-step data)

Setup: signs s fixed, guide psi = s a (a > 0), trial phi = s b (b >= 0), rho = b/a, "sf pair" = (x,y) with psi_x H_xy psi_y > 0.

61a [exact]. Penalty form of the lattice FN Hamiltonian:
  <phi|H_FN[psi]|phi> = <phi|H|phi> + P(a,b),   P(a,b) = sum_{sf pairs} |H_xy| a_x a_y (rho_x - rho_y)^2
                                                       = sum_{sf pairs} |H_xy| (b_x^2 a_y/a_x + b_y^2 a_x/a_y - 2 b_x b_y) >= 0.
  (Proof: the sf hop is removed, -phi_x H_xy phi_y per ordered pair, and added on the diagonal, phi_x^2 H_xy psi_y/psi_x; collect per pair.)
  In the frame s the kept off-diagonal elements are <= 0, so the FN ground state has b >= 0 (Perron-Frobenius) and
  E_FN[s a] = min_{b>=0} { <sb|H|sb> + P(a,b) } / <b|b>.
61b [exact]. Define the sign-constrained optimum E*(s) = min_{b>=0} <sb|H|sb>/<b|b>. Then
  E_var[s a] >= E_FN[s a] >= E*(s) >= E0   for every a,   and   inf_a E_FN[s a] = E*(s),
  reached at a = b* (the minimiser of E*(s)): P(b*,b*) = 0, so E_FN[s b*] <= E_var[s b*] = E*(s).
  So the amplitude-only optimum of the fixed-node energy IS the best variational energy with these signs; at that guide the
  fixed-node projection gains nothing (E_FN = E_var). The FN error splits exactly:
  E_FN[psi] - E0 = (E_FN[psi] - E*(s))  [amplitude part: ratio errors a_y/a_x across sf pairs only]  +  (E*(s) - E0)  [pure sign part].
61c [exact]. Monotone chain (the self-healing iteration; Astra's draft has the same inequality): with phi = FN ground state of psi,
  E_FN[phi] <= E_var[phi] = E_FN[psi] - P(a,b)/<b|b> <= E_FN[psi].  A fixed point has P = 0 and is an eigenvector of H on its support
  (H_FN[psi] psi = H psi), so with inexact signs the optimum sits on the boundary: b*_x = 0 on some configurations
  (KKT: (s H s b*)_x = E* b*_x where b*_x > 0, >= 0 where b*_x = 0). 'Floor(s)' of record P21 (PLAN_pfaffian 'Result s_G floor') is E*(s) [cond:
  the iteration converges to the global constrained minimum, not another KKT point].
61d [exact bound]. Let W = configurations where s differs from the exact sign, eps = sum_{x in W} psi0_x^2, and
  h_W = <P_W psi0|H|P_W psi0>/eps. The trial b = |psi0| off W, 0 on W gives
  E*(s) - E0 <= eps (h_W - E0)/(1 - eps).
  Both eps and h_W are computable from exact tables. At 6x6, network A: eps = 2.1e-5 [cond: the recorded sign error is this
  exact-weight], and h_W - E0 <~ |E0| (diagonal energies lie between about -N/4 and +3N/8), so E*(s) - E0 <~ 2e-5 |E0|,
  against A's FN error 6.075e-5/site = 1.2e-4 |E0|: the amplitude part is >= ~80% of A's fixed-node error.
61e. What this does to item 60.
  - CORRECTION: the 60% bet of item 60 was already answered by a record I did not use: P21 (11-02, 6x6, pair-product guide):
    amplitude >= 81% of the guide's error (91% extrapolated); exact signs gain 5%. Part (1) of my 6x6 ask repeats it for network A.
    Prediction for A and PA, revised before data: amplitude part >= 80% (61d).
  - Part (4) (two-body positive factor): record P7 already says one round's correction is 92% a scalar times the local-energy
    (Jacobi) factor, and a two-body form leaves residual 0.973; record AR2: local additive add-ons explain 8-13% at 8x8.
    Prediction revised before data: two-body R^2 < 0.1.
  - The target of the amplitude step is the variational optimum at frozen signs, so every fixed-node amplitude direction is also a
    plain variational direction: the FN gradient points at the same optimum as energy minimisation of a positive factor on top of
    the guide. What the projection gives is not a new direction but a discount: it supplies part of the amplitude repair by walkers
    without storing it (E_var - E_FN), and what is left (E_FN - E*(s)) needs STORED amplitude ratios across sf pairs. Storing them is
    the copy problem again (C16, AR2, D1 round 2). So item 60's route does not avoid the storage wall; it only removes the sign
    part of it (the factor is positive, so failure (B) and the 59a cancellation do not arise).
  - Answer to the PI's second direction, sharpened: the loop with free steps lies in the Krylov space (57b); the fixed-node
    correction adds amplitude-only directions; their total possible gain is E_FN - E*(s) (>= 80% of the FN error at 6x6), and none
    of it is beyond what variational optimisation of amplitudes at these signs could reach. The loop can beat Lanczos at equal
    cost only if these amplitude ratios can be stored more cheaply than a Lanczos step evaluates them (a Lanczos step costs one
    local energy per configuration).
61f. Toy identity check (4x4, guide = ground state at J2 0.4 used at J2 0.5; numpy only), predictions before the run:
  (i) the self-healing iteration and a bound-constrained minimisation of <sb|H|sb>/<b|b> give the same E*(s) to solver accuracy;
  (ii) E*(s) - E0 <= eps (h_W - E0)/(1-eps); (iii) E_FN along the iteration is monotone and equals E_var[previous phi] - (penalty) exactly.

## Item 62 (2026-12-11 16:50): Astra's second answer (docs/theory/astra_copyfail_20261211/ANSWER_alternatives.md, job cj-41e5380dc41c) against items 57, 59a, 60, 61

Agreements reached independently (Astra had not seen item 61; I had not seen its answer):
- 61b = its eq. (3): inf_a E_FN[s a] = E_s, the sign-constrained (cone-constrained Rayleigh quotient, 'Pareto eigenvalue') optimum. [exact, two derivations]
- 61d = its eq. (7). It adds the two-sided bound  Delta eps <= E_s - E0 <= (E_max - E0) eps  (its eq. 6), E_max = 3N/4.
- 57b: D formula and the exact gradient g correct (its eqs. 11, 12; finite-difference check to 8 digits); loop inside the Krylov space.
Corrections to my items, accepted:
- 61d number: my '>= ~80% for A' used h_W - E0 <~ |E0|, an estimate, not a bound. Guaranteed from stored numbers alone (h_W <= 27):
  amplitude part >= 57% for A, >= 61% for symmetrised A. >= 60% for A needs h_W < 23.81 (to be measured; my 0.80 prediction stands as a bet, [conj 60%]).
  The '>= 81%' of record P21 is for the pair-product guide of 11-02, not for A.
- 61c: the self-consistent iteration is monotone but need not reach the global optimum (its 3-state counterexample: a unique interior
  fixed point that is not the minimum; interior fixed points can be excited eigenstates). So an iterated floor is 'achieved relaxation',
  an upper bound on E_s. My [cond] stands, now with a counterexample. Item 60's kill line 'optimum < 25%' cannot fire for the true optimum.
- 57b 'g ~ 2 tau D to first order': WRONG as an approximation of the true gradient. 2 tau D is the gradient formula evaluated on the
  short-time state, not on the FN ground state; on 4x4 the relative error of 2 tau D against g stays ~1 as tau -> 0, and a 4-state example
  has cos(g, D) = -0.44 (the D step raises E_FN). D is a surrogate with no descent guarantee; test A(t) = sum_x psi_x g_x t_x > 0 on the
  exact 6x6 tables for the clipped direction (its eq. 9). The 4x4 physical toy stays favourable (cos 0.92).
- 59a '0.46 at best': not a bound. The factor 4.3 is a conditioning number (upper sensitivity), not a lower limit on the residual; equal
  relative errors on both parts give 0.106. 59a stands as a warning about base coordinates only. 59b is a hypothesis, not a consequence.
- 60(b): positivity alone does not remove failure (B); a uniform bound |f| <= M does, at the price of a density ratio up to e^{4M}
  and of excluding the near-zero amplitudes the optimum needs (bias instead of variance).
Astra's ranking after reading: next scientific step = the exact-table amplitude-direction test (it moved to item 60's order because the
6x6 prize is guaranteed and the determinant sum is costly to evaluate). Production ranking at equal work (its judgment): 1 direct
energy optimisation in the fixed-cost class, 2 stored positive factor, 3 repaired determinant fit, 4 full FN projection-and-copy.
Lanczos p=1,2 from the same guide is the mandatory competing frontier; an amplitude factor applied after Lanczos is credited to that
combined route. A fixed-sign route stops at E_s and cannot replace sign improvement.
Both views, where they differ: I rate the stored positive factor lower than Astra does, because records P7/AR2/C16 say the correction is a
function of the local energy and not a short-range factor (61e); Astra notes P7 is one oracle-sign case, not a theorem. The 6x6 exact
numbers (A(t), one-step and iterated gain of the clipped surrogate, two-body R^2) decide between us.
DECISION (mine): unchanged order. Exact 6x6 amplitude-direction test first (in flight); if the clipped surrogate has A(t) > 0 and keeps
>= 10% iterated, the next question is which fixed-cost positive class stores it; if not, Astra's rank 1 (direct energy optimisation of the
fixed-cost class, Queue) is next, with Lanczos from the same guide as the bar.

61f RESULT (2026-12-11 17:00; docs/theory/item57_toy/toy16.py, toy16.out; 4x4, guide = ground state at J2 0.4 used at J2 0.5; total energies above E0):
  E_var 9.06e-2, E_FN 6.67e-2, E*(s) 9.840369e-3 (bound-constrained minimisation, three starts agree to 7 digits; 2624 of 12870
  amplitudes vanish at the optimum). (i) the self-healing iteration is monotone and heads to the same value but slowly
  (6.67e-2, 5.20e-2, 4.31e-2, 3.69e-2, ... 1.095e-2 at step 20; run stopped by its time limit before convergence, so equality is
  NOT verified to solver accuracy, only 'iteration >= constrained minimum, still falling'). (ii) bound: eps 2.41e-3, h_W - E0 5.45,
  bound 1.319e-2 >= 9.84e-3 HOLDS. (iii) E_FN[k+1] <= E_var[phi_k] <= E_FN[k] holds at every step printed.
  Amplitude part of this guide's FN error: 85%. Use the constrained minimisation, not the iteration, to get E*(s) (the iteration
  needs tens of solves; same slow contraction as record S96).

## Item 63 (2026-12-12 00:56): exact 6x6 amplitude-step result against items 57, 60, 61 (amp lead, runs/j1j2/ampstep_6x6/ANALYSIS.md, star_{A,PA}.json; code 9e3a176)

Numbers (E_FN per site above exact, 1e-6): A 60.75 -> E*(s) 5.96; symmetrised A 35.25 -> 3.14; pair product by iteration 89.88 -> 12.57.
| registered | predicted | measured | verdict |
| amplitude part of the FN error (61e) | >= 0.80 (bet); >= 0.57 / 0.61 guaranteed | 0.902 (A), 0.911 (PA) | PASS |
| one line step along the true gradient g (60) | >= 30% [conj 55%] | 43% / 55% (A), 40% / 53% (PA), clip 3 / 8 | PASS |
| walker-free surrogate D keeps >= 20% of that (60) [conj 40%] | >= ~9% of the FN error | 0.12-0.26% of the FN error; cos(g, D) 0.17 / 0.26 clipped, 0.006 / 0.025 unclipped | FAIL; kill line (< 10%) fires |
| two-body positive factor R^2 (61e) | < 0.1 | 0.0016 / 0.0048 | as predicted |
| bound 61d | must hold | 7.09 / 3.76 vs E* 5.96 / 3.14 (E* = 0.84 of the bound) | HOLDS |
| 61b on 4x4: constrained minimum = converged iteration | equal | equal to 1e-10 (1400 steps) | PASS (closes 61f (i)) |
New facts: the optimal amplitudes vanish on 14% / 11% of configurations whose exact weight equals eps to 0.3%: the sign-constrained
optimum is, to 16%, 'the exact state with its wrong-sign configurations removed'. So for these guides the pure sign part of the FN
error is 6e-6 / 3e-6 per site (a tenth), and nine tenths is distance of the stored amplitudes from the exact ones.
Diagnosis of the surrogate's failure (before the verdict), as an equation [exact]: with r = (E_L - E_FN) psi,
  psi - c phi = (H_FN - E_FN)^+ r   (pseudo-inverse off phi),  so  rho - const = -[(H_FN - E_FN)^+ r]/(c psi),
while D is what the same formula gives with the resolvent replaced by tau times the identity (Astra's eq. 14). The two directions agree
only if r sits on a narrow band of FN excitations. [conj 70%] On 4x4 with a neighbouring-coupling guide r is one smooth physical mode
(cos 0.92); for a trained network r is the network's rough residual spread over many excitations, and 1/(E_n - E_FN) reweights it
(cos 0.17-0.26). The term that fails is the resolvent; supplying it is the projection itself (walkers), not a cheaper rule.
VERDICT: the walker-free surrogate D is CLOSED (kill line fired, mechanism named, Astra's counterexample of item 62 predicted it could).
The amplitude prize is real (90%) and half of it is one step along the true gradient, but the true gradient needs the converged
fixed-node state per configuration (pure estimator: records C14 137x, C15 noise; density-ratio learning from walkers: record B35 partial)
and the correction is not a two-body factor. So item 60's route is closed as a cheap route; it stands as a statement of where the error is.
What follows on paper: (a) at 6x6 the signs of our networks are already good enough for a tenth of the present FN error, so the loop's
sign improvement is not what limits us here; amplitudes are. (b) The symmetrisation result (FN gain 0.70 x variational gain) is the same
fact seen from the other side: any amplitude improvement at nearly fixed signs feeds the FN energy. (c) The open question becomes the
ordinary one: which fixed-cost class holds better amplitudes, trained by plain energy minimisation (Astra's rank 1), with Lanczos from the
same guide as the bar. [conj] 8x8: if K's sign part is also ~a tenth, K's FN error could fall from 2.4e-4 to ~2-3e-5 relative by amplitudes alone;
eps is not measurable at 8x8, so this is a bet, not a bound.

## Item 64 (2026-12-13 03:58): 8x8 fixed-node grade of symmetrised K against item 56, and the term that failed

RESULT (amp lead; runs/j1j2/symK_8x8/prod/gate_output.txt, QUOTABLE): E_FN[PK] - E_FN[K] = -4.23(1.21)e-5 relative (3.5 sigma below K).
Registered (item 56): -(1.0 to 2.1)e-4 [conj 65%]; kill: not below K at 3 sigma. Kill did NOT fire; the prediction MISSED, 2.4-5x too large.
FN gain / variational gain = 0.14 against 0.70 on the three exact 6x6 cases. Sixth miss in the direction 'too optimistic'.
Diagnosis on paper, before any verdict on the 0.70 rule:
64a [exact]. The graded 8x8 guide is not K but G = L K, L = 1 + alpha (H - E) (one Lanczos step, alpha and E from the bare network), and PK was
  graded as L PK. L commutes with the projection P, so with K = A + R (A = PK, weight w; R non-symmetric, weight 1-w = 2.12e-3):
  P G = L A, and item 55b's identity holds for the guides:  E_var[G] - E_var[LA] = (1 - w') (E[LR] - E[LA]),
  (1 - w')/(1 - w) = <L^2>_R / <L^2>_K =: f,   <L^2>_R = (1 + alpha Delta_R)^2 + alpha^2 sigma_R^2,   Delta_R = E_R - E = 4.5(4) (item 55 result),
  sigma_R^2 = energy variance inside R, <L^2>_K = (1 + alpha(E_K - E))^2 + alpha^2 sigma_K^2 ~ 1.
64b [conj 65%]. The Lanczos step is tuned to the mean excitation energy of K's own error, 1/|alpha| ~ sigma_K^2/(E_var - E0), a few J, i.e. the
  same scale as Delta_R. Then (1 + alpha Delta_R)^2 << 1 and the step already removes most of the non-symmetric weight; what symmetrisation can
  still gain is f times the bare gain. Term that failed in item 56: I applied a ratio measured on bare networks to a guide whose Lanczos step
  acts on the same component. If the 0.70 rule holds for the guides, the measured 0.14 requires f' = 0.14/0.70 = 0.20 (f times the ratio of
  energy gaps (E[LR]-E[LA])/(E_R-E_A), which needs third moments and is not asked).
64c. Rung 2 (existing rows only): f = <[(1-a) + alpha(e_K - e_A a - E(1-a))]^2>_K / ((1-w) <[1 + alpha(e_K - E)]^2>_K), a = PK/K, e_K, e_A the
  local energies of K and PK on K's samples, alpha and E the guide's. PREDICTION, written before the number: f = 0.10-0.35 [conj 65%].
  If f > 0.6 the mechanism 64b is wrong and the miss sits in the 0.70 rule itself (size or guide quality), named as 'not understood'.
Consequence either way [measured]: at 8x8, symmetrising K buys 4e-5 relative in fixed-node energy (about a sixth of K's estimated FN error)
for 8x the evaluations. Queue item 'train K under the full projection' loses most of its expected FN gain when the guide carries a Lanczos step.

64d (2026-12-13 04:00). Rung 2 returned 'not computable from stored rows' (rows hold a = PK/K and e_K, not e_A). It did return the guide's constants:
  alpha = -0.17543, E = -31.91514 (r8x8_Kbase), so 1/|alpha| = 5.70 against Delta_R = 4.5(4): the conjectured coincidence of scales (64b) is
  MEASURED. Mean piece (1 + alpha Delta_R)^2 = 0.045 (0.020-0.079 over Delta_R's error). So f = 0.045 + 0.0308 sigma_R^2, and my range
  f = 0.10-0.35 is the statement sigma_R^2 = 1.8-10 (sigma_R 1.3-3.2 in total-energy units). Paper bound on sigma_R^2 from stored numbers:
  (1-w)(sigma_R^2 + (E_R-E_K)^2) <= sigma_K^2, i.e. sigma_R^2 <= sigma_K^2/(1-w) - Delta_R^2; with sigma_K^2 ~ 0.14 (estimate from
  (E_var - E0)/|alpha|) this gives sigma_R^2 <~ 46, f <~ 1.5: no use. So the spread of R in energy is the one open quantity, and it needs
  e_A (PK at the neighbours of each row): a new evaluation, small. Known cases held on the stored rows: <a>_K reproduces 1-w = 2.118e-3;
  <(1-a)^2>_K = 1.947e-3 agrees within w's error.
  DECISION: ask for that pass with a cap (2 H100-h-eq), because without it the miss of item 56 stays 'not understood' and the Queue item
  'train K under the full projection' cannot be valued. Prediction and kill line are those of 64c (earlier turn), unchanged.

64e (2026-12-13 04:43) RESULT 'LANCZOS F 8x8' (amp lead; 16000 of the stored 64000 rows, 64 chains, bootstrap by chain; full line in delta_today):
  f = 0.117(14) (registered 0.10-0.35: PASS, at the lower edge). Pieces: (1 + alpha Delta_R)^2 = 0.0227(73) (paper 0.045, range 0.020-0.079),
  alpha^2 sigma_R^2 = 0.0949(143), sigma_R^2 = 3.08(43), Delta_R = 4.84(12) (item 55: 4.5(4)). Broken arms: alpha = 0 gives 1, alpha flipped 3.50,
  e_A -> e_K 0.99. Caveat: f was 0.088(12) at 4000 rows (drift ~1.6 sigma, heavy rows).
  Reading: the Lanczos step in the graded guide removes 88% of the weight of the non-symmetric part; what is left is set by the energy spread of
  that part, not its mean. Mechanism 64b CONFIRMED. Then the 0.70 rule predicts 0.70 x f x 2.98e-4 = 2.4e-5 times the gap ratio
  (E[LR]-E[LA])/(E_R-E_A); measured 4.23(1.21)e-5, i.e. gap ratio 1.7(5) if the rule holds, or the rule at 1.2(4) if the gap ratio is 1.
  Consistent within 1.5 sigma; the gap ratio needs third moments and is NOT measured, so 'the 0.70 rule holds for guides' is not established,
  only 'not contradicted'. The miss of item 56 is understood: its failed term was the missing factor f.
  Lesson for predictions here: a rule measured on bare networks must be re-derived for the graded guide (bare state times a Lanczos step).

## Item 65 (2026-12-14 11:35): PREDICTION AND STOP LINES for the 8x8 proof of concept (whole-state signed refit), written before the ask
PI 2026-12-14: "okay write the prediction and the stop line first then send to amp-lead". Decision context: PLAN 'LEAD'S DECISION' of today; docs/roadmap/ROADMAP.md v2.

TEST 'WHOLE-STATE LOOP 8x8'. Start: the pure symmetric pair product of runs/j1j2/pp8_pure (bad in sign and amplitude: fixed node 3.20(5)e-3
relative above K, sign disagreement with K 2.9e-3). Each round k: target t_k = (1 + alpha_k (H - E_k)) psi_(k-1), signed, alpha_k and E_k the
variational Lanczos constants of psi_(k-1); store: refit ALL parameters of ONE fully symmetric pair product (1024 images, fixed cost 8 x K) to t_k,
warm-started from psi_(k-1); sign and amplitude in the one state; no separate sign step. Grade: fixed node on the bare stored state each round.
Criterion (PI's D1, unchanged): consecutive stored rounds each lowering the graded energy by > 3 sigma.

Inputs (all measured, relative to K unless said): exact round 1 from this start: FN 3.20e-3 -> 5.85(19)e-4, variational 4.67e-3 -> 9.7(1.1)e-4
(PLAN 12-08 22:17); exact loop round 2: FN 1.80(16)e-4 (not quotable) (PLAN 12-09 22:29); one symmetric pair product fitted to K: variational
0.6-1.6e-4 above K, and against symmetrised K infidelity 3.4e-3 with energy 3.1e-4 above it (item 55 results); |alpha| ~ 0.18 (K's; item 64d).
Derivation.
 (a) Size of the change a round asks for: infidelity between psi and its step, D_k = alpha^2 sigma_k^2/(1 + alpha^2 sigma_k^2), with
     sigma_k^2 ~ (E_var,k - E0)/|alpha| [cond: one dominant excitation scale 1/|alpha| ~ 5.7]. Round 1: E_var - E0 ~ 4.9e-3 x 31.9 = 0.156, sigma^2 ~ 0.89,
     D_1 ~ 2.7e-2. Round 2 (from ~9.7e-4 + 2.4e-4 above exact): 0.039, sigma^2 ~ 0.22, D_2 ~ 6.8e-3. Round 3 (~5e-4 above exact): D_3 ~ 3e-3.
 (b) Energy cost of a fit residual of infidelity I: measured conversion from the T=1 fit to symmetrised K: 3.1e-4 / 3.4e-3 = 0.091 relative energy per
     unit infidelity (residual's mean excitation ~2.9 J) [cond: same kind of residual for a step target].
 (c) What the class can reach: I_fit for a target of this family [conj]: 1e-3 to 4e-3 (the fit to symmetrised K, a harder non-pair-product target,
     reached 3.4e-3; a step target is a sum of 1 + 4N exchanged pair products, record AR3, closer to the class).
 (d) Kept share of a round's variational gain: q_k ~ 1 - 0.091 I_k / G_k, G_k the exact round's variational gain: G_1 = 3.7e-3, G_2 ~ 5e-4 [conj from
     the FN gain 4.0e-4 and the 6x6 FN/variational ratio], G_3 ~ 2e-4 [conj]. So q_1 = 0.90-0.98; q_2 = 0.3-0.8; q_3 = <0 to 0.5.
     Rest level: the class's own best, 1-4e-4 above K variationally (b,c): the loop should stall in round 3.
PREDICTIONS (registered):
 P1 held-out infidelity of the round-1 fit: 1e-3 to 4e-3 [conj 70%].
 P2 fixed node after stored round 1: 5.9e-4 to 9.8e-4 above K (kept share of the exact FN gain 0.85-1.0) [conj 75%]; gain over the start > 3 sigma [90%].
 P3 fixed node gain of stored round 2 over stored round 1: 1.5e-4 to 3.5e-4 (kept 0.4-0.8 of the exact step from its own start); > 3 sigma [65%].
 P4 stored round 3: gain < 1e-4, > 3 sigma [30%]. The stall in round 3 at the one-term class's own best is the predicted floor.
 P5 sign disagreement with K falls each gaining round (round 1 exact: 2.9e-3 -> 4.0e-4); stored round 1: below 1e-3 [conj 70%].
STOP LINES:
 S1 before any grade: held-out infidelity of the round-1 fit > 1e-2, or effective sample size of the held-out estimate < 2% of the rows: STOP, no grade,
    report train vs held-out and where the residual sits (the failure of the 3-term fit to K).
 S2 stored round 1 keeps < 0.5 of the exact FN gain (FN above 1.9e-3 relative above K): STOP. The class cannot hold even the largest round at 8x8.
 S3 stored round 2 not below stored round 1 by 3 sigma at error 2e-5 relative: STOP, no round 3. Proof of concept NOT shown in this class; the
    account gets the fit infidelity, D_2 and the conversion (b) measured, and the term (a)-(d) that missed.
 Round 3 runs only if S3 does not fire. Total above 50 H100-h-eq: back to the FN-lead before spending more.
Terms that would be wrong on a miss: P1/S1 -> (c) or the sampling of the fit; P2 -> (b); P3 -> (a) for D_2 or (c) staying at I ~ D_2.
Records this could collide with, and why it differs: S1_PP and P33 (8x8, one added pair product on a frozen TRAINED base, simple projection: barely
learned / 0.145) and S156; here the start is bad, all parameters move, and the projection is the full one, under which the one-term fit to K gained
3.9e-3 (item 54c results). C12 (zero gradient at the trained optimum) does not apply to this start. 6x6 counterpart: fixed five-term sum kept 1.00, 0.99, 0.85.

65b (2026-12-14 11:40) BLIND REVIEW of item 65 (docs/theory/REVIEW_item65_2026-12-14.md; reviewer derived its own prediction first) and REVISED PREDICTIONS,
registered before any result of the test (only the staging line exists in delta_today).
Accepted, with my own re-derivation:
 - Step size from the measured gain alone [exact at the optimal alpha]: the optimal Lanczos step obeys G = |alpha| sigma^2 (stationarity of
   (2 alpha sigma^2 + alpha^2 mu_3)/(1 + alpha^2 sigma^2) gives E_t - E = alpha sigma^2), so D = alpha^2 sigma^2/(1+alpha^2 sigma^2) = |alpha| G/(1 + |alpha| G).
   My step (a) was wrong twice: it used E_var - E0 (with the fixed-node offset where the variational one belongs) in place of the round's gain G.
   Round 1: G_1 = 3.7e-3 x 31.9 = 0.118, D_1 ~ 0.020 (at |alpha| 0.175; the start's own alpha is to be reported).
 - Kept share to first order: q_k = 1 - I_k/D_k (the lost part of the step loses its share of the gain), i.e. the energy cost of a fit residual on
   a STEP target is I/|alpha| = 0.179 relative per unit infidelity, about twice my 0.091, which was calibrated on a fit to a near-eigenstate
   where the first-order cross term is absent. Equivalent statement (project CLAUDE point 1): q_k is the share of (E_loc - E) psi that the class's
   own parameter directions hold.
 - My G_2 was inconsistent between (a) and (d) (factor 2.4); honest range G_2 = 5e-4 to 1.2e-3, D_2 = 2.8e-3 to 6.7e-3.
 - P2, P3 quoted variational shares as fixed-node shares without evidence that a residual costs both in the same ratio.
 - S3 must be read on the error of the DIFFERENCE.
REVISED PREDICTIONS (replace P2-P4; P1, P5 stand):
 P1' held-out I_1 = 1e-3 to 4e-3, and I_1/D_1 = 0.05-0.2.
 P2' stored round 1 keeps 0.75-0.95 of the exact gain (variational; fixed node conditional on the same ratio) [conj 70%]; > 3 sigma gain [90%].
 P3' stored round 2: fixed-node gain 0.3e-4 to 2.5e-4; > 3 sigma [50%, was 65%].
 P4' stored round 3 gains > 3 sigma [25%].
 NEW, cheap, before any round-2 fit: T1 = 1 - I_1/D_1 must predict the kept share of round 1 within 0.1; T2 = R^2 of (E_loc - E) regressed on the
 stored state's log-derivatives (Born-weighted, held-out rows) predicts q_2; T2 < 0.3 predicts a stall at round 2. A short variational energy of
 the stored round-1 state decides between the conversions 0.091 and 0.179.
STOP LINES: S1, S2 unchanged. S3 clarified: stored round 2 not below stored round 1 by 3 sigma when the error of the DIFFERENCE reaches 2e-5 relative.
Not claimed by a pass: that the loop goes below what direct energy optimisation of the same one-term class reaches (its fixed-node energy is
not graded; Queue). A pass shows convergence with storage from a bad start, which is what the 8x8 proof of concept is for.

65c (2026-12-14 11:59) FIXED-NODE FACTOR PUT BACK (PI 2026-12-14: "this is why we had the multiplcaiton of the fixed node factor"). Item 65's target dropped the
e^(c f_J) factor of 'THE LOOP AS IT STANDS' step 1 without a recorded reason (my omission). Target of the main arm becomes
t_k = (1 + alpha_k (E_L - E_k)) e^(c f_J[psi_(k-1)]) psi_(k-1), f_J = one Jacobi sweep of the FN equation at the current signs (fixed family, bounded on
rows without kept bonds, record A40/A41), sign from the Lanczos bracket. Same one-hop inputs as E_L.
Prediction, registered before any result [conj, from 6x6 P8 only: from one copy, Lanczos factor alone 8.68, Jacobi factor alone 8.03, one exact FN round
13.1 (1e-6/site)]: the exact round-1 target with the factor has FN energy below the Lanczos-only target's 5.85e-4 by 0 to 1e-4 relative [60%]; not
above it by more than its error [80%]. Kept shares P2', P3' unchanged. Term that is wrong on a miss: the 6x6 overlap of the two factors does not carry
to a start this far from the FN fixed point (f_J large, c ~ 1.3 overshoots). The Lanczos-only target of round 1 (already graded exactly) is the control.

65d (2026-12-14 12:03) HOW THE LANCZOS FACTOR AND THE FIXED-NODE FACTOR RELATE (PI's question; corrects my loose 'the same projection' of today).
 [exact] (H_FN[psi] psi)(x) = (H psi)(x): the sign-flip potential is built to make this hold, so the first power step of either Hamiltonian on the
   guide is the same vector; they differ from the second step on (H_FN keeps the signs, H does not).
 [exact] With K(x) = sum_kept |H_xz| A(z)/A(x) and E_L = H_xx + V_sf - K: e^(f_J) = K/(K + E_L - E_FN) = 1/(1 + (E_L - E_FN)/K) (PLAN_pfaffian l.385).
 [first order] e^(c f_J) ~ 1 - (c/K(x))(E_L - E_FN); Lanczos factor = 1 - |alpha|(E_L - E). Product ~ 1 - (|alpha| + c/K(x))(E_L - E): ONE correction along
   the local energy with a global plus a configuration-dependent (Jacobi-preconditioned) step. Consequences: (i) the gains do not add (6x6 P8: alone
   8.68 and 8.03 from 20.9, 1e-6/site); (ii) alpha at its stand-alone optimum plus c ~ 1.3 overshoots: (alpha, c) must be chosen JOINTLY;
   (iii) what the factor adds beyond a retuned step is the 1/K(x) weighting and its positivity (it never flips a sign; the Lanczos bracket does).
   Prediction 65c (0 to 1e-4 below the Lanczos-only target) stands for the JOINT optimum; at alpha_Lanczos with c = 1.3 I expect it to be WORSE than
   Lanczos-only if c/K is comparable to |alpha| on the bulk rows [conj 60%].

65e (2026-12-14 12:11) WEIGHT DYNAMICS OF THE STORED LOOP (PI's idea of today: "work out on paper the weight dynamics in this loop ... under a given sign how the
weights change"). View given to the PI before any work; nothing run.
 Setting: whole-state refit of t = w(x) psi_theta, w = (1 - |alpha|(E_L - E)) e^(c f_J), by maximal overlap. O_k = d ln psi/d theta_k, centred; S = <O* O>.
 [exact] Resting point: theta is a fixed point of 'apply, refit' iff <O_k* w>_(|psi|^2) = 0 for all k (the overlap gradient is linear in the target).
   c = 0: <O_k*(E_L - E)> = 0, the variational stationary point of the class (= C12, = training's endpoint). c > 0: a DIFFERENT point,
   <O_k* (1 - |alpha|(E_L - E)) e^(c f_J)> = 0; to first order <O_k* (|alpha| + c/K)(E_L - E)> = 0. CORRECTS my statement of today 'in a fixed form the
   loop ends where training of that form ends': shown only for the Lanczos-only round.
 [first order] One round: d theta = S^-1 <O* (w - <w>)>; kept share of the step by norm q = F^dag S^-1 F / <|w - <w>|^2>, F = <O*(w - <w>)> (for c = 0
   this is the SR/imaginary-time TDVP step and q is also the energy share; = the reviewer's 1 - I/D).
 [exact] Chamber changes: psi_theta is one signed smooth function, so the weights do not jump; a configuration changes chamber when psi_theta(x)
   crosses zero, where the kept set and V_sf change, so the FORCE has a kink of the size of that configuration's weight.
 OPEN on paper (the next equation): is the c > 0 resting point lower in FIXED-NODE energy than the variational stationary point? Decided by the sign
   of g . S^-1 F_c at the variational optimum, g = true FN-energy gradient (item 63). Existing-data rung: 6x6 exact tables.
 Records this rests on / must agree with: P16 (one pair product's tangent space holds 0-4% of a round's residual at a fitted 6x6 point), P22 (two: 0.49),
   S16 (RBM head 2-3%), E1 (exact FN force + SR works at 4x4), PLAN l.490 region (8x8 step-1000 start: ~0 share).

## Item 66 (2026-12-14 12:26): DOES THE STORED LOOP FOLLOW AN OPTIMISATION PRINCIPLE, AND WHERE DOES IT REST? (PI task T1/T2 of 12-14; paper rung; review pending)
Literature and records first: Kairon & Clark arXiv:2609.16308 (read 11-27, notes at 'Reading: Kairon & Clark' above): exact map T(psi) = ground state of
H_FN[psi]; E_(k+1) <= E_FN,k <= E_k; fixed points = eigenstates of H on the surviving support; they leave sampled, approximate and STORED versions open.
Caffarel et al. arXiv:2609.01301 (wiki): the L2-projected version has an attractive WRONG fixed point and the FN energy RISES. Ours: B11/B15 (10-03/06:
'by majorisation = fixed-sign VMC step'; FN surrogate has no edge over VMC at 4x4), C13 (4x4 restricted classes: refit to the FN state raises E_FN every
round), C12 (identity at the VMC optimum), E1/C15 (exact E_FN force works at 4x4; walker force fails at 8x8), P29/P30 (8x8 trained start: refit to the
Jacobi target lowers the BARE FN energy 6.5 sigma, attributed to the target), S169 (surrogate D fails).
Notation: psi = s a (a > 0 amplitudes), H_FN[psi] = D - N in the sign frame (N >= 0 kept bonds, D = H_xx + V_sf), K(x) = (N a)(x)/a(x),
d(x) = D(x) - E', E_L = D - K, slack g = E_var - E_FN >= 0, O_k = d ln psi/d theta_k (centred), <.> over |psi|^2.
66a [exact] MAJORISER. F_psi(phi) = <phi|H_FN[psi]|phi>/<phi|phi> >= E_var[phi] for every phi, with equality AND equal gradient at phi = psi (item 61
  penalty form: the excess is sum_sf |H_xy| a_x a_y (rho_x - rho_y)^2, second order around rho = 1). The exact loop 'minimise F_psi fully' is
  majorise-minimise on E_var: this is Kairon-Clark's monotonicity. Principle of the UNSTORED loop: descent of the variational energy.
66b [exact] THE FIXED-NODE (JACOBI) FACTOR IS A PRECONDITIONED GRADIENT STEP. a' = a e^f = (D - E')^-1 N a = a - (1/2)(D - E')^-1 grad L(a),
  L(a) = <a|H_FN[psi] - E'|a> (H_FN frozen at the current guide). At a = current guide, L = g <a|a> (the slack). First order:
  c f(x) = -c (E_L(x) - E)/K(x) - c g/K(x): energy descent preconditioned by 1/K(x), PLUS a drift that removes weight from rows with few sign-keeping
  bonds, in proportion to the slack. The drift is not a gradient of E_var; it is the part that moves the guide toward the FN state (support collapse).
66c [exact] TANGENCY: WHERE A CONSISTENT STORED LOOP RESTS. Restrict to a class psi_theta. (i) Lanczos-only, fidelity refit: d theta = -(tau/2) S^-1 grad E:
  natural-gradient training; rests at grad_theta E_var = 0. (ii) 'Minimise F_psi inside the class' (restricted majorise-minimise): monotone in E_var and,
  by the equal gradients of 66a, also rests at grad_theta E_var = 0. (iii) The design (fidelity refit of w = Lanczos x Jacobi) rests at
  <O_k w> = 0, to first order |alpha| F_1 + c F_K + c g <O_k/K> = 0 with F_1 = <O(E_L - E)>, F_K = <O (E_L - E)/K>: NOT a stationary point of E_var
  and not the gradient of any functional I can identify (metric of the step, 1/K, differs from the metric of the fit, |psi|^2): no monotone quantity,
  so Caffarel's failure mode is possible in principle. (iv) Fitting with weights K|psi|^2 instead would turn the first term into S_K^-1 grad E (descent,
  same resting point as training) and leave only the drift.
  Consequence: a stored loop can end anywhere other than training's endpoint ONLY through the drift term / the metric mismatch, i.e. only through the
  fixed-node factor. This corrects 65e's wording ('a different point') by saying which term moves it.
66d [exact] CERTIFICATE. If the stored state has E_var[stored] <= E_FN[previous guide], then E_FN[stored] <= E_var[stored] <= E_FN[previous]: the
  fixed-node energy has provably dropped, from a VMC number alone. At the class's variational optimum theta* the certificate can never hold
  (E_var >= E_var(theta*) >= E_FN(theta*)): beyond training's endpoint nothing is guaranteed by majorisation.
66e [exact formula, open size] BEYOND TRAINING'S ENDPOINT the only lever is grad_theta E_FN != 0 at theta*. Hellmann-Feynman in function space:
  dE_FN/d ln a(z) = sum_(x: sf bond to z) |H_xz| a_x a_z (rho_x^2 - rho_z^2)/<phi|phi>, rho = phi_FN/a: it lives on sign-violating bonds and asks to
  equalise rho across them. The best state of the class FOR FIXED NODE is grad_theta E_FN = 0, not grad_theta E_var = 0. Three points to compare in one
  class: theta* (training), theta_FN (best fixed-node guide), theta_loop (66c iii).
  [conj 65%] at theta*, one design round moves toward lower E_FN at first order, because c f tracks ln rho on the collapsing rows (collapse check:
  AUC 0.9999). Existing evidence: P29/P30 (8x8, trained start, 6.5 sigma, attributed to the Jacobi target). [conj 60%] the size available inside a
  class is SMALL compared with the function-space gain of item 63 (90% of the FN error), because tangent shares of such corrections in our classes
  were 0-4% (P16), 2-3% (S16), ~0 (8x8 step-1000): bet in-class share of the true FN gradient < 0.1 for the trained 6x6 networks.
  CANDIDATE walker-free estimate of the FN gradient: D_J(z) = sum_sf |H_xz| a_x a_z (e^(2 c f_x) - e^(2 c f_z)) (one Jacobi sweep in place of the
  resolvent; S169's D used the identity and reached cos 0.17/0.26). [conj 55%] cos(D_J, true gradient) >= 0.5 on the 6x6 tables; kill < 0.3.
NEXT ON PAPER: review of 66a-66d (Astra, blind, with a 4x4 exact check of the three points); then the existing-data rung at 6x6 (in-class share of the
true FN gradient; exact line steps along the design direction and along the in-class FN gradient; cos(D_J, g)), predictions above.

66f (2026-12-14 12:30) CORRECTION to my 11-27 reading of Kairon & Clark arXiv:2609.16308 (wiki ingest check, docs/reports/2026-12-14_wiki_ingest_kairon_clark.md;
wiki page sources/kairon2026geometric.md). (iv) 'support collapse in a wrong chamber' is NOT proved there: it is shown numerically (49 of 252
configurations pinned on one L = 10 chain, 15 of 70 on a 4x2 strip); proved is that excited-state fixed points have q unstable directions. '48 of 49
carry the wrong sign' is one disorder realisation of the L = 10 chain. (iii) convergence in the right chamber ASSUMES the iterates stay away from the
walls. New to our notes: in the right chamber the exact map is slow (Jacobian spectral radius ~0.99 for L >= 10, read off a plot); a stored version is
stated as open. Items 61 and 66a-66d do not use (iv) as a theorem; the 11-27 'collapse gate' hypothesis rested on it as an observation only.

## Item 67 (2026-12-14 12:45): ASTRA ON ITEM 66 (blind; docs/theory/astra_loop_principle_20261214/ANSWER.md, read in full; job cj-f0cb4f998c77) AND WHAT CHANGES
AGREES with 66a (majoriser; exact-map chain E_FN[phi] <= E_var[phi] <= E_FN[psi] <= E_var[psi]), 66c(i) (c = 0: descent of E_var, rests at its
stationary points), 66c(iii) (c > 0 with the |psi|^2 fit: Cov(O, w) = 0 is neither variational nor FN stationarity; no descent guarantee), 66c(iv)
(weights p/h, about p K for pure c = 1, turn it into descent of E_var resting at training's endpoint), 66d (certificate; sharper form
E_var[stored] < E_var[phi_old]; can never fire at the class's variational minimum), 66e (Hellmann-Feynman formula on sign-violating bonds; full-guide
stationarity = (phi/psi)^2 constant on each connected component of the sign-violating graph).
ADDS: for E' = E the UNPROJECTED c > 0 step is exact infinitesimal descent of E_var (w - 1 = -h R, h > 0); for E' = E_FN the slack shift breaks the
argument (explicit small counterexamples); a two-state finite-step cycle exists, so no universal Lyapunov function for undamped maps.
REFUTES my 66e conjecture [65%] IN THE TWO CLASSES TESTED: exact 4x4, Marshall sign x one- and two-parameter Jastrow. Every c > 0 loop (c 0.5, 1, 1.3;
tau optimal or 0) converges to a guide with HIGHER fixed-node energy than the variational optimum (A: 0.03697 -> 0.0375-0.0387 above exact per site;
B: 0.02679 -> 0.0272-0.0278). The full-space direction of the round points downhill in E_FN (cos -0.63 to -0.87 with +grad), its projection on the
class points uphill (cos +0.90 to +1.00). Direct minimisation of E_FN inside the class goes much lower (A: 0.03697 -> 0.02413, 35% of the FN error;
B: 0.02679 -> 0.02319, 13%) while E_var gets far worse (A: 0.064 -> 0.223). The sign of the first-order change is class-dependent (explicit examples
of both signs); P29/P30 (8x8, pair product + RBM, trained start, bare FN gain 6.5 sigma) is the opposite sign in a rich class. Limits of the check:
two crude fixed-sign classes, 1-2 parameters, E' = E_FN.
WHAT I NOW HOLD:
 (1) The stored loop with the fixed-node factor is NOT an optimisation principle for the fixed-node energy. Whether it helps or hurts beyond
     training's endpoint depends on the class, and in poor classes it hurts. [exact + two numerical cases + one opposite case at 8x8]
 (2) The best guide for fixed node inside a class is a different state from the best variational state, and the gap can be large (13-35% of the
     FN error in the toy classes). [numerical, toy classes; size in our classes unknown: the decisive number]
 (3) The quantity to follow is the true gradient, exact Hellmann-Feynman form
     g_k = < sum_(y sf) H_xy (psi_y/psi_x) [O_k(y) - O_k(x)] >_(phi^2); one-exchange cost, but phi^2-weighted. With rho = phi/psi it is
     g_k = < rho(x)^2 sum_(y sf) H_xy (psi_y/psi_x)[O_k(y) - O_k(x)] >_(psi^2)/<rho^2>, and vanishes identically for rho = const.
     Walker estimates of it failed at 8x8 on noise (C15/E3: mixed weights, SNR collapse).
 (4) CANDIDATE (66e's D_J in parameter space, walker-free, one-exchange cost): replace rho(x) by the round's own factor w(x) (Jacobi and/or Lanczos)
     in (3), sampled from psi^2. Prediction of 66e stands as registered (cos with the true gradient >= 0.5 at 6x6, kill < 0.3); it is the second
     variant of S169's mechanism (resolvent truncated), changed in the named term (diagonal preconditioner instead of the identity).
     Known case: exact rho reproduces the true gradient; rho = const gives zero.
PREDICTION REVISED for the running 8x8 test (before any result): the main arm's STORED state has fixed-node energy below the control's with 50%
(no basis for more; class-dependent). 65c (exact target with the factor below the Lanczos-only target, 60%) stands: Astra's full-space cosines agree
in sign. Far from the class optimum the Lanczos part dominates both arms.
NEXT: (a) Astra follow-up at 4x4: candidate (4) against the true gradient, and the fixed point of descent along it, in classes A, B and a richer one.
(b) Existing-data rung at 6x6 (amp lead): in-class share of the true FN gradient and exact line steps for networks A and PA; sign of the design
round's first-order E_FN change; cos of candidate (4) with the true gradient in function space.

## Item 68 (2026-12-14 17:53): ASTRA FOLLOW-UP (docs/theory/astra_loop_principle_20261214/ANSWER_followup.md, read in full; job cj-52e136451158): THE FACTOR AS A WEIGHT IN THE TRUE GRADIENT, NOT AS A FIT TARGET
Exact sums, 4x4, four classes: A, B (item 67), C = Marshall sign x 8-parameter two-body Jastrow, D = C x (cos a + sin a P), 9 parameters, sign can move.
(1) HOW MUCH A FORM CAN GAIN BEYOND TRAINING [numerical, 4x4]: direct minimisation of E_FN inside the class removes 35% (A), 13% (B), 14.5% (C),
    18.3% (D) of the fixed-node error left at the variational optimum. Price along the exact-gradient flow: the variational error rises by 44% (C)
    and 49% (D) (0.0233 -> 0.0335 and 0.0230 -> 0.0343 per site). An FN-flat direction exists in C/D, so the best-for-FN point is not unique in E_var.
(2) ONE-SWEEP ESTIMATE (rho -> Jacobi factor, c = 1, E' = E_FN, in the Hellmann-Feynman formula): at the trained point its direction agrees with the
    true gradient, cos 0.977 (B), 0.996 (C), 0.997 (D), size 0.4-0.8 of the true one; A: right sign, size 0.49. My 66e line (cos >= 0.5) holds AT 4x4.
    Followed to its own rest it fails: A, B run away (E_var to -0.25/site), C rests after 23% of the gain, D reaches 90% but only by running into a node.
    Reason [Astra, I agree]: the signal is the DIFFERENCE of rho^2 across sign-violating bonds; a small bias in rho dominates once the true gradient is small.
(3) SAME FACTOR, TWO USES, OPPOSITE SIGNS (class B, trained point): as a fit target with |psi|^2 weights (the design round) the in-class direction is
    UPHILL in E_FN (cos +0.90 to +0.99, item 67); as the weight in the gradient formula it is DOWNHILL (cos 0.977). So the factor does carry the
    fixed-node information; the usual fit reads its overall profile (item 66c drift term c g <O/K>), the gradient reads only its differences on the
    sign-violating bonds. [exact identity behind it: g_k = (1/2) sum_(x,y sf) H_xy psi_x psi_y (rho_x^2 - rho_y^2)(O_k(y) - O_k(x)) / <phi|phi>;
    every term vanishes configuration by configuration for constant rho.]
(4) LANCZOS FACTOR AS THE WEIGHT: unreliable (uphill in B at the trained point, cos -0.08; size 8-14 times too large in C, D). Product: no better.
(5) MORE SWEEPS: five sweeps of the frozen fixed-node equation recover 95-96% of the gain in all four classes; each sweep is one more exchange shell.
    Undamped sweeps keep a period-two error [exact: at Marshall signs every kept nearest-neighbour exchange flips the parity of N_A(up), so
    T = (D - lambda)^-1 B has eigenvalue -1 with eigenvector (-1)^(N_A up) phi]; lazy sweeps (1 + T)/2 remove it. NOTE for our own factor: a
    fractional power c < 1 is not the same as a lazy sweep; the parity mode is present in one-sweep targets at c = 1 too (not yet worked out).
WHY 4x4 DOES NOT DECIDE (my reading, [conj 65%]): sweeps needed ~ (typical K)/(gap of the frozen fixed-node operator). K grows like the number of
    kept bonds (~N), the gap falls with size: about 3-5 sweeps at 4x4 (observed), ~15 at 6x6, ~50 at 8x8. This is the mechanism behind S169
    (4x4 cos 0.92 -> 6x6 cos 0.17/0.26 with the identity in place of the resolvent). PREDICTION REVISED BEFORE DATA for 'FN GRADIENT IN CLASS 6x6'
    item (4): one-sweep cosine with the true gradient at 6x6 BELOW 0.5 (65%; was >= 0.5 at 55% in 66e); kill line unchanged (< 0.3 closes the
    walker-free route). If it is >= 0.5 at 6x6 the K/gap argument is wrong in the named term (the diagonal preconditioner already carries the size).
    Queued addition for the amp lead (send at the next wake, prediction above is from this turn): number of lazy sweeps at 6x6 for cosine 0.9:
    predicted 10-25 (60%).
WHAT I NOW HOLD FOR T2: (a) a form's best state for fixed node is not its trained state; the gain available is 13-35% of the fixed-node error in
    small 4x4 forms [numerical]; in our forms unknown: 'FN GRADIENT IN CLASS 6x6' items (1)-(2) measure it. (b) The stored loop with the usual fit
    does not go there, and can go the other way. (c) Going there needs the true gradient = the converged fixed-node state on the sign-violating
    bonds; cheap one-shell stand-ins work at 4x4 for a first step only, and by the argument above should fade with size; walkers supply the
    converged state but their estimate died on noise (C15/E3: mixed weights, signal ~ (rho - 1), noise ~ 1). (d) Not yet examined on paper: the
    bond-difference form in (3) as a low-noise walker estimator (it needs rho at both ends of a bond; walkers give weights, not rho(x)).

## Item 69 (2026-12-15 10:34): 8x8 ROUNDS 2-3 READ AGAINST ITEM 66c, AND THE PREDICTION FOR THE NEXT ROUNDS (written before the round-3 FN grade)
DATA (amp lead's verified statements, delta_today 12-15 10:32; runs/j1j2/wsloop_8x8/{r1,r2}/grade, r2/fit/choice_r2.json, r3/{fit,vmc}):
    FN of stored states above K: start 3.20(5)e-3, round 1 5.56(22)e-4 (8 chains), round 2 2.75(14)e-4; round 2 minus round 1 -2.81(26)e-4
    (10.9 sigma). P3' (0.3-2.5e-4) met at its top edge; S3 does not fire. T3 (two consecutive stored rounds > 3 sigma) PASSES for rounds 1-2.
    Per round (1, 2, 3): step size D 3.3e-2, 3.3e-3, 1.5e-3; held-out fit infidelity I 1.97e-3, 1.26e-3, 0.96e-3; I/D 0.06, 0.39, 0.65;
    variational kept share 0.99(2), 0.85(8), 0.22-0.31. All rounds chose c = 0 (round 2: c = 0.8 lower by 2 sigma, below the bar).
READING [conj, 70%]: this is item 66c made visible, not a fit floor. With c = 0 the stored loop is descent of E_var in the storing form; its
    step direction is (H - E)psi, and the stored part of a small step is its projection on the form's tangent space: I/D -> 1 - R2_tan
    [exact to first order in the step]. At the form's variational stationary point <O_k (H - E)> = 0 for all k, so R2_tan -> 0 and I/D -> 1
    there, whatever the fit effort. The measured I/D (0.39, 0.65) and the pre-round-2 held-out tangent R2 (0.48-0.70) fit this. The loop is
    approaching the trained optimum of the one-term symmetric pair product. The amp lead's reading (constant residual ~1e-3 against a shrinking
    step) predicts the same stall but a different cure (more fit effort); mine says fit effort cannot help.
WHAT DECIDES BETWEEN THEM (existing data, no new samples): the held-out tangent share of the round-3 step at stored psi_2. Mine: 0.35 +- 0.15
    (= 1 - I_3/D_3). A share above 0.6 with kept share 0.25 would mean the fit, not the form, lost the step.
PREDICTIONS, before data: (i) round 3 FN gain 0.4-1.0e-4, > 3 sigma at 45% (P4' was 25%; raised on the variational gain 1.0(2)e-4 and the
    round-2 ratio FN/variational gain 0.7). (ii) A round 4 with c = 0 in this form: variational gain < 0.5e-4, FN gain not resolved at error
    2e-5 (75%). (iii) As the Lanczos part dies the joint choice moves to c > 0 (first sign: 2 sigma at round 2); from there the loop is no
    longer a descent of anything (66c, 67), and its sign for E_FN is open (4x4: slightly uphill in class; item 67).
TERM TO CHANGE if accumulation is to continue: R2_tan, i.e. the storing form (more tangent directions along (H - E)psi), not the number of
    rounds and not the fit. Second pair-product term: P23 (6x6) found it stores where one term does not; S142/S143 at 8x8 open.
ADDENDUM to item 69 (2026-12-15 12:26): round 3 FN graded (amp lead's verified statement, delta_today 12-15; runs/j1j2/wsloop_8x8/r3/grade, 5 chains x 260
    blocks, QUOTABLE): psi_3 1.94(20)e-4 above K; psi_3 - psi_2 = -8.1(2.4)e-5 (3.3 sigma). Prediction (i) met (range 0.4-1.0e-4; the 45% event
    happened). FN gains per round: 2.64e-3, 2.81e-4, 0.81e-4; ratio FN/variational gain in round 3: 0.8. Three consecutive stored rounds
    above 3 sigma. Predictions (ii), (iii) and the tangent-share test stay open; no round 4 authorised.

## Item 70 (2026-12-15 12:48): WHICH ADDED PIECE HOLDS THE UNSTORED STEP? (PI objective of 12-15, question 3; my blind guess, written before Astra cj-553136e44e52 answers)
SETTING: psi in form F with log-derivatives O_k; step direction r = (H - E) psi, i.e. e(x) = E_loc(x) - E in the |psi|^2 measure. Unstored
    part: e_perp = e minus its regression on {O_k} (item 69). A new piece G_eps with G_0 = 1 (psi kept exactly) adds one direction g(x).
(70a) [exact, second order] Gain available from one added direction g after re-optimising along it:
        dE = - Cov(g_perp, e)^2 / <g_perp psi| H - E |g_perp psi>,   g_perp = g minus its regression on {O_k}.
    The numerator is the energy gradient along g (the selection rule of adaptive ansatz growth in quantum chemistry, ADAPT-VQE: add the
    operator with the largest gradient; here with the curvature in the denominator, which is one step of the linear method in the enlarged
    tangent space). Share of the unstored step a family {g_a} can hold = R2 of the regression of e_perp on {g_a,perp}: one number per
    family, computable on existing pool rows. Upper bound g = e (the explicit Lanczos parameter): share 1.
(70b) [exact] Structure of e(x) for a pair product: e = [sum_bonds J_b S^z_i S^z_j - const] + sum_{antiparallel bonds} (J_b/2) Pf(x^{ij})/Pf(x)
    (up to the sign convention). The first bracket is a two-body Jastrow direction on nearest and next-nearest bonds: a Jastrow factor
    holds it exactly. The second is a sum of Pfaffian ratios: it is unbounded where Pf(x) -> 0.
(70c) [exact] A multiplicative piece gives the direction g(x) psi(x), which vanishes on psi's zeros; r(x) = (H psi)(x) does not. So the part
    of the step that moves the zeros (changes signs) is out of reach of every bounded multiplicative piece (Jastrow, positive RBM factor,
    correlator products), whatever its size; it needs a piece that is ADDED inside the antisymmetric object: a second pair-product term,
    orbital backflow, or F's own parameters. In the |psi|^2 measure the weight of that part is sum over small-|psi| rows of |r(x)|^2, not
    suppressed by psi.
(70d) [exact at coincidence] psi + lambda psi' with psi' -> psi spans the second-order jet {O_k O_l psi}: for a Pfaffian, products of two
    inverse-matrix elements (4-point minors). The second term's reach at first order is the regression of e_perp on these products.
PREDICTIONS before any data [conj]: (i) at the stored psi_3, a two-body Jastrow (all distances) holds < 0.15 of e_perp (70%; AR2 found
    0.08-0.13 for local log-additive add-ons on the fixed-node round correction, a different target). (ii) More than half of the weight of
    e_perp sits on the tenth of pool rows with the smallest |psi|^2 relative to the target (60%). (iii) The second-order jet of the pair
    product holds > 0.4 of e_perp (55%), i.e. a second pair-product term is the first piece to add. If (ii) fails (the unstored step is
    spread over typical rows), multiplicative pieces are back in play and (i) decides.
EXISTING-DATA RUNG (to ask in a later turn, after Astra's answer is read): on the round-3/round-4 pool rows, the three numbers in (i)-(iii).
KILL for the route "grow by one piece per round": no candidate family holds > 0.3 of e_perp.

## Item 71 (2026-12-15 13:12): ASTRA ON SATURATION, GROWTH AND THE FACTOR (blind; docs/theory/astra_saturation_20261215/ANSWER.md, read in full; job cj-553136e44e52; exact 4x4, two linear-in-state forms: a 2-vector correlator form and a sign-moving pair-product family with one active pair parameter)
CORRECTION OF ITEM 69: "fit effort cannot help" (70%) was too strong. [exact, small step] with tangent share f = |P r|^2/|r|^2 and a fit
    that reaches a fraction eta of the optimal tangent displacement: kept share K = eta f, while 1 - I/D = eta (2 - eta) f. So I/D alone
    does not separate form from fit; K = 1 - I/D holds only for eta = 1. Round 3 at 8x8 (K 0.22-0.31, 1 - I/D 0.35) allows eta = 1,
    f = 0.35 down to eta ~ 0.6, f ~ 0.42. Either way f <= ~0.42 [inferred]: at least ~60% of the round-3 step was lost to the form, and
    a better fit can raise the kept share from ~0.25 to at most ~0.4. Round 2's K 0.85 > 1 - I/D 0.61 is the finite-step curvature term
    (exact two-term identity in ANSWER Q1). 4x4: exact and 20%-truncated fits reach the SAME endpoint (the form's Ritz state), truncated
    later (15 vs 102 and 47 vs 231 rounds); at the endpoint I/D = 1, f = 0 with |r| > 0. Item 69's mechanism is confirmed as a mechanism;
    which share of the 8x8 loss it carries needs f (asked) and the fit-effort curve on a frozen target.
GROWTH (PI question 3; compare item 70): (a) criterion A = |P_W g|^2, W = new directions with the old tangent removed, g = 2(H - E)psi for
    E_var and g_F = gamma/psi for E_FN [exact first-order trust-region statement]; = item 70a's numerator. NO theorem that it ranks
    re-optimised finite gains (4x4: neither order reproduced). (b) Two singular embeddings: an even RBM unit has zero first derivative at
    the identity (score its quadratic cone, one-sided); a second pair product at lambda = 0 has an inactive seed (rank the attainable
    cone: item 70d's second-order jet is one way). (c) [exact] nested forms keep the incumbent only for the objective used to accept:
    E_var-accepted growth does not keep E_FN (4x4 backflow row: E_var gain, E_FN loss). (d) Size: a fixed number of global pieces
    (K-term pair-product sum, one Lanczos parameter: total gain ~ sqrt(N)) is not size consistent; a finite density of local pieces
    (correlators, tied RBM units, local backflow) is. 4x4 order of FN-directed gains put positive local factors first (plaquette,
    Jastrow), second pair product and Lanczos node-limited (not stationary): does not transfer (poor base form), but it weakens my 70
    prediction (iii) as a ranking; 70c stays exact for frozen old parameters only.
FACTOR (PI question 2): (a) c > 0 target + ordinary fit at the c = 0 endpoint: uphill in E_FN for every c in the correlator form; in the
    sign-moving form downhill for small c to first order but the finite round at c = 0.8 is worse; choosing c by the TARGET's variational
    energy worsened the stored E_FN in both forms. So our 8x8 selection rule for c (pool variational energy) is not a rule for E_FN, and
    the side arm (c = 1.0) carries no guarantee either way: my bet 50% -> 40%. (b) The form's E_FN minimum lies below its c = 0 endpoint in
    both forms (direct descent). (c) [exact, regular points] THE COPY RULE WITH THE RIGHT FIXED POINT: target t = psi - eta gamma/psi,
    gamma_x = psi_x sum_y C_xy phi_y^2/psi_y - phi_x^2 sum_y C_xy psi_y/psi_x (C = H on sign-violating bonds, phi = FN ground state);
    its ordinary |psi|^2-weighted fit force is exactly -eta grad E_FN (sum gamma = 0); resting equation sum_x O_k(x) gamma_x = 0 = FN
    stationarity of the form. Checked: fitted target and direct descent reach the same E_FN minimum. Needs the PURE density phi^2 on
    both ends of sign-violating bonds; psi^2 in its place gives zero force; mixed walkers are not justified.
WHAT I NOW HOLD: Q1 mostly the form, one number pending. Q2: the factor as a copy target is closed as a route to lower E_FN on paper
    and at 4x4 in three kinds of forms (items 67, 68, 71); the route is the gamma-target, whose open term is an estimator of phi^2 ratios
    at 8x8 (forward walking / reptation: literature step next, second brain first). Q3: grow by pieces scored with g_F, accept on E_FN,
    prefer local pieces at finite density.

## Item 72 (2026-12-15 14:17): A RULE FROM THE UNABSORBED CORRECTION TO THE DEGREES OF FREEDOM TO ADD (PI task G2; my account before the review)
OBJECT: e_perp(x) = [E_loc(x) - E] minus its regression on the form's log-derivatives {O_k} in the |psi|^2 measure; r_perp = e_perp psi is
    the step the weight dynamics cannot take (items 69, 71: the dynamics moves psi along P r only). Growth = making r_perp a tangent vector.
(72a) [exact] General rule (Davidson / gradient boosting in function space): the new piece must have, at its identity point, tangent
    vectors spanning r_perp; its first-order gain is |P_W r|^2 (item 71) and with W = span(r_perp) the whole Lanczos gain is recovered. The
    weight dynamics and growth are then the two halves of one projection: P r (move the weights) and P_W (1 - P) r (add the weights).
(72b) [exact, bookkeeping to be checked] For a singlet pair product psi(x) = det A(x), A_kl = f(up site k, down site l), G = A^-1:
    log-derivatives are LINEAR in G: O_f(ab)(x) = sum over (k,l) with sites (a,b) of G_lk(x). An exchange on bond (i,j) replaces one row
    and one column: det A'/det A = rho_row rho_col - (cross term), each factor a contraction of f with one row or column of G, so the
    off-diagonal local energy is QUADRATIC in G (2x2 minors), with coefficients fixed by f; the diagonal part is sum J S^z S^z.
    Hence e_perp = [two-body diagonal term] + [quadratic-in-G part with its linear-in-G projection removed]: a closed, known family.
(72c) Three ways to make that family tangent, and what each can hold:
    1. Sum of pair products near coincidence: its tangent set is the full second-order jet {O_k O_l} = all quadratics in G: holds e_perp's
       quadratic part exactly at first order, moves zeros; a fixed number of terms is not size consistent (item 71 (d)).
    2. Jastrow / correlators: hold the diagonal term exactly and the part of the G-quadratic that is a function of the local spins alone;
       size consistent; cannot move zeros when the old weights are frozen (70c).
    3. Configuration-dependent pair function (backflow) f_ab -> f_ab + sum_mu w_mu phi_mu(x near a, b): tangent vectors phi_mu(x) G_lk(x),
       linear in G times a local function. It holds the quadratic part exactly to the extent that ONE of the two G contractions in each
       minor is a function of the local configuration around the exchanged bond [conj]; size consistent and moves zeros.
    THE RULE [conj, 60%]: read the new degrees of freedom off the residual-weighted pair correlation
        M_ab[phi] = < e_perp(x) phi(x; a, b) sum_(k,l at a,b) G_lk(x) >_(|psi|^2),
    i.e. which pair displacements (a - b) and which local environments phi carry the unabsorbed correction; add the backflow terms with
    the largest normalised M (score = item 71's A with W = these directions), accept on the fixed-node energy.
PREDICTION before data: at stored psi_3, backflow directions with phi = spin products on the exchanged bond's nearest environment (radius
    1) hold 0.3-0.6 of e_perp (55%); more than the two-body Jastrow (item 70 (i)) and less than the second-order jet (item 70 (iii)).
    KILL for the rule: < 0.15. Records under other conditions: G4/C11 (PP + 3x3 backflow by plain VMC, 6x6, no resolvable gain in 400
    noisy steps) and P10 (backflow costs ~36x per Jacobi level) do not test the tangent share; cost is secondary for now.

## Item 73 (2026-12-15 14:27): ASTRA'S SECOND CONSULT, PARTIAL (cj-5c30bbe32742 stopped by the Codex usage limit after 9 min; resume armed for 17:49; docs/theory/astra_growth_rule_20261215/THEORY_BEFORE_RUN.md read in full, tables read; no ANSWER.md yet)
(73a) [exact; identity error 5e-16, broken plus-sign version 0.84] CLOSURE OF A PAIR PRODUCT UNDER H: S_i.S_j = T_ij/2 - 1/4 and the swap
    of two sites maps a pair product to a pair product with the transposed pair function, T_ij D_f = - D_(Q_ij f Q_ij^T). So
        H psi = -(sum_b J_b/4) psi - (1/2) sum_b J_b P_G D_(Q_b f Q_b^T):
    the step is a sum of one pair product per bond, each a rank-<=2 change of f. r_perp lies exactly in the span of these
    bond-transposed seeds plus the old tangent. This replaces item 72b (quadratic in G) by a statement about f itself: THE RESIDUAL NAMES
    ITS OWN NEW PAIR FUNCTIONS. Projection: the local energy needs the signed component weights of the projected sum, not one G (72b's
    bookkeeping was for the unprojected product; "subtracting the old tangent does not leave just the quadratic term").
(73b) [exact] Selection statistic: q = r_perp/psi, Z = new log-derivative columns orthogonalised against 1 and the old scores in psi^2;
    captured share = b^T K^+ b / <q^2>, b = <Z q>, K = <Z Z^T> (single column: b_k^2/K_kk); train/held-out split required. Same as items
    70a/71; first order only.
(73c) [numerical, exact 4x4] THE 4x4 TEST IS EMPTY FOR THE FULL PAIR PRODUCT: all 120 pair entries optimised and projected give the exact
    ground state (singlet symmetric sector 31, tangent rank 30; E_var = E_FN = E0 to 1e-15). Growth shares are 0/0 there. A growth test
    needs 4x6 or larger (A4), or 6x6 tables. (4x4 does not decide, again.)
(73d) [exact] THE FIXED-NODE SLOPE IS THE PURE AVERAGE OF A LOCAL OBSERVABLE: d E_FN/d theta_k = <A_k>_(phi^2),
        A_k(x) = sum_(sign-violating y) H_xy (psi_y/psi_x) [O_k(y) - O_k(x)].
    <A_k>_(psi^2) = 0 identically, so the mixed average carries half the slope to first order in (phi - psi): g ~ 2 <A_k>_mixed. Exact
    4x4 projection on a deformed guide: mixed average has cosine 0.9998 with the true slope and 51% size bias; forward walking removes
    the bias exponentially (30% at forward time 0.03, 3% at 0.5, 0.3% at 1.5). No stochastic walker test yet (B2 not reached).
(73e) RECORDS UNDER OTHER CONDITIONS: E3/C15 (10-01/02): the same estimator g = 2<F>_mixed in a neural network's full tangent space had
    walker cosine ~0.03 at M = 128 and needed 8e4 -> 2.5e8 walkers for cosine 0.7 as the fixed point was approached; E2: forward walking
    noisy at 4x4 (cosine 0.4-0.6 at M = 2e4). What differs now [inferred, to be tested]: (1) we need the slope along a HANDFUL of
    candidate directions (the score A_F = |P_W g_F|^2 of item 71 for a few pieces, or a line direction in a 2016-parameter form), not a
    cosine in a 1e5-dimensional tangent space; (2) the start is the form's VARIATIONAL optimum, where the fixed-node slope is not small
    (4x4 forms: 13-35% of the fixed-node error to gain), not the neighbourhood of the fixed-node fixed point where C15 collapsed.
    Noise term to derive next: Var_mixed(A_k projected on one direction) against |g|^2 along it; signal ~ Cov_(psi^2)(A, phi/psi).
NEXT: resume the consult at 17:49 (A3 at 4x6, B2 stochastic test). On paper meanwhile: signal-to-noise of 2<A_d>_mixed for a single
    direction d at stored psi_3 from quantities the grade already measures.

## Item 74 (2026-12-15 15:01): 8x8 EXISTING-DATA RESULTS AGAINST ITEMS 69-72 (amp lead's verified statements, delta_today 12-15 14:58; runs/j1j2/wsloop_8x8/r2/sideB/{grade,fit}, r3/r2psi2, r3/ep/ep.json)
FACTOR ARM CLOSED AT 8x8: stored state with the factor at c = 1.0 (round 1 from the bad start): 6.74(32)e-4 above K against the control's
    5.56(22)e-4: +1.18(39)e-4, 3.0 sigma WORSE; it also fits worse (held-out 3.2e-3 vs 2.0e-3) and disagrees more in sign with K (4.6e-4
    vs 3.9e-4). Registered line: not lower -> the factor leaves the loop. Same sign as the exact 4x4 forms (items 67, 71) and as the
    noise-free self-healing analysis (arXiv:2609.16308). My bets: 50% then 40% that it would be lower; it was higher.
FORM, NOT FIT (item 69 confirmed; item 71's caution answered): tangent share of the round-3 step at psi_2, held-out: 0.30 at the best
    ridge (0.14-0.30 over ridges; train 0.75-0.81; 49152 rows, 7344 held); at psi_1 it was 0.70. Prediction 0.35 +- 0.15: holds. Kept share
    0.22-0.31 = eta f with f ~ 0.30 gives eta ~ 1: the fit took what the form allows (its train loss was flat from step 4 of 8).
    Caveat: the regression overfits (train 0.75 vs held 0.30), so f carries a ridge uncertainty of about 0.15.
WHERE THE UNSTORED PART SITS (e_perp, in-sample residual of the best-ridge regression):
    (i) two-body Jastrow: held-out R2 0.004. Prediction < 0.15: holds. Bounded multiplicative two-body pieces hold nothing.
    (ii) share of e_perp's weight on the tenth of rows with the smallest |psi_2|^2: 0.66 (0.84 held-out). Keyed, as I wrote it, on
        |psi_2|^2/|t_3|^2: 0.32-0.34, so MY PREDICTION AS WRITTEN FAILS (> 0.5); the mechanism behind it (70c: the unstored step is the
        part that moves the zeros) is what the |psi|^2 key shows. The lost step sits at the stored state's own near-zero rows.
    (iii) 3000 random products O_a O_b: held-out R2 <= 0 (train 0.41). MY PREDICTION FAILS, and the test was badly designed by me: by 73a
        the unstored step is a specific sum over bonds inside a ~2e6-dimensional second-order space; a random 3000-dimensional slice
        of that space holds a share ~1e-3 of a generic vector. It says: no small random set of second-order moves holds it. It does
        not test a second pair-product term seeded by the bond transpositions.
WHAT THIS FIXES FOR THE RULE (G2): the degrees of freedom to add must act where psi is small and must change the antisymmetric object
    itself (additive inside the determinant), not multiply it. Remaining candidates: configuration-dependent pair function (item 72,
    unscored) and pair-product terms seeded by Q_b f Q_b^T (73a).

## Item 75 (2026-12-15 15:52): ITEM 72's RULE IS KILLED AT 8x8; STEP BACK; THE TARGET OF GROWTH CHANGES FROM THE VARIATIONAL RESIDUAL TO THE FIXED-NODE SLOPE
DATA (amp lead's verified statement, delta_today 12-15; psi_2 rows, 49152 / 7344 held; null = random +-1 environments, same count):
    configuration-dependent pairing, 33 displacement classes: nearest-neighbour environments (99 features) held-out R2 0.032 (null 0.037);
    all six environments (198) -0.020 (0.033); within distance 2 (36) -0.008 (0.006); on the smallest-|psi_2|^2 tenth 0.030 / -0.119 /
    -0.026; train <= 0.04; known case 1.000. Prediction 0.3-0.6; KILL line 0.15 fires. Item 72's conjecture (one G contraction slaved to
    the local environment) is false at 8x8.
THREE FAMILIES NOW FAIL ON ONE DESIGN ("a cheap family's first-order tangent holds e_perp"): two-body Jastrow 0.004, random second-order
    products <= 0, environment-dressed pairing 0.03; the form's own 2016 directions hold 0.30. Step-back fired (CLAUDE.md point 3).
STEP BACK. In one sentence: I am asking what kind of object the part of an improvement step is that a parametrised state cannot follow.
    Seen as an object: r = (H - E)psi for a (projected) mean-field pair state is the residual two-site exchange, a sum of 2N pair products
    with transposed pair functions (73a). Its single-line part is the tangent space (absorbed); what is left is the correlated
    row-and-column replacement, and in the |psi|^2 measure its weight is |r(x)|^2 on rows where psi is nearly zero (0.66 on a tenth of
    the rows): E_loc ~ 1/psi there. The variational residual of a state with zeros is always dominated by its zeros. A piece holds it
    only if its directions are as singular as 1/psi AND correlated with sum_y H_xy psi_y on the zero set; nothing low-dimensional we
    tried is. [conj, 65%] e_perp is high-dimensional on the zero set: no family of a few hundred directions holds a finite share.
    THE PREMISE I GOT WRONG: I took the variational residual as "the correction to absorb". Our objective is the fixed-node energy. The
    fixed-node projection itself repairs amplitudes near the zeros for the signs it is given; what it needs from the stored state is
    (a) the signs and (b) the amplitude ratios across sign-violating bonds. Its slope g_F = gamma/psi (item 71) is a different vector
    from 2(H - E)psi, and the form's variational optimum is not its fixed-node optimum (4x4: 13-35% of the fixed-node error available
    inside the form; S169 at 6x6: for the networks 90% of the fixed-node error is amplitude at frozen signs).
VERDICT: REFORMULATE. Weight dynamics and growth are both to be driven by the fixed-node slope, not by the variational residual:
    (1) in-form rounds first: copy the target psi - eta gamma/psi (item 71 (c)) into the SAME pair product; no new piece is needed for a
        gain as long as the in-form slope is not zero; (2) growth second: score pieces by |P_W g_F|^2 (bounded factors are back in play
        for this slope: they were the best fixed-node-directed pieces at 4x4); accept on the graded fixed-node energy.
    Dead ends this could collide with, and why it may escape: C15/E3 (10-01/02: 2 <F>_mixed in a neural network's tangent space died on
    noise near the fixed-node fixed point; 8e4 -> 2.5e8 walkers for cosine 0.7): here the start is a variational optimum (slope not
    small), the form has 2016 parameters, and a round needs the slope along its natural-gradient direction, one line search, and a grade;
    E2 (forward walking noisy): the first-order estimate 2 <A>_mixed needs none. S169 (two-body factor holds 0.002-0.005 of the true
    slope for network A at 6x6): A already contains its correlations; a bare pair product does not. None of this is shown yet.
PREDICTIONS, before any data (existing 6x6 exact tables, pair product; to be asked in a later turn):
    (a) exact line step along -S^-1 g_theta inside the pair-product form gains 5-20% of the pair product's fixed-node error (60%);
    (b) a two-body Jastrow added to the pair product holds > 0.2 of the unstored fixed-node slope (50%);
    (c) per-sample signal-to-noise of the mixed estimate along the natural-gradient direction, |<A_d>_mixed| / sigma_mixed(A_d): 0.01-0.05
        (50%), i.e. 1e3-1e4 independent mixed samples for 3 sigma along one direction.
    KILL for the reformulation: (a) below 2% AND (b) below 0.05; or (c) below 1e-3.
NEXT TEST: the three numbers above at 6x6 exact (CPU, existing tables); then, if they pass, ONE 8x8 run: a slope-target round from stored
    psi_3 in the same form, gain predicted from (a) scaled by the measured 8x8 slope.

## Item 76 (2026-12-15 17:51): NOISE OF THE MIXED ESTIMATE OF THE FIXED-NODE SLOPE, ON PAPER (PI task G3; written before the 6x6 number (c) is in; not reviewed)
SETTING. Guide psi (real, normalised), fixed-node Hamiltonian H_FN[psi] = H with sign-violating bonds removed and V_sf(x) =
    sum_(y sv) H_xy psi_y/psi_x added on the diagonal; phi its ground state; delta = phi/psi - 1.
(76a) [exact, away from sign changes of a ratio] A_k = d V_sf / d theta_k is a diagonal operator, and the removed bonds do not depend on
    theta while no ratio psi_y/psi_x changes sign, so Hellmann-Feynman gives dE_FN/dtheta_k = <phi| A_k |phi> (73d). Where a ratio crosses
    zero the term max(s_xy, 0) has a kink: E_FN is continuous, its slope jumps. Antisymmetry under x <-> y gives <A_k>_(psi^2) = 0.
(76b) [exact] The mixed estimate is a covariance under psi^2: <A_d>_mixed = <(1 + delta) A_d>_(psi^2)/<1 + delta>_(psi^2)
    = Cov_(psi^2)(delta, A_d)/<psi|phi>-normalisation; to first order in delta, g_d = 2 <delta A_d>_(psi^2).
(76c) [first order in delta] Per independent sample, SNR_d = |<delta A_d>| / sigma(A_d) = rho_d * sigma(delta), with
    rho_d = corr_(psi^2)(delta, A_d) and sigma(delta)^2 = <(phi/psi - 1)^2>_(psi^2) = 2(1 - <psi|phi>) ~ I, the infidelity of the guide
    to its own fixed-node state. The best direction is d* = C_A^-1 g (C_A = covariance of the A_k under psi^2, NOT the overlap matrix S),
    and SNR_tot^2 = g^T C_A^-1 g / 4 = I * (share of delta inside span{A_k}).
(76d) [exact bracket for I from quantities a grade and a VMC run measure] <psi|H_FN|psi> = <psi|H|psi> = E_var and H_FN psi / psi = E_loc,
    so with psi = sum c_n phi_n: gain = E_var - E_FN = sum_(n>0) c_n^2 (E_n - E_0), sigma_E^2 = sum_(n>0) c_n^2 (E_n - E_0)^2 +
    (higher order) = the ordinary energy variance of psi. Cauchy-Schwarz and the gap Delta_FN of H_FN in the symmetric sector give
        gain^2 / sigma_E^2 <= I <= gain / Delta_FN.
    For stored psi_3 at 8x8: gain = 64 * (0.498844 - 0.498777) = 4.3e-3 (E_var from r3/vmc, E_FN from r3/grade). sigma_E^2 is not in
    my hands; GUESS 0.05-0.1 (energy error 1.4e-2 times an excitation scale of a few J), Delta_FN GUESS 0.5-1. Then I = 2e-4 .. 9e-3,
    sigma(delta) = 0.015 .. 0.09. ASK the amp lead for sigma_E^2 of psi_3 (one number from the stored VMC run) to pin the lower end.
(76e) [conj, 60%] rho_d for the natural-gradient direction is 0.2-0.5 (both delta and A_d are extensive sums of local terms on and around
    the sign-violating bonds; A_d is fixed by the slope itself, so rho is not small unless C_A is very anisotropic along d). With (76d):
    SNR_d at 8x8 = 0.003 .. 0.045 per independent mixed sample; 3 sigma along one known direction needs 4e3 .. 1e6 samples. The grade
    of one stored state already holds more than that. Size dependence: I grows like the number of sites while delta is small, rho is
    size independent for a size-consistent d, so SNR_d grows like sqrt(N_sites) until the weights phi/psi become broad.
(76f) WHAT KILLED E3/C15 AND WHY THIS IS A DIFFERENT REGIME. For the whole slope vector in P directions with whitened noise,
    cos^2(estimate, truth) = N SNR_tot^2 / (N SNR_tot^2 + P_eff). Near a fixed point of the fixed-node energy g -> 0, so SNR_tot -> 0
    at fixed noise: the walker count for a given cosine diverges (8e4 -> 2.5e8 in C15). At the variational optimum of a form the
    fixed-node slope is finite [conj; number (a) of item 75 measures it]. The cost of a full vector in the pair product's 2016
    directions at cosine 0.9: N = 4.3 * P_eff / SNR_tot^2 = 4e6 .. 1e9 samples for SNR_tot 0.003 .. 0.045: marginal at the low end
    of SNR. So a round should NOT need the vector from walkers. Two routes that need only one-direction measurements:
    (i) the slope-target copy of item 71 (c): the walkers supply the target psi - eta gamma/psi row by row, and the fit does the
        projection; the noise enters as per-row noise of the target, averaged by the fit over 5e4 rows;
    (ii) a line search along a direction known without walkers, graded by the fixed-node energy itself. Candidate direction:
        the pair product's tangent projection of sum_(y sv) terms evaluated under psi^2 at second order (the first order vanishes,
        76a): d_k^(2) = <A_k E_loc>_(psi^2)-type covariance, since delta = -(H_FN - E_FN)^-1 Q E_loc psi / psi to first order and the
        leading term of the resolvent is a constant times (E_loc - E_var). [conj, 50%] cosine of this VMC-only direction with the true
        slope >= 0.5 at the 6x6 rung.
    Number (ii) can be read from the same 6x6 exact tables: cosine between g and g^(2)_k = -2 <(E_loc - E_var) A_k>_(psi^2) in the
    C_A metric. Registered here; to be asked with the next exchange, not in this turn.
(76g) BIAS. 2 <A>_mixed carries a first-order-accurate size (51% too small/large on the deformed 4x4 guide of 73d) but cosine 0.9998
    there; a round uses the direction and lets the graded fixed-node energy fix the step, so the size bias does not enter.
HOW THIS COULD BE WRONG: (1) delta is not small on the rows that carry A (near the zeros of psi the ratio phi/psi is O(1)), so the
    first-order statements fail exactly where the signal lives; the 6x6 number 2<A_d>_mixed/<A_d>_pure tests it. (2) sigma(A_d) is
    heavy-tailed (A contains psi_y/psi_x): the sample variance may not exist; the tail exponent is |psi_x|^-2 weighted by psi_x^2,
    marginal, as for the energy variance near a node, and needs the same regularised estimator. (3) rho is a guess.

## Item 77 (2026-12-15 17:53): ONE LAZY SWEEP GIVES THE DIRECTION OF THE TRUE FIXED-NODE GRADIENT AT 6x6 (amp lead's verified statement, delta_today 12-15 17:53; runs/j1j2/ampstep_6x6/fngrad/lazy_{A,PA}.json, job 18705297); CORRECTION OF 76f (ii)
CORRECTION FIRST. The walker-free direction I proposed in 76f (ii) (resolvent replaced by a constant, g^(2)_k = -2 <(E_loc - E_var) A_k>)
    is the surrogate D of S169, already measured at 6x6: cosine 0.17 / 0.26 with the true gradient, FAILS. I did not connect my own
    record. The conjecture "cosine >= 0.5 (50%)" of 76f (ii) is withdrawn; nothing was asked on it.
RESULT [numerical, 6x6 exact, networks A and P A at their trained points]: the factor from ONE lazy Jacobi sweep, rho <- (1 + T) rho / 2
    with T = (D - lambda)^-1 B (item 68 (5)), put as the weight into the exact identity of item 68 (3),
        g_k = (1/2) sum_(x,y sv) H_xy psi_x psi_y (rho_x^2 - rho_y^2) (O_k(y) - O_k(x)) / <phi|phi>,
    has Born cosine 0.988 (A) / 0.986 (P A) with the true fixed-node gradient (parameter space, ridge 1e-5: 0.987 / 0.984; ridge 1e-6:
    P A 0.957). Its length is 0.39 / 0.38 of the true one (1.000 at 40 sweeps; known case rho_40 vs exact, cosine 1 - 6e-11).
MY PREDICTION FAILED: one-sweep cosine < 0.5 (65%), 10-25 lazy sweeps for 0.9 (60%). Measured: 0.988 at one sweep. The named term that
    is wrong (item 68, registered there): "sweeps needed ~ K / gap". The diagonal preconditioner (D - lambda)^-1 already carries the
    size: one sweep is not one power-method step of H_FN but one block-Jacobi solve, exact wherever the diagonal dominates, and the
    gradient reads rho only through DIFFERENCES across sign-violating bonds, which are local. What decays slowly with sweeps is the
    smooth part of rho, and that part cancels in rho_x^2 - rho_y^2: it costs length (0.39), not direction.
    [conj, 60%] the cosine stays above 0.9 at 8x8 at a trained point, for the same reason (local differences).
WHAT IT CHANGES. (1) The fixed-node slope direction is available WITHOUT walkers: Born samples of the stored state, the Jacobi factor on
    each sample and on its sign-violating neighbours (two exchange shells of the guide), and the O_k. Item 76's noise question
    then concerns a plain |psi|^2 average, not a mixed walker average; E3/C15 do not bind (they concern walker estimates near the
    fixed point). (2) The same factor that FAILS as a fit target (S173 at 4x4, S175 at 8x8: 3 sigma worse) WORKS as the weight in the
    gradient: item 68 (3) now holds at 6x6 for networks. The information was in the factor; the ordinary fit read the wrong part of it.
    (3) A slope round at 8x8 becomes: direction from one lazy sweep on Born samples of stored psi_3, in the same pair product,
    preconditioned by S; step size by a short line search on the graded fixed-node energy (the length bias 0.39 does not enter).
WHAT IT DOES NOT SHOW. (i) The pair product: measured only for the networks. (ii) Away from a trained point or near the fixed-node
    optimum: at 4x4 the one-sweep direction followed to its own rest ran away or stopped early (item 68 (2)): it is a direction for
    the first steps, to be accepted by the grade each time, not a flow to follow blind. (iii) 8x8.
PREDICTION, before data, for the pair-product state of the 6x6 rung ('FN SLOPE IN FORM 6x6', same tables): one lazy sweep gives the
    in-form fixed-node slope with cosine >= 0.9 in the S metric (65%), length 0.3-0.6 of the true one. KILL of the walker-free route for
    the pair product: cosine < 0.5. To be asked with the next exchange, not in this turn. Also to ask: sigma_E^2 of stored psi_3 (76d).

## Item 78 (2026-12-15 18:12): ASTRA'S SECOND ANSWER (docs/theory/astra_growth_rule_20261215/ANSWER.md, read in full; job cj-6966e08b722c, resumed session 01a279da; the job ended on the usage limit during its last self-check, after ANSWER.md and manifest.json were written): AN EXACT GROWTH RULE; THE FIXED-NODE SLOPE IS NOT EASIER TO HOLD
(78a) THE RULE [exact; I rechecked the algebra]. For a bond b = (i,j): v = e_i - e_j, Q_b = 1 - v v^T, Delta f_b = Q_b f Q_b^T - f = v w^T + w v^T,
    w = -f v + (v^T f v) v / 2: rank <= 2. So det(M + dM) = det M [1 + tr(G dM) + ((tr G dM)^2 - tr(G dM G dM))/2] with NO remainder, and
    with every pair entry free the part of (H - E) psi outside the state and its tangent space is
        r_perp = -(1 / 4|Psi|) sum_b J_b (1 - Q_T) P D''_f[Delta f_b, Delta f_b].
    The unabsorbed correction is a sum of specific second derivatives of the pairing determinant, one per Hamiltonian bond; equivalently
    it lies in the span of the pair products with bond-transposed pairing, P D_(Q_b f Q_b^T). Selection: sequential b_k^2 / K_kk (item
    73b), a first-order criterion with no theorem on finite refitted gains (4x4: rank correlation 0.977 with the finite gain, but the
    top choice gained 0.010/site where another seed gained 0.029). A new seed enters with a free coefficient starting at zero: the
    incumbent state is kept exactly; at zero coefficient only that coefficient is an ordinary new tangent.
    WHY MY TESTS MISSED IT: products O_a O_b of projected log-derivatives (70 iii) omit the trace contraction and the signed weights of
    the projection; first-order tangents of a dressed pairing (72) are first derivatives; the residual is a second derivative along
    rank-2 directions read from f itself (not tied by displacement: the stored f has 2016 free entries).
(78b) NUMBERS [numerical, exact sums]. Restricted 4x4 pair product (four free coefficients; artificial family): all 64 bond seeds hold
    1.000 of the unstored variational residual (rank 26); two-body Jastrow 0.27; five environment pairings 0.29; a bounded factor built
    from the residual 0.71. Three growth stages, everything refitted each time: bond seeds E_FN/site -0.4555 -> -0.4652 -> -0.4903 ->
    -0.5138 (E_0 -0.5286; selected share 0.37, 0.42, 0.36 each stage: SUSTAINED); bounded factor -> -0.4835 (shares 0.71, 0.46, 0.25:
    shrinking); Jastrow -> -0.4615; environment pairing -> -0.4607 (third stage WORSENS E_FN). General unoptimised 4x6 pair product
    (276 entries, tangent rank 228, tangent share 0.937): all 96 bond seeds hold 1.000 of the rest; greedy 1 / 4 / 8 / 16 seeds hold
    0.165 / 0.441 / 0.608 / 0.766. Broken version (exchange sign flipped) fails by 0.84.
(78c) AGAINST MY REFORMULATION (item 75), for the pair product: at the restricted 4x4 variational optimum the old tangent holds 0.010 of
    the fixed-node slope; the unstored fixed-node slope is MORE concentrated on the smallest-amplitude tenth than the variational
    residual (0.88 vs 0.55); pieces hold less of it (Jastrow 0.022, environment 0.047, all bond seeds 0.48, bounded factor built from
    the slope 0.20); exact in-form descent of E_FN recovers 4.5% of the fixed-node error and runs into a zero of the guide. At 4x6
    (unoptimised): old tangent 0.17 of the slope, all bond seeds 0.05 of the rest. Astra: 25% that any cheap local block holds 20% of
    the unstored slope at 8x8. These numbers put my 6x6 predictions (a) 5-20% at its lower edge and (b) > 0.2 in doubt; the rung is
    running and decides for the real form. Forms differ: networks A / P A at 6x6 gain 40-55% along the true gradient (S169).
(78d) ON THE NOISE (items 76, B of the protocol). Agrees with 76b-c (signal = covariance with phi/psi - 1; SNR = rho sigma) and corrects
    76d-e: local-energy variance and sign-violating weight do NOT fix the slope's signal-to-noise (the same guide can sit in tangent
    spaces aligned with or orthogonal to the slope), so my bracket bounds sigma only, and rho is not derivable. Measured: SNR 0.012
    per independent sample at the restricted 4x4 optimum (7e5 samples for 10%), 1e-5..1e-4 near a fixed point (signal falls linearly
    with distance at constant noise: the E3/C15 mechanism), 1.3e-3 at 4x6. Twice-mixed along one direction: 12% bias there; the
    uncorrected mixed vector: cosine 0.984, size error 57%. Walkers (3.4e9 walker-generations, 4 chains, gate quotable): twice-mixed
    -0.345(12), forward length 400 -0.387(12), exact -0.3859. Near zeros A_d can go like 1/psi^2: no finite-variance guarantee.
WHAT I TAKE. (1) G2 has its rule: grow by pair products with bond-transposed pairing, chosen by the score, entered through a zero
    coefficient. It is derived from the unabsorbed correction, exact, and it explains records P22-P31 (11-03..11-12, 6x6: a fresh
    second / third pair product restored the stored share, 0.49 vs 0.05 and 0.49 vs 0.25) which had no derivation; P32's kill
    (Hessian along the FIT displacement holds 0.02) concerns another direction and does not bind. (2) The growth of the small form
    follows the VARIATIONAL correction after all, with the right pieces; my step-back verdict (item 75) was right that the tested
    families cannot hold it and wrong to drop the variational residual as the target for the pair product. (3) The fixed-node
    slope route stays for forms with real in-form headroom (the networks: S169, item 77), under its 6x6 tests.
    RISKS: compression (exact closure needs every bond: 256 seeds at 8x8; a fixed number of global pieces is not size consistent,
    item 71); S25 (11-17: the 8x8 two-pair-product refit failed on the log-loss gradient at rows where the pieces nearly cancel);
    whether the stored f is close to symmetric (if it were exactly invariant, P T_(gb) D_f = P T_b D_f and TWO seeds, one per bond
    type, would hold the whole step).
PREDICTION, before data, for 8x8 existing rows (psi_2, e_perp of item 74; seeds P D_(Q_b f Q_b^T) evaluated on the stored 49152 rows,
    selected on training rows, scored on the 7344 held): share of e_perp held by the best k seeds: k = 2: >= 0.3 (50%); k = 16:
    >= 0.5 (55%); all 256: 1.00 (identity; the known case). Null: 16 seeds from random symmetric rank-2 changes of f of the same norm:
    < 0.1. KILL of the rule as a cheap stored growth step: k = 64 below 0.2. If it passes, the ONE 8x8 growth round (G1): stored
    psi_3 plus k seeds (coefficients and pair matrices free), whole-state refit of the step from psi_3; stored share predicted
    0.3 + 0.7 s_k; with the round-2/3 ratio of fixed-node to variational gain (0.69, 0.78) and a full-step variational gain of
    ~0.010 (total units, from round 3: 0.0033 at share 0.22-0.31), the fixed-node gain predicted at s_16 = 0.5 is 1.5e-4 relative
    (range 0.8-2.2e-4): from 1.94e-4 to ~0.4e-4 above K. To be asked in a later turn.

## Item 79 (2026-12-15 19:22): 'FN GRADIENT IN CLASS 6x6' CLOSED (amp lead's verified statements, delta_today 12-15 19:21; runs/j1j2/ampstep_6x6/fngrad/{solve_A,solve_PA,eval_results}.json, ANALYSIS.md; job 18698612; 413 core-h)
RESULTS [numerical, 6x6 exact tables, networks A and P A, 2480-parameter tangent]:
    (1) in-class share of the true fixed-node gradient, ridge 1e-5: A 0.075, P A 0.33; rising as the ridge shrinks (1e-6: 0.096 / 0.44;
        noise-limited below): quotable as lower bounds A >= 0.1, P A >= 0.4.
    (2) exact in-class line step along -S^-1 g: removes >= 11% (A) and >= 37% (P A) of the fixed-node error (two points per line).
        E_VAR FALLS ALONG THE SAME STEP: A 83.85 -> 78.14, P A 47.42 -> 31.75 (1e-6 per site): more than the fixed-node energy falls.
    (3) all four design directions descend E_FN at small step; S-cosine with -S^-1 g: 0.97 (Lanczos factor), 0.83-0.85 (Jacobi factor).
    (4) walker-free model gradient with the Jacobi factor as weight: cosine 0.97-0.99 with the true one; with the Lanczos-form factor
        1 - tau (E_L - E): about 0 (heavy-tailed E_L at near-zero amplitudes; this is S169's surrogate and 76f (ii) again).
MY PREDICTIONS: q_g < 0.1 (60%): holds for A at the registered ridge, fails for P A; line step < 10% (55%): fails (11%, 37%);
    one-sweep cosine < 0.5: failed (item 77).
THE TERM I HAD WRONG, AND WHAT THE RESULT DOES NOT SHOW. I treated the trained networks as in-class variational optima, where the
    in-class fixed-node gradient is the fixed-node-specific part. They are not: along the fixed-node natural direction the variational
    energy falls by as much or more, and the direction has cosine 0.97 with the Lanczos-factor (variational) direction. So most of
    the 11% / 37% is ordinary variational descent that training left on the table (P A is A projected after training, never trained as
    a projected state), NOT headroom special to the fixed-node objective. The fixed-node-specific in-class headroom of the networks is
    still unmeasured; the only clean numbers are small exact forms at their variational optima: 13-35% (item 68), 4.5% (item 78).
WHAT HOLDS: the walker-free Jacobi-weighted gradient is an accurate estimate of the true fixed-node gradient at 6x6 (0.97-0.99), where
    the resolvent-free surrogate gives zero. A side fact worth its own line: the projected network's variational error falls by a third
    along ONE line step in its own class.
PREDICTION, before data (same JSONs, no new computation beyond a projection): S-cosine between the fixed-node natural direction and the
    variational natural direction: >= 0.9 for A and P A (70%); the part of the first-order fixed-node gain that survives after
    projecting out the variational natural direction: <= 20% of the total. If instead it is >= 50%, the networks have fixed-node-
    specific headroom at 6x6 and the in-form slope route moves to the front for the best network. To ask at the next exchange.

## Item 80 (2026-12-15 20:05): THE BOND-SEED RULE AT 8x8, EXISTING ROWS (amp lead's verified statements, delta_today 12-15 20:02; runs/j1j2/wsloop_8x8/r3/ep/ep_bond.json); DECISION: THE ONE GROWTH ROUND IS ASKED
RESULT [numerical, psi_2, 49152 rows, 7344 held]. Known case: the row identity of 78a holds to 4e-11, the flipped sign fails; all 256
    seeds with the O_k give 1.000. Share of e_perp held by the best k seeds (greedy b^2/K), held / train:
        k = 1: 0.038 / 0.024; 2: 0.085 / 0.045; 4: 0.153 / 0.090; 16: 0.490 / 0.256; 64: 0.649 / 0.536; 256: 0.718 / 0.746.
    Ceiling 0.72-0.75, not 1: a quarter of the stored e_perp still lies in the span of the old directions (the old-direction fit is
    overfit: train 0.75, held 0.30). Null (16 random rank-2 changes of f, three draws): held 0.005-0.039. Held above train at k = 16:
    a few heavy rows carry it; the train column is the safer read. The first 16 picks sit around sites 9-19.
    The stored f is far from lattice-invariant: |f - group average| / |f| = 0.92; symmetry-related J1 bonds differ by 35% in mean |z_b|.
AGAINST MY PREDICTIONS (item 78): k = 2 >= 0.3: FAILS (0.085); k = 16 >= 0.5: MISSES (0.49 held, 0.26 train); null < 0.1: holds;
    KILL (k = 64 < 0.2): does not fire (0.65 / 0.54). THE TERM I HAD WRONG: I expected the stored f to be close to invariant, where one
    seed per bond type holds everything. It is not (0.92), so the 128 + 128 seeds are all different and compression is gradual:
    roughly a third of what is reachable at 16 seeds, three quarters at 64. Against the cheap families (0.004, 0.03, <= 0) the seeds
    are an order of magnitude better at equal count, and the null says it is the derived direction, not the count.
    [conj, 50%] a pair function made invariant (or refitted under a penalty towards its group average) would compress far better;
    cost: the whole-state fit then has 31-like tied classes or a soft tie; not asked now.
(80a) THE EXACT STEP IS CHEAP TO EVALUATE, DEAR TO GRADE. Every seed is a rank-2 change of f, so its amplitude is a 2x2 determinant
    given the inverse of the stored one: psi + sum_j c_j (seed_j) with seeds TIED to f costs about one amplitude, and only k new
    parameters. The price is in the fixed-node grade, which needs the amplitude on all 256 neighbours of each walker: about (1 + k)
    times the single pair product (k = 256: the known N-fold cost of grading a Lanczos-step state). Rounds stack linearly in k
    instead of multiplying by N each time. [estimate, not measured; the amp lead sizes.]
(80b) ENERGY VARIANCE OF psi_3: 0.045 (total units, +-7%, from block means, independence unverified). With 76d: I >= gain^2/sigma_E^2
    = (4.3e-3)^2 / 0.045 = 4.1e-4, so sigma(phi/psi - 1) >= 0.020. No new run for a sharper number: item 78d showed the bracket does
    not fix the slope's signal-to-noise anyway.
DECISION (PI default 2 of 12-15: one run without a further yes once its prediction and the existing-data numbers are in; both are).
    ROUND 4 WITH GROWTH, 8x8: start stored psi_3; target its plain step (c = 0), as in rounds 1-3; form = the stored pair product plus
    k = 16 seeds chosen by the score on rows of psi_3, seeds tied to (or frozen at) Q_b f Q_b^T, coefficients free from zero, f free;
    whole-state refit; fixed-node grade. Null arm: the same with 16 random rank-2 seeds.
    PREDICTION (formula registered in item 78, 18:13; inputs now measured): stored share of the step 0.3 + 0.7 s_16 = 0.48-0.64
    (round 3 without growth: 0.22-0.31); graded fixed-node gain over stored psi_3: 0.9-1.5e-4 relative (inside the 0.8-2.2e-4 of
    item 78), i.e. from 1.94e-4 to 0.4-1.0e-4 above K. PASS (done-test G1, one of two rounds): gain > 3 sigma. KILL of the rule as a
    stored growth step: held-out stored share < 0.35, or gain < 3e-5. Null arm [registered in this turn, does not gate]: its gain is
    below half the seeded arm's (60%). If the share is as predicted and the fixed-node gain is not: the round-2/3 ratio of
    fixed-node to variational gain (0.69, 0.78) does not carry over to a state whose zeros have moved; that ratio is the named term.
    HOW THIS COULD BE WRONG: the score is first order and was measured at psi_2, not psi_3; heavy rows carry the held number; the sum
    of pieces nearly cancels on the rows where the step lives, which is what broke the 8x8 two-piece refit of 11-17 (S25).

ADDENDUM to item 79 (2026-12-15 20:08; amp lead's verified statement, delta_today 12-15, heading 'GROWTH ROUND 4 8x8 (b)'): at 6x6 the fixed-node natural
    direction and the variational natural direction nearly coincide for the trained networks: S-cosine 0.97 (A) and 0.97 (P A) at
    ridge 1e-5, 0.93-0.94 at 1e-6; the first-order fixed-node gain left after projecting the variational direction out is 6% (1e-5)
    and 12-13% (1e-6). Both lines of my prediction hold (>= 0.9; <= 20%). Caveat [amp lead]: the variational gradient used is the
    stored Lanczos-factor covariance, proportional to Cov(O, E_L), so this is not independent of the 0.97 of result (3).
    READING: at the trained points the fixed-node objective asks for almost the same step as ordinary training; about a tenth of the
    first-order gain is special to it. For these networks the nearer gain is plain variational descent of the state actually graded
    (the projected one), not a fixed-node-specific rule. The in-form slope route (item 75) is therefore not at the front for the
    networks either, until a network sits at its own in-class variational optimum.

ITEM 81 (2026-12-16 01:17; ROUND 4 WITH GROWTH: the seeded fit failed in the storing step; amp lead's verified statement, delta_today 12-16 01:13,
    runs/j1j2/wsloop_8x8/r4/fit_seed/loop_seed.json, job 18722231). MEASURED: own-sample local-energy variance 1.86 against 0.054 for psi_3
    (34x); variational energy -31.913(11) against -31.923 (not lower); kept share -1.6 +- 1.7; held-out infidelity rests on 2.4 effective
    rows; rows with q = |psi| / sum|terms| < 0.1 hold 16% of the weight and 60% of the fit loss; coefficients 0.006-0.17; sign
    disagreement with K unchanged. My prediction (stored share 0.48-0.64) is MISSED and the registered kill (share < 0.35) fires for
    THIS DESIGN (tied seeds, free coefficients, log-loss whole-state refit on rows drawn from the target). DECISION: no fixed-node grade
    of this state (it would measure the fit defect at ~19 H100-h-eq and miss the 2.5e-5 resolution); the null fit finishes, ungraded.
    The rule itself (78a) is not tested by this.
    (81a) [exact] Q_b = 1 - v v^T with v = e_i - e_j is the transposition of sites i and j. So a seed is the incumbent read at the
    bond-exchanged configuration, D_b(x) = +- psi_f(P_b x), and the grown form is a truncated first-order operator on the pair product:
    psi = (1 + sum_{b in S} a_b P_b) psi_f, |S| = 16 of 256 bonds. With all bonds and a_b = alpha J_b / 2 (up to the diagonal) it is the
    Lanczos step itself. Growth by this rule keeps a piece of the step explicit; it does not compress it.
    (81b) THE FAILING TERM, two candidates, both read off the form. (A) [S25] log-loss gradient d ln|psi| / d a_b = D_b / psi ~ 1/q at
    rows where the sum nearly cancels; linear region of the fit ~ q (S30). (B) the fit rows are drawn from |T|^2, the stored state is
    judged on its own samples: where T is small the truncated sum sum_b a_b psi_f(P_b x) is unconstrained and its ratio to psi_f is
    heavy-tailed (it is a partial local energy); "2.4 effective rows" is the signature (weight |psi/T|^2 on rows the target rarely
    draws). (A) is an optimiser stiffness, (B) is a coverage failure of target-drawn rows; a loss change cures only (A).
    NULL REFERENCE MISSING: T itself is a sum of 257 terms of mixed sign (that is the sign problem), so q < 0.1 on a sizeable weight may
    be normal; q must be read against T's own q before it is called a defect.
    (81c) WRONG TERM IN MY PREDICTION: I took the least-squares share of e_perp on target-drawn rows (item 80) as the stored share of a
    log-loss refit judged on its own samples. The share is a statement in the target's measure; the stored state lives in its own.
    (81d) STEP-BACK (second failure on one mechanism at 8x8: R1' of 11-17 and this; project rule 3). Without names: approximate a
    function with prescribed zeros by a sum of functions with their own zeros, fitted on samples from the target's measure, judged in
    the approximant's measure. Known form: covariate shift / supervised state fitting needs samples from both measures. With c = 0 the
    round IS descent of the variational energy in the form (S174), so the fit to a target is not needed: minimise the variational
    energy of the grown form directly on its own samples (stochastic reconfiguration from psi_3 with a = 0; the energy gradient in a_b
    at the start is the rule's score b). This changes both (A) and (B): no log of a target ratio, own-measure rows. It collides with
    B9 (variational descent raised E_FN) only in name: B9 moved a network at frozen signs; here signs move with the form, and rounds
    2-3 turned 0.69-0.78 of the variational gain into fixed-node gain.
    PREDICTIONS, existing data first (asked 12-16, heading 'GROWTH ROUND 4 8x8 DIAGNOSIS'; no new fit, no new samples):
    Q1 own-sample rows of the failed state: share of the local-energy variance on rows with q < 0.1: >= 0.7 (65%); on those rows the
       cancellation is among seeds and incumbent together, not seeds alone (55%).
    Q2 frozen-linear state (f of psi_3, 16 coefficients from the closed-form amplitude least squares of ep_bond): weight with q < 0.1
       on the pool rows <= 5% (60%). If >= 10%: cancellation is intrinsic to 16 local exchange terms and no fit rule cures it.
    Q3 [null reference, guess only] T's own weight with q < 0.1: 5-30%.
    [conj, 55%, NOT ASKED; to be asked only after Q1-Q3] direct variational minimisation of psi_3 + 16 tied seeds lowers the
    variational energy by 0.6-1.5e-4 relative with a variance not above 1.2x psi_3's; kill: gain < 3e-5 or variance > 3x.

ITEM 82 (2026-12-16 05:49; 'FN SLOPE IN FORM 6x6' closed: the pair product at 6x6, amp lead's verified statement, delta_today 12-16, four lines under
    that heading; start energies reproduced to 2e-15 per site; 4x4 controls pass and the broken versions fail). Against items 75, 77:
    (a) exact in-form line step removes 42% of the pair product's fixed-node error (39-42% over ridges 1e-4..1e-6). Predicted 5-20%:
        MISSED high, same cause as item 79: the state is not at the variational optimum of the fully projected form (variational
        energy falls 37% along the same step), so most of the 42% is variational distance, not fixed-node-specific headroom.
    (b) two-body Jastrow holds 0.027-0.035 of the unstored fixed-node slope. Predicted > 0.2: FAILED, below the 0.05 line. The joint
        kill (a < 2% AND b < 0.05) does not fire because of (a). The Jastrow is closed as a growth family for both targets (S176: 0.004).
    (c) per-sample signal-to-noise of the mixed (walker) estimate: 1.1e-6. Predicted 0.01-0.05: FAILED by four decades; KILL (< 1e-3)
        FIRES for the walker estimate of the in-form slope. WRONG TERM: item 76 bounded the noise by sigma(delta)^2 ~ I and treated
        A_d as O(1); A_d has 1/psi^2 terms at exact zeros of psi (78d), 99.5% of the second moment sits on 1e-6 of the configurations,
        and trimming gives no plateau (3.7e-4 after 8e-7 of the weight, 1.3e-3 after 4.5e-4). No cut is chosen: a cut without a
        plateau is a bias knob.
    (d) one lazy sweep, walker-free: S-cosine 0.989 with the exact in-form slope, length 0.34 (two sweeps 0.99 / 0.56; ten 0.9995 /
        0.97). Predicted >= 0.9, length 0.3-0.6: HOLDS. The walker-free direction of item 77 carries over from the networks to the
        pair product.
    READING: the fixed-node slope in a form is obtained without walkers (d), not with them (c). What it is worth is still unmeasured
    for every state we hold, because none sits at its in-form variational optimum: in all three cases the step is mostly ordinary
    variational descent (cosine 0.97 between the two natural directions).
    (82a) [exact] the walker-free gradient has no singular term in amplitude form:
        g_k = (1/2) sum_{(x,y) sign-violating} H_xy (rho_x^2 - rho_y^2) (psi_x d_k psi_y - psi_y d_k psi_x) / <phi|phi>,
    a polynomial in amplitudes and their derivatives. [conj, 60%] its sampled noise depends on the measure: drawing x from psi_x^2
    leaves a term psi_y^2 (d_k psi_x)^2 / psi_x^2 in the second moment (the same 1/psi^2 tail as (c)); drawing sign-violating bonds
    from the symmetric measure |H_xy| (psi_x^2 + psi_y^2) bounds the summand by |d_k psi| / |psi| of the larger end. Deciding equation:
    the second moment of the summand under each measure, to be derived with rho_x = (1 + (T 1)_x) / 2 written out (D contains
    V_sf(x) ~ 1/psi_x, which enters as (D - lambda)^-1, bounded). This is the next paper step for G3; no run.
    (82b) PREDICTION for the question the PI asked (does the fixed-node objective move a state beyond the endpoint of ordinary
    training): the first-order share special to the fixed-node objective is 6-13% (item 79 addendum), so the exact line step along the
    fixed-node natural direction with the variational natural direction projected out removes <= 5% of the fixed-node error for the
    pair product and for both networks at 6x6 (70%; restricted 4x4 gave 4.5%, item 78c). Kill of the fixed-node-specific route as a
    source of large gains: < 2% for all three. Above 10% for any: the route is alive and I was wrong about the projection.
    Asked on existing 6x6 tables, heading 'FN-SPECIFIC STEP 6x6', after the round-4 diagnosis.

ITEM 83 (2026-12-16 06:34; CORRECTION to item 81. The amp lead withdrew its reading, delta_today 12-16 06:33, two lines; runs/j1j2/wsloop_8x8/r4/diag/
    {diag_seed_q3q1,diag_null}.json, fit_null/loop_null.json, commit 48802692). "Broken by near-cancelling rows" and "34x the energy
    spread" do NOT hold: the own-sample variance 1.86 rests on rare rows and is 0.025 on 1024 walkers and 0.024 on psi_3 rows reweighted
    to the seeded state (psi_3: 0.054); the null arm, whose seeds stay inert (|a| <= 3e-4), shows the same tail (1.35; one row 77%).
    So item 81's verdict "the seeded fit failed in the storing step" and its decision "no grade" rested on a withdrawn statement. Both
    are WITHDRAWN. The stored share is UNMEASURED (+-1.7), not missed; the kill has not fired.
    MY PREDICTIONS on the diagnosis: Q1 (>= 0.7 of the variance at q < 0.1) FAILED: no such rows; rows with q < 0.3 carry 9-21%, rows
    the target rarely draws 5-12%. Neither candidate term of (81b) is supported. Q2 (frozen-linear state, weight with q < 0.1 <= 5%)
    HOLDS: one row of 16384. Q3 (guess 5-30%) holds: the target itself has q < 0.1 on 0.19 of its weight, median q 0.11. So q is not
    a defect marker: near-cancellation is what the step is. The first statistic was read without its null reference (the same error
    as two reversals on 12-15, this time passed on by me into a decision).
    WHAT STANDS: (81a) exact. In the seeded arm the seeds are used (|a| 0.006-0.17); in the null arm they are not (<= 3e-4): the score
    picks pieces the fit wants, random pieces are ignored. Bulk energy of the seeded state on reweighted psi_3 rows: 0.8 of the step
    (-31.9283; start -31.9230, target -31.9295), blind to rows where the seeded state is large and psi_3 small: an indication, not a
    variational energy. Frozen-linear held share at psi_3's rows: 0.13 (psi_2's rows: 0.49 held / 0.26 train).
    NOT UNDERSTOOD: the rare-row tail of the local energy in both round-4 fits (seeded and null) that psi_3 does not show at this
    sample size. It is not the seeds. Asked: the same statistic for psi_3 at equal sample size (null reference) before any reading.
    DECISION: the fixed-node grade of the seeded state runs, as registered in item 80 (predictions unchanged, NOT adjusted by the 0.8:
    gain 0.9-1.5e-4 relative; pass > 3 sigma; kill gain < 3e-5; needed sigma of the difference <= 2.5e-5). Control: the null state
    graded as the plain round-4 refit (seeds dropped if that changes no amplitude by more than 1e-3; otherwise with seeds if the cap
    allows, otherwise dropped). Registered in item 80: null gain below half the seeded arm's (60%). The grade is piloted for its
    noise first; above the 50 H100-h-eq cap it comes back to me. (81d)'s direct variational minimisation stays a conjecture, not asked.

ITEM 84 (2026-12-16 17:41; G3 paper step: the sampled noise of the walker-free slope. CORRECTS (82a): "no singular term in amplitude form" is WRONG,
    because the weight rho_x itself contains 1/psi_x. Not reviewed.)
    Notation at one configuration x: a = sum over allowed neighbours of |H_xy| |psi_y|, s = sum over sign-violating neighbours of
    |H_xy| |psi_y|, Delta = H_xx - lambda. [exact] D_x = <x|H_FN|x> >= E_FN, so Delta + V_sf(x) > 0; V_sf(x) = s / |psi_x|.
    (84a) [exact] one lazy sweep: (T 1)_x = a / (Delta |psi_x| + s), rho_x = (1 + (T 1)_x) / 2 >= 1/2, and the swept amplitude
    phi_x = rho_x psi_x stays ~ psi_x at a zero of psi with s > 0 (the true fixed-node state goes like psi_x^2 / s there).
    (84b) [exact] the contribution of x to the slope, c_x = phi_x^2 d_k V_sf(x), is BOUNDED at psi_x -> 0 for s > 0:
    c_x -> a^2 d_k psi_x / (4 s); for s -> 0 as well, |c_x| <= a^2 |d_k psi_x| / (16 Delta |psi_x|). So the exact sum is carried
    by finite terms; the zeros are not where the slope lives, they are where the sampler starves.
    (84c) [cond: amplitudes have a finite density at zero] drawn from psi^2, or from ANY measure ~ psi^2 near the zero (the swept
    state included, because rho >= 1/2), the summand goes like 1/psi_x^2 on weight psi_x^2: P(|summand| > t) ~ t^(-3/2), infinite
    variance, finite mean. This is the tail of (82c) and it explains "no plateau under trimming". The pure fixed-node measure
    (~ psi^4) gives t^(-5/2): finite variance, which is why forward walking worked in 78d and the mixed estimate did not.
    (84d) [conj, 60%] the cure is the measure, not a cut: draw x from the one-hop mixture q(x) ~ psi_x^2 + kappa sum_y |H_xy| psi_y^2
    (draw from psi^2, then hop along a bond with fixed probability), which is finite at a zero of psi with a living neighbour.
    Then c_x / q(x) is bounded for s > 0 and goes like 1/|psi_x| only on the set where psi_x and s vanish together: P ~ t^(-2),
    a logarithmic variance at worst. Cost: one local-energy-like sum per sample. Same mathematical form elsewhere: infinite-variance
    force and parameter-gradient estimators at nodes in continuum QMC, cured by a guiding measure that is finite at the node or by
    a regularised estimator (Assaraf-Caffarel forces; Attaccalite-Sorella reweighting; Pathak-Wagner regularisation) [from memory,
    not read for this item: to check before it is used].
    PREDICTION (existing 6x6 exact tables, pair product, NOT ASKED yet; behind the grade and 'FN-SPECIFIC STEP 6x6'): for the
    one-sweep walker-free slope along the natural direction, under psi^2 the top 1e-6 of configurations hold > 90% of the second
    moment and the per-sample signal-to-noise is < 1e-4; under the one-hop mixture (kappa such that half the draws hop) the top 1e-6
    hold < 10% and the per-sample signal-to-noise is >= 1e-2. Kill of (84d): signal-to-noise under the mixture < 1e-3.
    If (84d) holds, G3's account predicts its own noise and the 8x8 slope run becomes sizeable; whether it is worth running is
    decided by 'FN-SPECIFIC STEP 6x6' (how much of the slope is not ordinary training).

ITEM 85 (2026-12-16 18:26; 'FN-SPECIFIC STEP 6x6' closed, amp lead's verified statement, delta_today 12-16 under that heading; known cases reproduce
    41.9%, 10.96%, 37.12%). The fixed-node natural direction with the variational natural direction projected out (S metric), exact
    line step: removes 1.65% (ridge 1e-5) / 2.29% (ridge 1e-6) of the pair product's fixed-node error, bracketed; network A >= 0.54%,
    P A >= 1.17% (one point each, not bracketed; first-order scaling from the pair product puts them at 0.3-0.5% and 1-1.5%).
    S-cosine of the two natural directions: 0.982 (pair product), 0.975 (A), 0.980 (P A).
    AGAINST (82b): prediction <= 5% HOLDS for all three. Kill (< 2% for all three) NOT CLEAN: pair product 2.3% at ridge 1e-6.
    The 10% line is not approached. No brackets for A and P A are wanted: they cannot change the reading.
    READING [measured at 6x6, one line step, at states that are not at their variational optimum]: what the fixed-node objective
    asks for beyond ordinary training is worth about 2% of the fixed-node error per step, against 42% for the full step. The PI's
    second question (can the fixed-node objective move a state past the endpoint of ordinary training) gets: yes in sign, small in
    size. NOT MEASURED: whether repeated steps add up at an actual variational optimum, and anything at 8x8; 6x6 alone is not a
    verdict, and closing the line is the PI's call. CONSEQUENCE for the plan: the 8x8 slope run of G3 has no case now; the estimator
    account (items 76-78, 82, 84) stands as paper, and the check of (84d) drops to low priority. Variational growth (items 78-83)
    is the front.

ITEM 86 (2026-12-17 11:10; ROUND 4 WITH GROWTH PASSES its registered line. Amp lead's verified statement, delta_today 12-17 11:08, heading
    'GROWTH ROUND 4 8x8 GRADE'; grade_seed/STOP_fired_20261217_0027.txt; stop rule fired at 4.8 sigma on the two complete chains.)
    MEASURED: fixed-node energy of the stored grown state (psi_3's pair product + 16 bond-exchanged copies) minus stored psi_3:
    -1.35(22)e-4 relative to |K| (6 sigma; chain-scatter error 2.0e-5; 4 seeded chains, 2 at full length, against 12 psi_3 chains;
    chain means agree, chi2/dof 0.59; the 2.3 sigma split of the pilot was a half-length effect). Gap to K: 1.94e-4 -> 0.67e-4.
    PREDICTED (item 80, registered before the round and not adjusted): 0.9-1.5e-4; pass > 3 sigma; kill < 3e-5. PASS.
    Four stored rounds now: 3.20e-3 -> 5.56e-4 -> 2.75e-4 -> 1.94e-4 -> 0.67e-4. Round 3 (no growth) gained 0.81e-4; round 4 with
    growth gained 1.35e-4: the gain per round rose where the form had been stalling.
    NOT YET SHOWN: (i) that the seeds carry the gain. The control is the same refit with inert seeds (null arm), being graded; my
    registered line: its gain is below half of 1.35e-4 (60%). Until it is in, "growth works" reads "a grown round works".
    (ii) the variational stored share (unmeasured, +-1.7); the bulk indication was 0.8.
    (iii) two of the four seeded chains are at 55% length.
    WHAT THE MATCH DOES AND DOES NOT CONFIRM (project rule 1): the prediction was 0.7 x (stored share 0.48-0.64) x 1.9e-4 x (ratio
    0.69-0.78 from rounds 2-3) with slack; the bulk share 0.8 and the gain 1.35e-4 give a ratio near 0.9 if 0.8 is right. So the
    number landed inside the bracket with a share above and a chain I could not check: the mechanism (seeds store the part of the
    step at the zeros) is supported, the two factors are not separately confirmed.
    (86a) ROUND 5, on paper. By 78a applied to the grown form psi_4 = sum_j a_j D_j (D_0 the pair product, D_j = P_j D_0): the part
    of the next step that psi_4 cannot hold lies in the span of single exchanges P_b D_0 not yet present (240) and double exchanges
    P_b D_j built on the present seeds (16 x 256, entering with weight a_j <= 0.17). Candidates are scored as before
    (sequential b^2 / K), entering with zero coefficient. Two designs at equal total terms: SWAP (rescore all, keep the best 16:
    same cost per amplitude) and ADD (16 more: about twice the cost).
    PREDICTIONS for the pre-score on rows of psi_4 (written before it is asked):
    - held-out tangent share of the plain step in the psi_4 form: 0.25-0.45 (psi_1: 0.70, psi_2: 0.30);
    - share of the new unstored part held by the next 16 candidates (train): 0.10-0.20 (the best 16 are spent; psi_2's rows gave
      0.26 for the first 16 and 0.54 for 64); at least a quarter of the picks are double exchanges (40%, a guess);
    - plain-step variational gain available from psi_4: 0.8-1.3e-4 relative (psi_3: 1.9e-4).
    From these, round-5 fixed-node gain with ADD: 0.25-0.6e-4 relative; a 3 sigma reading then needs sigma <= 1.0e-5 on the
    difference, about four times round 4's chain count. THIS IS THE NAMED RISK: near K the small network's rounds shrink below
    what one grade resolves at round-4 cost. If the pre-score gives a next-16 share below 0.08 or an available step below 0.5e-4,
    a fifth round in the small network is not the right test of "sustained", and the transfer to the best network is.

ITEM 87 (2026-12-17 18:23; ROUND 4 control: the seeds carry most of the gain. Amp lead's verified statement, delta_today, heading
    'GROWTH ROUND 4 8x8 GRADE', final with controls; recomputed from raw blocks; relative to |K|, each against 12 psi_3 chains.)
    seeded (16 bond-exchanged copies):      -1.33(20)e-4, 6.5 sigma, four full chains, chi2/dof 1.0 (supersedes 1.35(22) of item 86)
    null with its 16 random pieces:          -0.35(16)e-4
    null refit with the pieces dropped:      -0.45(19)e-4
    seeded minus null: 0.98(26)e-4 (3.8 sigma) with pieces, 0.88e-4 (3.2 sigma) against the plain refit.
    REGISTERED LINE (item 80: null gain below half the seeded arm's, 60%): HOLDS for both nulls (0.26 and 0.34 of the seeded gain).
    READING: of the round's 1.33e-4, about 0.9e-4 is carried by the rule's pieces and about 0.4e-4 (2.4 sigma, not resolved) by one
    more plain refit. Round 3's plain gain was 0.81e-4; a plain round 4 gains about half of that: the plain form keeps decaying,
    the grown one does not. Item 86's caveat (i) is closed at 3.2-3.8 sigma. Open: (ii) the variational stored share, with the
    pre-score; a second grown round.

ITEM 88 (2026-12-17 18:29; the PI's question, relayed by the amp lead (delta_today 12-17 18:28): can a continuous deformation of the pairing f alone
    hold the correction, without added terms? And the PI's goal: reach 1e-5 of the best network, then beat it, "but before that we
    need to understand the difficulties and how they behave".)
    (88a) [exact] what one pair product can and cannot hold of one exchange. The amplitude is det F(x), F = f restricted to (up sites,
    down sites). Exchanging an up site i with a down site j replaces one ROW and one COLUMN of F (parallel spins: no change). The
    determinant is linear in a row and linear in a column, so
        det F(P_b x) - det F(x) = [row change alone] + [column change alone] + [row and column together],
    the first two are first derivatives of det F with respect to f (a deformation of f holds them exactly, to first order), the third
    is a 2x2 minor times a cofactor: second order in the change of f, and not a derivative of det F in any direction of f. This is
    78a in words: the expansion stops at second order, and the unstored part is the cross term. So: an infinitesimal deformation of
    f holds the "one site moves" part of every exchange and none of the "both sites move at once" part.
    (88b) [conj, 55%] a FINITE deformation is not covered by (88a) (the two-piece storage of 11-12 was a nonlinear finite move, P32).
    What the data say so far: tangent share of the step 0.70 -> 0.30 (psi_1 -> psi_2); plain rounds gain 0.81e-4 (round 3) and
    0.35-0.45e-4 (round 4, not resolved): a decaying series. If it is geometric with ratio ~0.5, f alone from psi_3 gains about
    0.4-0.8e-4 in total and stops near 1.1-1.5e-4 above K; the grown round is already at 0.67e-4. So f alone does not reach where
    16 copies reached in one round, but it is not exhausted to zero either.
    (88c) EXISTING-DATA CHECK proposed by the amp lead, taken up: track the stored state across rounds. PREDICTIONS written first:
    - infidelity between consecutive stored plain states on a common pool falls with the gain: I(psi_2, psi_3) / I(psi_1, psi_2) in
      0.2-0.5, and I(psi_3, plain psi_4) / I(psi_2, psi_3) in 0.3-0.7 (60%): "converging";
    - the raw step norm of f need not fall (f has redundant directions: the stored f is 0.92 from lattice-invariant), so a flat raw
      norm with falling infidelity reads as drift along redundant directions, NOT as "stuck";
    - successive steps in the S metric are not strongly aligned: cosine below 0.5 (55%). Above 0.7 with a constant gain per unit
      step would mean a long straight valley: then f alone can do more with larger or more steps, and (88b) is wrong.
    WHAT IT DECIDES: "form exhausted" (converging, unaligned) keeps growth as the only route to 1e-5 in this form; "long valley"
    (aligned) asks for direct variational minimisation of the single pair product before any further growth.
    (88d) THE DIFFICULTIES AS THEY NOW STAND, toward 1e-5 (for the PI's "understand how they behave"): (1) the missing part of
    each step is the two-site cross term at the zeros; it is high-dimensional (16 of 256 pieces hold a quarter to a half); (2) the
    cost per amplitude grows with the number of pieces kept (17x at 16); (3) each round's gain shrinks as the state approaches K,
    and the grade resolves about 2e-5 per 23 H100-h-eq, so rounds below 0.5e-4 need four times the measurement; (4) the reference
    K is itself a network plus one step: within 1e-5 of it the small network would have to hold what that step holds.
    How (1)-(3) scale with the number of pieces is what the round-5 pre-score measures.

ITEM 89 (2026-12-17 18:32; the PI's second question, relayed by the amp lead 12-17: more determinants are not trusted without understanding how the
    lost part r behaves (limit is structure, not size; Westerhout et al. 2020, Bukov-Schmitt-Dupont 2021). Is r at the nodes? local?
    a sum or a product? how does the lost share change from 6x6 to 8x8? Round 5 is HELD until this is answered. Not reviewed.)
    (89a) [exact, matrix determinant lemma] one exchange on bond b = (i up, j down) is a rank-2 change of F: one row (the up electron
    hops i -> j) and one column (the down electron hops j -> i). With the 2x2 matrix M_b(x) = V^T F^-1 U of the two changes,
        det F(P_b x) / det F(x) = det(1 + M_b) = 1 + (a_b + d_b) + (a_b d_b - b_b c_b),
    a_b = relative amplitude change if only the up electron hops, d_b = if only the down electron hops, b_b, c_b the mixed
    contractions. The pair product holds a_b + d_b (item 88a). THE LOST PART of the step, per bond, is
        kappa_b(x) = a_b d_b - b_b c_b:   r(x) / psi(x) = sum_b J_b kappa_b(x)   (before projecting the tangent out).
    In words: r is a SUM over bonds; each term is the CONNECTED PRODUCT of two single hops, i.e. the correlated double hop that
    makes the exchange. This is singles versus doubles: a determinant's tangent is its single excitations (Thouless), H psi also
    contains doubles, and the doubles are what no orbital change holds.
    (89b) [exact] nodes: a, b, c, d each carry one factor F^-1 ~ 1/psi, so kappa_b ~ 1/psi^2 times a 2x2 minor, r ~ minor / psi:
    r is finite where psi vanishes and r/psi diverges there. Measured: 0.66 of the weight of e_perp on the 10% smallest-|psi|^2 rows.
    (89c) sum or product. To first order in the step: a sum, exactly. But a sum of k doubles is linear configuration interaction, and
    that form is NOT size-consistent: two distant regions each needing their own double need the product of the two, which a sum
    holds only by listing it (double exchanges, 16 x 256 candidates in round 5). FOUNDATIONS F2 already holds the published
    behaviour for sums of determinants: missing energy ~ n^-x, x 0.3-0.6, and 3-11 times larger at 8x8 than at 6x6 at fixed n.
    So the PI's worry is the known failure mode of what round 4 did; round 4 shows the rule finds the right pieces, not that
    listing them scales.
    (89d) [conj, 50%] the size-consistent container is ONE determinant whose pairing depends on the configuration (a backflow):
    F_eff(x) = F + sum over antiparallel bonds of (t_b R_b + s_b C_b + t_b s_b X_b), R_b the row change, C_b the column change,
    X_b the corner. Its expansion is 1 + sum_b (t_b a_b + s_b d_b) + sum_b t_b s_b kappa_b + products over different bonds:
    the kappa_b appear with coefficient t_b s_b, and all products of different bonds come for free, at the cost of one determinant.
    The lost part enters BILINEARLY: at t = s = 0 its gradient vanishes. Two consequences for the records, both hypotheses:
    the first-order score of the environment-dressed pairing (0.03, S176) could not see it; and "PP + 3x3 backflow, no gain in
    400 SR steps" at 6x6 (G4, C11) is what a start at zero backflow amplitude gives at a saddle. Neither record is overturned
    by this; both were taken under a condition (zero-amplitude start, first order) that the mechanism says is blind.
    DECIDING EQUATIONS, on paper next: (i) with t_b s_b = alpha J_b and the linear terms returned to f, the residual of
    F_eff against the step at second order (which inter-bond products are right, which are spurious); (ii) the sign and size of
    kappa_b's coefficient needed, and whether one (t, s) pair per bond class (J1, J2) suffices by symmetry.
    (89e) MEASUREMENTS on existing stored states and rows (asked, heading 'LOST PART ANATOMY', predictions written here first):
    A. nodes: share of |r|^2 weight by decile of |psi|^2 at psi_3 and psi_4. Prediction: psi_3 as psi_2 (0.6-0.7 in the lowest
       decile); psi_4 lower (0.4-0.6), because the copies moved the zeros.
    B. locality: correlation of kappa_b(x) and kappa_b'(x) over rows against bond distance. Prediction: falls below 0.1 beyond
       two lattice spacings (65%). And how much of kappa_b is explained by the spins within distance 2 of the bond: below 0.3
       (F^-1 is not local; consistent with the failed Jastrow and product families).
    C. sum or product: Var(sum_b J_b kappa_b) against sum_b Var(J_b kappa_b), and the same for distant halves of the lattice.
       Prediction: the two halves are nearly independent (correlation below 0.2), which is the condition under which a product
       form is the natural container.
    D. size: at 6x6 (exact tables, pair product) and 8x8, the tangent share of the step and the number of bond pieces needed to
       hold half of the lost part, as a fraction of the bonds. Prediction: tangent share intensive (equal within 0.1 at a
       comparable stage); pieces for half scale with the number of bonds: 64 of 256 at 8x8 -> 30-45 of 144 at 6x6.
    If D shows the fraction constant, linear growth costs a fixed fraction of the full step per round at every size: it cannot be
    the route to 10x10 and beyond, and (89d) or its like is needed. If the needed fraction falls with size, I am wrong and growth
    scales.

ITEM 90 (2026-12-17 18:59; the PI's friend's proposal, PI message verbatim in PLAN: per round, v_k = -(H - E_k) psi_k, r_k = (1 - P_T) v_k, construct a
    backflow h_k(x) to capture r_k, reoptimise; f_ij^(k)(x) = f_ij^(0) + sum_l lambda_ij^(l) h_ij^(l)(x). Not reviewed.)
    Steps 1, 2, 4 are the loop as run (items 65-87). All the content is step 3. [exact] a configuration-dependent change of the
    pairing enters the amplitude at first order as  delta psi / psi = sum_ij lambda_ij h_ij(x) (F^-1)_ji(x): ONE factor F^-1, one hop.
    The lost part is kappa_b = a_b d_b - b_b c_b: TWO factors F^-1 (89a). So:
    (i) h a function of nearby spins, entering linearly: holds only what a sum of single hops with local coefficients holds.
        Measured: 0.03 (S176). This reading of step 3 fails.
    (ii) h carrying the partner hop's amplitude (h ~ d_b(x) R_b, a_b(x) C_b, with the mixed terms): first order then holds kappa_b
        exactly; cost: the inverse is already in hand. The "function" is not free: it is fixed by f and the bond.
    (iii) h local, but row and column dressings both, entering as a product t_b s_b (89d): kappa_b at second order, and then the
        step fixes the coefficient: t_b s_b = alpha J_b. In this sense "Lanczos determines the backflow" is literal: the first
        dressing has no function to learn, only one amplitude per bond class.
    VERDICT: sound as a programme and the same family as 89d; incomplete at step 3, where the linear-local reading is refuted by
    our own number. What is to be derived: the residual of (ii) and (iii) against the step beyond the per-bond terms (89d's
    deciding equations); sent to review with the running consult.

ITEM 91 (2026-12-17 19:00; independent review of items 89-90: docs/theory/astra_lost_part_20261217/ANSWER.md, read in full; job cj-ff26da5d5f73; exact
    3x4 and 4x4 enumerations, known cases pass, broken versions fail. CORRECTS items 89 and 90 and what I told the PI at 18:35.)
    CORRECTIONS TO MY ITEMS:
    - 89a: the determinant lemma is right; "r/psi = sum_b J_b kappa_b" is NOT the lost part: factor -1/2, ordering sign, symmetry
      projection and above all the tangent projection are missing. "The pair product holds none of the cross term" is WRONG: the raw
      curvature can be mostly tangent (96.9% in a 3x4 counterexample). The singles/doubles picture is an analogy, not a decomposition.
    - 89b: the double pole cancels [exact: D det(M) = D''/2 is a polynomial]; r is finite at a zero, r/psi has a simple pole.
    - 89c: the first step is a sum [exact]; a fixed truncation fails fragment factorisation [exact], and so does the truncated
      Lanczos step itself. F2's "3-11 times" is for Hubbard Slater determinants; it is NOT a number for this problem. I quoted it
      to the PI as if it applied: to correct.
    - 89d: NOT established, and its simplest form is refuted. (i) with t, s ~ sqrt(alpha) the unwanted terms between different
      bonds come at the same order as the wanted same-bond terms [exact]; (ii) the coefficients t_b s_c form a rank-one matrix,
      the wanted ones a diagonal; (iii) the natural spin-conditioned dressing f_eff = f + sum_b theta_b A_b(x) Delta_b,
      A_b = (1 - sigma_i sigma_j)/2, reduces EXACTLY to a Jastrow at first order (its eq. 19); (iv) my reading of G4/C11 as a
      zero-start saddle is wrong: that implementation is linear in its backflow arrays (ansatz/code/cx_c1fit.py l.178-195). The
      records G4, C11, S176 stand as they were.
    - 90: reading (iii) falls with 89d. Reading (i) stays refuted. Reading (ii) (dressing that carries the partner hop) is not
      examined by the review; it is closest to its "tied exchange sum".
    WHAT THE REVIEW ADDS:
    (91a) [exact] cost: all bond copies of ONE pairing share the inverse; each exchanged ratio is a 2x2 (two exchanges: 4x4)
      determinant of precomputed contractions. A tied sum of K copies costs O(N^3 + K), not K determinants. The measured 17x is
      the implementation's, not a law.
    (91b) the compact family chi(f, beta) = [1 + beta (H - E_a)] D_f, f and beta refitted each round, nothing appended: holds the
      whole lost part at entry [exact], keeps the incumbent and the singlet. Exact small cases, four stored rounds: stored share
      1.00, 0.97, 0.87, 0.69 (4x4); fixed-node error removed after four rounds: 62% (4x4, -0.525608 -> -0.527485, ground -0.528620),
      against 1.8% for the plain pair product and 0.8% for the dressing of (iii). It is not size-consistent and its share decays:
      a finite-round tool. Its next-step closure needs two-exchange amplitudes.
    (91c) individual bonds versus collective modes: greedy pieces for half the lost part 12-22 of 48-64 bonds, but one or two
      collective modes (each using many bonds) hold half. The piece count is not the dimension of the problem.
    (91d) [exact] on a singlet, P_(S=0) sigma^z_i sigma^z_j psi = (4/3) S_i.S_j psi: a fully spin-projected two-body Jastrow holds
      the whole first-order step; the projection is what costs.
    (91e) no cheap size-consistent container is established by anyone here; none is ruled out beyond the specific construction.
    MY READING: the PI's instinct (structure, not size) is right and my one-determinant guess was the wrong structure. Two exact
    facts now organise the question: the lost part is ONE vector that the tied Lanczos factor holds at a cost of one determinant
    plus contractions (91a-b), and what no known cheap form supplies is its products across distant regions (89c). The next paper
    step is not another container guess but the review's item 3: the next-step tangent share of chi(f, beta), which says how many
    rounds one tied factor lasts at 6x6 and 8x8.

ITEM 92 (2026-12-17 19:07; the PI's objection to item 91, verbatim in PLAN: "but this is not adaptive backflow". CONCEDED: the review tested ONE fixed
    dressing (antiparallel indicator times the bond's own pairing change). The proposal is to CHOOSE h from the lost part. Not reviewed.)
    (92a) [exact] the adaptive condition at first order. For f_eff(x) = f + lambda h(x):
        delta psi(x) = lambda psi(x) sum_ij h_ij(x) (F^-1)_ji(x) = lambda sum_ij h_ij(x) dpsi/df_ij (x).
    "h captures r" means sum_ij h_ij(x) dpsi/df_ij(x) = r(x): ONE linear equation per configuration for many unknowns h_ij(x). A
    solution always exists (even h = (r / n psi) F, a scalar factor). So existence is not the question; the question is which
    solutions are CHEAP functions of x. Two classes:
    (92b) CLASS A, h from nearby spins: h_ij(x) = sum_m c_ij,m phi_m(x), phi_m products of a few spins near i and j. Its first-order
    reach is the span of { phi_m(x) dpsi/df_ij(x) }: local feature times pairing derivative. "Lanczos determines the backflow" is
    then literal and computable: score every (feature, pair) column against r on stored rows and add the best, exactly as the bond
    copies were scored. What we hold on this class: one member reduces to a Jastrow [exact, review eq. 19]; one tied feature set
    scored 0.03 at the level of its null (S176); the generic 3x3 backflow gave no gain in VMC (G4, C11). None of these is the
    adaptive selection. UNMEASURED.
    (92c) CLASS B, h that depends on x through the determinant's own inverse (the "background" is the state itself): h_b(x) built
    from the partner hop's contractions. Then the equation of (92a) is solved by construction, each bond with its own coefficient
    (no rank-one tie, unlike 89d), and at first order the form equals the tied Lanczos factor of 91b. It differs beyond first
    order: det(F + sum_b lambda_b h_b) = psi [1 + sum_b lambda_b t_b + sum_(b<c) lambda_b lambda_c (t_b t_c - tr(F^-1 h_b F^-1 h_c))
    + ...], i.e. the products of the corrections on different bonds come with it, which is what the tied factor lacks (89c).
    [conj, 40%] that the connected remainder tr(F^-1 h_b F^-1 h_c) is small for distant bonds and that h can be written with
    cofactors so that it stays finite at the zeros. Cost: a second determinant per amplitude and no cheap neighbour updates.
    TO DERIVE: h_b in cofactor form; the second-order remainder against the reviewer's eq. 11.
    (92d) THE PI'S HYPOTHESIS IS TESTED FIRST. Existing rows, no training, heading 'ADAPTIVE BACKFLOW SCORE': dictionary of columns
    phi_m(x) dpsi/df_ij(x) with phi_m in {one spin, product of two spins} within distance 2 of i or j; greedy selection against
    the lost vector (built as in the review's section 6, old tangent and Jastrow projected out jointly); held-out share for
    16, 64, 256 columns; null: the same number of random feature-pair columns; reference: bond copies (0.26-0.49 at 16,
    0.54-0.65 at 64). PREDICTION: 64 selected columns hold 0.05-0.20 held-out (55%); they stay below a third of what 64 bond
    copies hold (65%). KILL of class A as the container: below 0.10 at 256 columns. ALIVE: at or above half of the bond copies'
    share at equal count; then the adaptive backflow is the size-consistent route and gets a stored round.

ITEM 93 (2026-12-17 19:10; CLASS B of item 92 derived on paper: a backflow fixed by the exchange itself. NOT REVIEWED; sent for an exact small-case
    check before it is told to anyone as more than a derivation. Notation of the review: Delta F_b = U_b V_b^T (rank <= 2),
    M_b = V_b^T F^-1 U_b (2x2), exchange ratio 1 + tr M_b + det M_b; the curvature term is det M_b.)
    (93a) [exact] a dressing on the bond's own support, h_b = U_b N V_b^T with a 2x2 matrix N, gives
        det(F + lambda h_b) / det F = det(1 + lambda N M_b) = 1 + lambda tr(N M_b) + lambda^2 det N det M_b.
    N = adj(M_b)/2 gives (1 + lambda det M_b / 2)^2: a perfect square, it can never move a zero. USELESS, and instructive.
    N = e_1 e_1^T adj(M_b) (rank one, det N = 0) gives EXACTLY 1 + lambda det M_b at all orders: the curvature term alone, with
    its sign changes. This h_b is a rank-one row change, h_b = u_b vt_b(x)^T, u_b = U_b e_1, vt_b^T = e_1^T adj(M_b) V_b^T: the up
    electron's row is shifted by the bond's pairing change weighted with the partner's contractions (M_22, -M_12). It is the
    "background-dependent delta f" with no free function: the exchange fixes it.
    (93b) [exact, determinant lemma] all bonds at once, each with its own coefficient:
        psi_B(x) = det( F + sum_b lambda_b u_b vt_b^T ) = psi(x) det( delta_bc + lambda_b G_bc(x) ),  G_bc = vt_b^T F^-1 u_c,  G_bb = det M_b.
    Expansion: 1 + sum_b lambda_b det M_b + sum_(b<c) lambda_b lambda_c (G_bb G_cc - G_bc G_cb) + ...
    - first order: the whole curvature sum with independent coefficients; with lambda_b ~ alpha J_b it is the lost part of the
      step (entry capture 1, as the tied factor), and the incumbent is kept at lambda = 0;
    - two bonds sharing the moved row: the 2x2 minor vanishes identically (the same spin is not exchanged twice);
    - independent fragments: G is block diagonal, so psi_B factorises [exact]: the property the tied factor lacks (89c);
    - it changes sign where det(1 + Lambda G) does: zeros can move.
    (93c) [cond: simple zero of det F; sketch] at a zero, F^-1 ~ w z^T / psi; adj(M_b) annihilates the singular part of M_b, so
    vt_b^T w is regular, G is (rank one)/psi + regular, and psi det(1 + Lambda G) stays finite. To be checked numerically.
    (93d) cost: one inverse, the vt_b for the antiparallel bonds, one more n x n determinant: about two determinants per amplitude.
    A neighbour changes F by rank two but all vt_b change with F^-1: a full sweep is O(B n^3), one power of N above the plain
    pair product.
    (93e) what is NOT shown: that the higher-order terms are the useful ones beyond fragments; total-spin and lattice symmetry of
    psi_B (the row choice e_1 breaks the up/down symmetry; the column version and their symmetrisation exist); stability of
    refitting f and lambda over rounds; anything at 6x6 or 8x8.
    PREDICTIONS for the exact small-case check (written before it is asked): (i) the three identities hold to roundoff; (ii)
    first-order capture of the lost part 1.000 with lambda_b ~ J_b per bond class; (iii) four stored rounds at 4x4, refitting f
    and the two lambdas: fixed-node error removed at least as much as the tied factor's 62% (50%); stored share decays more slowly
    than 1.00 / 0.97 / 0.87 / 0.69 (45%). KILL: (iii) below the plain pair product's 2%, or (93c) fails (singular amplitudes).

ITEM 94 (2026-12-17 19:13; CLASS B (item 93) KILLED by my own identity check, before any review. Toy: random 6x6 F, random rank-two bonds, 60-digit
    arithmetic near a simple zero; docs/theory/astra_lost_part_20261217/classb_toy_fnlead.py, under a minute. The reviewer's job
    cj-a74c17d99f98 stopped at its usage limit after writing only a stub (ANSWER_CLASS_B.md); not retried.)
    HOLD [checked to 1e-15]: (93a) single bond exactly 1 + lambda det M_b; the adj/2 choice is a perfect square; (93b) the
    determinant-over-bonds formula.
    FAILS: (93c). As det F -> 0 (values -1.4e-1, -1.4e-3, -1.4e-5, -1.4e-7) the amplitude psi_B stays finite for ONE bond (11.25),
    grows like 1/det F for TWO bonds (-3.5e3, -3.7e5, -3.7e7, -3.7e9) and like 1/det F^2 for THREE. My registered kill (singular
    amplitudes) fires. WRONG TERM in my sketch: I took G to be (rank one)/psi + regular; vt_b contains adj(M_b), itself ~ 1/psi
    off the cancelling direction, so G_bc for b != c carries 1/psi^2 and the products of simple poles are not cancelled.
    (94a) WHY, in one line [exact]: det(F + U Lambda V^T) is a polynomial in F only if Lambda does not contain F^-1; every term
    of its expansion is then a minor of V^T F^-1 U times det F, and minors of an inverse have simple poles only. A dressing that
    contains F^-1 leaves the polynomial ring, and each correction brings its own pole on the SAME surface det F = 0.
    (94b) THE STRUCTURAL OBSTACLE, as I now read it [conj, 60%, to be reviewed]: for one determinant with a configuration-dependent
    pairing the three wishes exclude each other:
      (1) finite at the zeros of psi          <=> the dressing is free of F^-1 (spin features only: class A);
      (2) the lost part at FIRST order with a free coefficient per bond   <=> the dressing contains F^-1 (class B) or the
          pieces are listed (tied factor, bond copies);
      (3) products over distant bonds for free   <=> one determinant (or an exponential).
    Tied factor: (1) and (2), not (3). Class B: (2) and (3), not (1). Class A: (1) and (3), and (2) only as far as spin
    features times single-hop derivatives reach, which is what 'ADAPTIVE BACKFLOW SCORE' measures. The root: the zeros of a
    determinant are ONE global surface, while a product form needs each local correction to carry its own zero. For independent
    fragments the surface factorises and there is no conflict; in a connected system it does not.
    CONSEQUENCE: the PI's friend's proposal (class A, selected) is the only finite one-determinant route left standing; its
    first-order score decides whether it is a route at all. If it fails, the lost part can be held at first order only by
    listing (tied factor), and size-consistency has to come from somewhere else than the pairing.

ITEM 95 (2026-12-17 19:17; arXiv:2612.11302, Liu and Zhang, "Propagator Backflow", sent by the PI. READ: the letter's main text in full (HTML v1);
    the supplement [their ref. 52] NOT read. Not reviewed. PI's point, verbatim in PLAN: they do not repackage the literature,
    they derive the technique the problem asks for.)
    (95a) THEIR CONSTRUCTION [their eqs. 2-6]. Hubbard model H = K + U sum n_up n_dn. For the configuration x being evaluated,
    replace the interaction by the one-body Hartree field of x itself: h_x = K + U sum_i (n^x_i,dn n_i,up + n^x_i,up n_i,dn - ...).
    Then <x| e^(-tau h_x) |Phi_0> is ONE determinant with x-dependent orbitals, and because H - h_x vanishes on x and on every
    configuration one hop away, it equals the exact <x| e^(-tau H) |Phi_0> through second order in tau. Working form:
        Psi(x) = J(x) <x| e^(-tau K/2) e^(-V[x]) e^(-tau K/2) |Phi_0>,
    a diagonal gate conditioned on x between two x-independent hopping gates; V a learned LOCAL function of the environment,
    shared by all sites. At tau = 0 the gate is a Jastrow factor [their statement]. Accuracy reported: 0.10-0.26% from exact at
    half filling, 0.4-0.9% from the best variational energies at doping 1/8.
    (95b) WHAT IT SHOWS ABOUT MY FRAMING. In electron language an exchange IS hop, weight, hop: the up electron hops onto the
    neighbour (a doubly occupied site relative to x), the conditioned gate weights that intermediate state, the down electron hops
    back. My "lost part = correlated double hop" (89a) is, in that form, not lost: it is the tau^2 term of one determinant. It is
    finite at the zeros (no inverse in the dressing) and gives products for free: the third row of the table in 94b, reached
    through a SANDWICH, not through an additive change of the projected pairing. My table's "as far as spin patterns reach" was
    measured in the wrong place: at tau = 0 the conditioned gate is a Jastrow (their statement; our 0.004 and the reviewer's eq. 19
    agree), and the exchange content exists only at second order in tau or at finite tau.
    (95c) [mine, exact as algebra, unreviewed] the same form for our spin model. Gaussian gates map a pair product to a pair
    product: with A = e^(-tau K/2), K the hopping with t_1 on J_1 bonds and t_2 on J_2 bonds, f~ = A f A^T, and weights
    w_k = 1 if the electron sits on a site where x has the same spin, e^(-u) if x has the opposite spin there,
        F_eff(x)[i, j] = sum_kl A_ik w_k(x) f~_kl w_l(x) A_jl      (i an up site of x, j a down site).
    Small tau: hops between like sites are row operations (no change); hops from an unlike neighbour are exactly my row and
    column changes R_b, C_b of 89d with t_b = s_b = -(tau/2) t_b e^(-u), and the tau^2 corner is the exchanged element f_ji. So
    propagator backflow for spins IS the 89d form with tied coefficients, and the reviewer's objection applies to it verbatim:
    at order tau^2 the same-bond terms (the wanted curvature, weight t_b^2) come with all pairs of different bonds (weight
    t_b t_c). In the Hubbard propagation those pairs are physical (K^2); whether they help or hurt as a step from OUR projected
    pair product is not known. With t_b^2 ~ J_b the same-bond part is the Lanczos curvature sum.
    (95d) WHAT IT DOES NOT GIVE US. (i) It is a Hubbard result; for the frustrated spin model the parent is a two-hopping model
    with t_2/t_1 = sqrt(1/2) read at one electron per site, to be derived, not assumed. (ii) Their accuracy is 1e-3 to 1e-2
    relative; we work at 1e-4 to 1e-5. As a state of its own it is two orders away from our regime; its possible use is as the
    container of the lost part on top of our pair product (their own outlook names the pair product with free pair function).
    (iii) The incumbent is a first-order-blind point of the form (tau = 0): entry is at second order in tau.
    (95e) THE TEST THAT FOLLOWS (existing rows, no training; replaces nothing, added to 'ADAPTIVE BACKFLOW SCORE'): the curvature
    column c(x) = d^2/dtau^2 [eta(x) det F_eff(x; tau, u)] at tau = 0, all mixed terms included (the reviewer's demand), and its
    environment-conditioned versions (the weight of the intermediate site times a local spin feature, shared over sites), old
    tangent and Jastrow projected out jointly; share of the lost vector of psi_3 held. PREDICTION (weak, written first): the single
    column holds below 0.10 (55%: pairs of different bonds outnumber same-bond terms); with up to 50 shared local features
    0.10-0.30 (50%). KILL of the sandwich as an ENTRY container: below 0.10 with 50 features. A pass at or above half the bond
    copies' share at 64 would make it the first form with all three properties of 94b. LIMIT: a low entry score does not judge
    the fully optimised state at finite tau, which is how the paper's numbers were obtained.

ADDENDUM to item 95 (2026-12-17 19:23; supplement of arXiv:2612.11302, read through the wiki source page sources/liu2026propagator.md, ingest commits
    e55054a, e3fd066 in the second-brain repo; the worker's two recomputed numbers agree with the paper; I read the page's sections
    on the zero-time limit, cost and optimiser, not the original supplement pages):
    - zero time [their SM II.B]: Psi = J e^(-V_x(x)) Phi_0, the onsite and quadratic levels are Jastrow factors J already contains,
      a network gives a neural Jastrow; "any gain beyond J comes from the propagation". Confirms 95b/95d(iii).
    - cost [SM III.A]: a local move changes the fields on a set of sites fixed by the conditioning range; the determinant update
      has rank (replaced rows + changed fields), independent of lattice size. No timings and no cost formula are given. So the
      neighbour sweep is not the O(B n^3) I charged class B with; it stays a low-rank update.
    - optimisation: all parameters by stochastic reconfiguration from tau t = 0.4, u = 1, i.e. from FINITE propagation time, not
      perturbatively from tau = 0; tau and u are independent. Their numbers therefore say nothing about entry from a stored state,
      which is our use; and our entry score (95e) says nothing about their optimised state. The two questions are separate.

ITEM 96 (2026-12-18 01:19; 'LOST PART ANATOMY' read against 89e. Source: amp lead's statement and delta_today line of 12-18 01:18; runs/j1j2/wsloop_8x8/anatomy,
    jobs 18756380 (gate PASS) and 18761368, code e980daa5; item-91 definitions, 5-fold held-out; known cases pass, broken version fails. I have not
    opened the run folder (point 11).)
    A. NODES. Lowest decile of |psi|^2 holds 0.79(2) of |r|^2 at 8x8, 0.86(2) at 6x6; psi_4 0.74(7) against psi_3 0.78 on the same rows.
       MY PREDICTION FAILS twice: psi_3 is above 0.6-0.7, and growth did NOT move the share (predicted 0.4-0.6).
    B. LOCALITY. Spin patch explains ~0 of the seed-frame pieces (predicted below 0.3: HOLDS). Correlation between bonds 0.05-0.09 out to
       distance 3 (predicted below 0.1 beyond 2: holds, with a floor that does not decay).
    C. SUM OR PRODUCT. Distant strips correlate 0.24-0.34 at 8x8, 0.10 at 6x6. MY PREDICTION (below 0.2, "product is the natural
       container") FAILS at 8x8, and the correlation GROWS with size. In the physical-bond frame the single exchange amplitudes cancel to 5e-4.
    D. SIZE. Pieces for half of r as a fraction of the bonds, 6x6 -> 8x8: collective modes 0.10 -> 0.07 (ridge 1e-2), 0.061 -> 0.048
       (1e-8), falling at every ridge; single bonds not robust (0.20 -> 0.15, 0.14 -> 0.11, but 0.14 -> 0.18(6), 0.24 -> 0.23). MY
       PREDICTION (constant fraction 0.25) fails for modes; for single bonds undecided. In COUNTS (144 and 256 bonds): modes 14 -> 18
       and 9 -> 12, ratio 1.3-1.4, against 1.78 for the number of sites and 1.33 for the linear size [two sizes: a hint, not a law].
       Tangent share at 8x8: 0.05(8) held out against 0.65 on train: UNRESOLVED (overfit); 6x6 0.30 sampled against 0.47 exact.
    READING [mine]:
    (96a) the lost part is a COLLECTIVE object: few modes, each spread over all bonds, long-ranged (B floor, C growing with size,
          strong cancellation of single bonds). It is not a sum of independent local corrections, so 89e-C's premise for a product
          form is not met at these sizes. This agrees with the reviewer's 4x4 finding (91c) and now holds at 6x6 and 8x8.
    (96b) CAVEAT, null reference missing: with the tangent share unresolved at 8x8, "r" on held-out rows is close to the whole
          step. Any (H - E) psi is large relative to psi where psi is small, so "0.8 at the nodes" may be generic. To be asked: the same
          decile share and strip correlation for the full step and for the held part. PREDICTION written first: full step
          0.6-0.8 in the lowest decile (60%: mostly generic); the node statement is specific to the lost part only if the held
          part is below 0.5.
    (96c) CONSEQUENCE for growth [design, not yet asked]: seed COLLECTIVE MODES, not single bonds. A mode is a fixed sum over all
          bonds of exchanged copies; with the shared inverse (91a) it costs the same as one bond. Same pieces, 2-2.5x the share.
    (96d) CONSEQUENCE for the PI's friend's backflow: B says nearby spins carry no information about the pieces. That is the
          input class A selects from; my prediction of a low score (92d) is strengthened, but the score, not B, decides it.

ITEM 97 (2026-12-18 01:28; NULL REFERENCES for item 96; amp lead's statement, null_modes_{8x8,6x6}.json in runs/j1j2/wsloop_8x8/anatomy, line in delta_today. Not opened by me.
    CORRECTS 96a, 96c and what I told the PI at 01:3x.)
    Lowest-decile share, full step / held tangent part / lost part: 8x8 0.68(2) / 0.59(5) / 0.79(2); 6x6 0.88 / 0.87 / 0.86.
    Distant-strip correlation, full / tangent / lost: 8x8 halves 0.76 / 0.79 / 0.59, gap 1 0.62 / 0.62 / 0.21(10), gap 2 0.77 / 0.77 / 0.30;
    6x6 gap 1 0.79 / 0.79 / 0.11.
    Modes at 8x8: irregular, J2 diagonals carry 0.46-0.87 of the weight, no single wavevector (largest share 0.29-0.33), content and
    order change with the ridge, the top 5 by alignment hold about 0.20 of |r|^2.
    (97a) "AT THE NODES" IS GENERIC [my registered criterion: held part below 0.5 or not specific; it is 0.59 and 0.87]. Every part of
          the step is node-heavy; the lost part exceeds the full step by 0.11 at 8x8 only. My prediction for the full step (0.6-0.8)
          holds at 8x8, is exceeded at 6x6.
    (97b) "COLLECTIVE, GROWING WITH SIZE" WAS READ WITHOUT ITS REFERENCE. The step itself is strongly correlated across the lattice
          (0.6-0.8); the lost part is what remains after the tangent takes that out, and is the LEAST long-ranged of the three
          (0.11 at 6x6; 0.21-0.30 at 8x8 gaps, 0.59 for adjacent halves). 89e-C's line (below 0.2) is met at 6x6 and marginal at 8x8,
          where the tangent projection itself is unresolved (held-out share 0.05) and may leave some of the global part in "lost".
    (97c) 96c WITHDRAWN: a mode is not a stable symmetry-labelled object; seeding modes is not supported. What stands from D: single
          bonds are an inefficient basis by about 2-2.5x at both sizes; nothing about scaling.
    (97d) WHAT THE ANATOMY LEAVES: (i) J2 diagonal bonds dominate the lost part [new, one sentence from the amp lead; consistent
          with the frustrating coupling being what one pair product represents worst; to be quantified]; (ii) no information in
          nearby spins (B; not null-checked); (iii) no clean signature in node weight, range or mode structure. The second time in
          two days I read a statistic before its reference (item 83). Rule for my asks from now: the reference is part of the ask.

ITEM 98 (2026-12-20 19:43; FOUR RESULTS READ AGAINST THEIR REGISTERED PREDICTIONS. Sources: the amp lead's statements and delta_today lines of 12-18 to 12-20;
    run folders named per result; nothing opened by me (point 11). The promised check-in of 12-18 18:00 was missed: this turn is the first since.)
    (98a) STORED STATE TRACK 8x8 (runs/j1j2/wsloop_8x8/track, track_results.json; known case passes, uncentred metric fails 3x).
      Infidelity of consecutive stored states: 0.0306(10), 0.0025(1), 0.00089(5), then 0.00142(12) for the plain round 4; seeded psi_4
      against psi_3 0.00134(8), seeded against plain 0.00142(9). Ratios 0.08, 0.36, 1.6 [88c predicted 0.2-0.5 and 0.3-0.7: first
      below, second in range; a ratio above 1 was not foreseen]. Step alignment -0.14(6), -0.10(6), +0.06(4) [predicted below 0.5:
      HOLDS; no long valley, so direct training of one pair product along a line is not the shortcut]. Pairing step relative to
      |f|: 0.40, 0.40, 0.31, 0.28, while the state moves at 1e-3; second-order metric prediction overshoots 6-12x.
      READING: (i) the pairing has many nearly redundant directions; the state barely moves along them. (ii) psi_3, plain psi_4 and
      seeded psi_4 are mutually equidistant at ~1.4e-3: three points at the same distance from each other are what refit scatter
      looks like. REFERENCE MISSING: infidelity between two independent refits of the same target. Until it exists, "the plain
      refit wanders" and "the form is exhausted" are both consistent; the only firm statement is that after round 2 stored states
      stop approaching each other.
    (98b) ADAPTIVE BACKFLOW SCORE 8x8, class A (runs/j1j2/wsloop_8x8/backflow_score; the worker's gate printed NOT QUOTABLE on three
      known-case lines; the amp lead read the raw known cases and counts them as passes: eq. 19 to 6.2e-6 with the broken version at
      2.0, finite differences to 1.5e-4, first derivative in the span to 4.3e-6). Held share of the lost vector, selected
      local-feature backflow at 16 / 64 / 256 columns: 0.08(3) / 0.04(3) / -0.14(8) (two other splits at or below 0.1); bond copies
      on the same vector and rows 0.12-0.26 at 16 and 0.42-0.71 at 256; nulls ~0. MY KILL LINE (below 0.10 at 256) FIRES and the
      backflow is below half of the copies at 16 and 256 on every split [92d predicted 0.05-0.20 at 64: at the low edge].
      NOT A VERDICT YET: the held-out lost vector carries overfit noise (held norm 1.97x train), copies at 64 are undetermined, the
      gate did not print quotable, and 8x8 sampled regressions failed to resolve three times this week. Closing the PI's hypothesis
      is the PI's call and needs the noise-free repeat on exact 6x6.
    (98c) PROPAGATOR SANDWICH, entry at second order (same run). Curvature columns: |share| <= 0.005 at every u; with up to 32
      environment-conditioned columns at most 0.05. MY KILL LINE (below 0.10 with 50 features) FIRES [95e predicted below 0.10 for
      the single column: holds; 0.10-0.30 with features: fails low].
      WHY, as an equation [mine, exact as algebra, unreviewed]: with a = e^-u and P_U, P_D the projectors on the up and down sites
      of x, the gate is W_up = a + (1-a) P_U, W_dn = a + (1-a) P_D, so
          F_eff(x) = a^2 (A f~ A^T)[U,D] + a(1-a) (A P_U f~ A^T + A f~ P_D A^T)[U,D] + (1-a)^2 (A_UU F~ A_DD^T).
      At a = 1 this is exactly another pair product; all new content is proportional to (1-a) and is made of rows and columns of
      f that the configuration does not occupy, i.e. the pair state's amplitudes on configurations with an empty and a doubly
      occupied site. Our f was trained on one electron per site only; those amplitudes are uncontrolled. In the Hubbard model they
      are physical and optimised. So the entry test fails for a reason that does not judge the form trained as a state at finite
      tau (the limit registered in 95e). The last term is det A_UU det A_DD times a pair product: a non-local sign-carrying factor,
      noted, not pursued.
    (98d) ROUND 5 PRE-SCORE 8x8 (runs/j1j2/wsloop_8x8/..., ws8r5_results.json; ~687 core-h): NOT RESOLVED. Tangent share: held R2 ~0
      against 0.81-0.94 on train. Next-16 pieces: train share 0.044-0.10, 12 of 16 picks are double exchanges, null <= 0.0025
      [86a predicted 0.10-0.20: at or below the low edge; undecided]. Available step: driven by a tail, unusable. Variational
      energy (trimmed): psi_4 1.29(74)e-4 above K, psi_3 3.11(36)e-4, difference -1.8(8)e-4 (2.2 sigma): the first, weak, sign
      that round 4's gain is also variational. psi_4's local-energy variance is 4x psi_3's and heavy-tailed (top 10 rows 59%; one
      row with amplitude 1e-6 of the median). Asked: whether the round-4 fixed-node grade is touched by that tail.
    (98e) STEP BACK (third unresolved 8x8 regression; skill step-back). In one sentence: we want to know what kind of object one
      Lanczos step adds to a pair product that the pair product cannot follow, and whether any compact form holds it at every size.
      What the week established: the added object at a bond is 1 + tr M_b + det M_b, a function of the whole configuration through
      the inverse of the pairing matrix; nearby spins do not predict it (anatomy B, class A score), a dressing that contains the
      inverse is singular (94), a propagation gate enters through amplitudes our pairing never learned (98c), and no node, range
      or mode signature singles it out (97). What works is evaluating the state at the exchanged configurations: listed copies
      (round 4, 6.5 sigma with its control) or all of them with one strength (the kept Lanczos factor, exact at entry, decaying
      over rounds at 4x4, not size-consistent).
      VERDICT: SIMPLIFY. Stop sampled 8x8 regressions (no 1.5k core-h rerun). Move every scaling question to the exact 4x4 and 6x6
      tables. Round 5 stays held until those are in.
    (98f) PREDICTIONS for 'EXACT TABLES' (written and committed before the ask):
      1. Class A on exact 6x6 (psi after two or three stored rounds, exact lost vector): share at 64 selected columns below 0.10
         and below half of the bond copies at 64 (75%). If at or above half: the 8x8 kill was noise; class A reopens and gets its
         stored round.
      2. Propagator curvature columns on exact 6x6: below 0.02 (85%).
      3. Pieces for half of the exact lost part, 4x4 -> 6x6 (64 and 144 bonds): single bonds 12-22 -> 22-36; modes 1-2 -> 6-12,
         i.e. the mode count grows at least as fast as the number of sites (60%); double exchanges built on the picked singles
         add less than 0.10 to the share at equal count at 6x6 (55%).
      4. Kept Lanczos factor chi(f, beta) over rounds at exact 6x6 (4x4: stored share 1.00 / 0.97 / 0.87 / 0.69): round 2
         0.85-0.95, round 3 0.60-0.85 (60%); the share of the pair product's energy error it removes in the first round falls
         from 4x4 to 6x6 (80%: not size-consistent).
      5. Reference for 98a: infidelity between two independent refits of one target at 8x8 is 0.5-1.5e-3 (65%), i.e. the later
         stored steps are at the refit floor. If below 3e-4, the plain rounds really move the state and (98a ii) is wrong.
      DECISION RULE: if the piece count for half (3) grows no faster than the number of sites AND double exchanges add at least
      0.10, round 5 runs at 8x8 with doubles. If the count grows faster, listing does not scale and the next stored round goes
      to the best network with the kept-factor form, where the same rule applies unchanged (a piece is the state at an exchanged
      configuration, whatever the state is).

ADDENDUM to item 98d (2026-12-20 19:45; amp lead's statement, recomputed from the grade blocks, line in delta_today): the round-4 fixed-node grade of psi_4 is
    NOT touched by the heavy tail. Per-block variance in the grade, seeded / psi_3: median 0.024 / 0.031, p98 0.163 / 0.168, max 1.7 / 4.3;
    dropping the top 2% blocks moves the gain by 0.9e-5 against its error 2.0e-5; guide weights ess >= 253.6/256, no phase fallbacks. The
    tail and the 5.5e12 drift belong to the variational sampler of |psi_4|^2 (one row at 1e-6 of the median amplitude), a different code path.
    Round 4's result (S179) stands.

ITEM 99 (2026-12-20 20:22; EXACT TABLES part 1, exact 4x4; amp lead's statement, line in delta_today, runs/j1j2/exact_tables; known cases pass and the reviewer's
    4x4 tables are reproduced. Not opened by me.)
    (99a) CLASS A at exact 4x4 holds 0.28 / 0.37 of the exact lost vector at 64 selected columns (two seeds), 0.16 / 0.26 at 16, 0.42 / 0.49
      at 256; random columns 0.05-0.10; random target 0.02; at 16 columns it reaches 0.37 / 0.76 of the bond copies' share. Against
      the 8x8 sampled 0.04 (S185). MY READING: 4x4 cannot test the hypothesis. On a 4x4 torus the spins "within distance 2" of a
      bond are nearly ALL the spins: local features are global features there. A dictionary of 766 columns against 64 bonds adds
      to that. And the null is not yet the right one (the random target must lie in the same symmetry sector, after the same
      projection, with greedy selection from the real dictionary; sector dimension to be stated). 6x6 is the first size where
      nearby and all differ. So: neither the 8x8 kill nor the 4x4 revival stands; the exact 6x6 score decides. Prediction 98f.1
      (below 0.10 at 64, below half of the copies) STANDS, confidence lowered from 75% to 60%.
    (99b) DOUBLES at 4x4: half of the lost part with 9-14 pieces when doubles on the picked singles are allowed, against 19-22
      singles. Propagator curvature: 0.0006 and 0.065 (two seeds): weak, as at 8x8; dropped from the 6x6 run unless nearly free.
    (99c) THE SYMMETRY POINT (the amp lead's, and it reorganises the question) [exact]: for a fully symmetric state the lost vector
      is symmetric, so of all single-exchange copies only the symmetric sums can carry weight, one per bond class: sum over J1
      bonds and sum over J2 bonds of the exchanged state. Those two sums are the J1 and J2 parts of H psi. So in the symmetric
      frame "listing single exchanges" IS the kept Lanczos factor with two strengths,
          chi = [1 + beta_1 (H_1 - E_1) + beta_2 (H_2 - E_2)] psi,
      two pieces at every lattice size, each costing one pass over the bonds (one shared inverse for a pair product). The sampled
      mode counts 14 -> 18 (item 96) were then symmetry broken by noise or by the seed frame, not a scaling law; item 3 at exact
      6x6 in the seed frame will say which.
      CONSEQUENCE [mine]: the scaling question "how many pieces" moves one level up. Singles: two, always. What remains after them
      needs double exchanges, and their symmetric classes are labelled by the relative position of the two bonds: a number that
      grows with the lattice, with the distant pairs being exactly the products a size-consistent form would give for free. So the
      decision rule of 98f is restated: round 5 = the two-strength kept factor on the stored state (not 16 or 64 listed copies),
      and what decides scaling is how much of the remainder the NEAR double classes hold at 4x4 against 6x6.
    (99d) PREDICTIONS added (before the ask): two strengths against one in the kept factor at exact 6x6: the second strength adds
      less than 0.05 to the stored share (60%; at J2/J1 = 0.5 the two parts of the step are strongly correlated). Near double
      classes (the two bonds share a site or are neighbours) hold more than half of what all doubles hold at 6x6 (55%).

ITEM 100 (2026-12-20 20:24; ROUND 5 AS THE KEPT FACTOR: design and predictions, written a turn before any ask; the ask waits for item 4 of EXACT TABLES.)
    FORM: chi(f, b1, b2) = [1 + b1 (H_1 - E_1) + b2 (H_2 - E_2)] D_f (with the incumbent's other factors unchanged); H_1, H_2 the J1 and J2
    parts of H. Start from psi_3 (a plain pair product; psi_4 carries 16 listed copies and a heavy variational tail).
    STEP K4 (no fit): chi at f = f_3, b1 = b2 = -alpha IS the round-4 target, held exactly. Its graded energy is the full exact gain of
    round 4, of which the listed-copy psi_4 kept a part. PREDICTION: K4 lies below psi_4 by 0.2-0.8e-4 relative (60%); if within
    1 sigma of psi_4, listing 16 copies already kept everything and the kept factor buys nothing at this size.
    STEP K5 (one stored round): target = one Lanczos step on K4; refit f, b1, b2. PREDICTION: stored share of the step 0.80-0.95
    (4x4 exact: 0.97; the 6x6 exact number from item 4 replaces this guess when it arrives); graded gain over K4 above 3 sigma at
    sigma 1.0e-5 only if the step's exact gain is at least 0.4e-4 (50%).
    KILL of the kept factor as the round-5 form: K4 not below psi_4 AND exact 6x6 stored share in round 2 below 0.7.
    COST TERM to be sized by the amp lead before anything runs: the guide chi costs one pass over the bonds per amplitude, and a
    walker step needs it at every neighbour; without a shared-inverse update across neighbours this is ~15x the round-4 grade.
    If the grade does not fit the remaining budget (about 27 of 50 H100-h-eq), K4 alone is graded first.

ADDENDUM to item 100 (2026-12-20 20:36; amp lead's statement, line in delta_today): the round-4 exact target was never graded; the only graded exact steps are on the
    unprojected pure pair product (pp8_pure; r2_grades/lan2 1.22(12)e-4). Grading psi_3 with the step attached: ESTIMATE ~30 H100-h-eq (150x psi_3
    per amplitude by linear scaling from 0.6 psi_3-costs per listed copy; not measured; no kernel exists for the 1024-image projected product).
    Against 91a this scaling should not hold: per image one table T = f[all, D] F^-1 gives every exchanged ratio as a 2x2 determinant. DECISION:
    build the kernel that way and time one block (~0.1 H100-h-eq, one worker day); the grade is decided on the measured cost; above the
    remaining budget it is the PI's. Resolution caveat (amp lead): at psi_4's error 2e-5 only the upper half of my predicted range is 3 sigma.
    BEST NETWORK, estimate only: training the network under an attached step needs ~128 network evaluations per training amplitude; one
    stored round ~1e2-1e3 H100-h-eq including its grade: weeks per round at our GPU share.
    CORRECTION of what I told the PI ("for our small network it costs little"): true of the algebra (91a), not of any code we have; unmeasured.

ITEM 101 (2026-12-20 20:45; STEP BACK with the PI on the open theory question, PI's request verbatim in PLAN. Skills step-back and strip-jargon (alone, as the PI
    allowed). Also: EXACT TABLES in-sector null at 4x4 (amp lead, et4b.json): singlet sector dimension 1430; random in-sector target gives 0.02-0.06
    at 16 / 64 columns; class A stays 5-10x above it (0.16-0.26 / 0.28-0.37), copies 0.35-0.44 / 1.0. Class A is real AT 4x4, where nearby = all.)
    (101a) THE QUESTION WITHOUT ITS NAMES. A function on a huge discrete set is given by a cheap formula (a determinant picked by the
      point). A sparse operator is a sum of local moves. One application of "1 + small x operator" turns the cheap formula into a
      sum of N cheap formulas; n applications into N^n. A fixed number of applications improves a system of size N by an amount
      that does not grow with N. What grows with N is the PRODUCT over all local moves of (1 + t x move_b), which is what a short
      imaginary-time evolution is. Expanded, it has 2^(number of bonds) terms. QUESTION: for which cheap formulas can
      <x| prod_b (1 + t X_b) |D> be evaluated, or approximated with an error per site that does not grow, at polynomial cost?
    (101b) ONE EXACT REFORMULATION [mine; checked numerically on 3 sites, 6 directed bonds, to 1e-15: docs/theory/stepback_20261220/
      z2_average_check.py; third printed line uninformative; literature not checked beyond the names below]. With
      A_b = c+_(j,up) c_(i,up) and B_b = c+_(i,dn) c_(j,dn) (nilpotent, so 1 + s a A_b is a free-fermion gate):
          (1/2) sum over s = +-1 of (1 + s a A_b)(1 + s a B_b) = 1 + a^2 A_b B_b,
      and A_b B_b is the spin exchange on bond b in one direction. With one independent sign per directed bond,
          prod_b (1 + a^2 A_b B_b) |D> = average over all sign patterns s of |D(s)>,   f(s) = R(s) f C(s)^T,
      every |D(s)> again a pair product. So the size-consistent attached form is a SIGN-AVERAGED DETERMINANT:
          psi(x) = 2^-M sum_s det F(x; s).
      Each single term is useless (a pair product, with unwanted single hops); the average over signs kills every term in which a
      bond's up hop is not matched by its own down hop. This is the discrete Hubbard-Stratonovich (Hirsch) decoupling of the
      exchange; the signs live on bonds like a Z2 gauge field with no dynamics. It explains at once: why the unconditioned
      sandwich is only another pair product (one sign pattern); why the sandwich's cross terms polluted the score (terms that the
      average removes); why a dressing through the inverse is singular while this is finite (a sum of polynomials); and what the
      three-way exclusion of 94b is: one determinant cannot do what an average over 2^M determinants does.
    (101c) WHO ELSE MEETS THIS [blind guesses, then names; papers NOT read, citations only from the reference list of arXiv:2612.11302]:
      - auxiliary-field Monte Carlo: samples exactly this sum; for a frustrated model the terms have mixed signs (the sign problem).
      - variational auxiliary-field states (Sorella, PRB 107, 115133 (2023); Levy, Morales, Zhang, PRR 6, 013237 (2024)): a SHORT
        propagation with few layers, the sum over fields sampled together with x, parameters optimised. Short time keeps the sign
        average mild. This is the nearest existing method to what we need.
      - propagator backflow (the PI's paper): replaces the sum by one field chosen from x (a saddle point). For exchange a single
        sign pattern cannot work (the single hops survive), which is the algebraic reason behind S186.
      - machine learning: a model with hidden binary units summed out. Sums over hidden units are cheap only when the units
        decouple given x (restricted Boltzmann machine) or enter a determinant through rank-one terms (hidden fermions: the sum is
        one bigger determinant, checked in my notes). Exchange couples a row AND a column to the same hidden sign: rank two, tied.
        That is the precise obstruction.
    (101d) THREE DIRECTIONS FROM HERE [ideas, none tested]:
      1. Sample the signs: psi(x) = sum_s D(x, s), Monte Carlo over (x, s). Cost per sample = one determinant. Kill test on paper
         first: the variance of D(x,s)/D(x) over s grows like (t x number of bonds x mean square single-hop ratio); if that is
         above ~1 at 8x8 for the step size we use, the sign average is lost.
      2. Make the single hops vanish instead of averaging them away: a pair function that is exactly zero on configurations with a
         doubly occupied site would leave only the matched hops. No single pair product has this; a Gutzwiller projector between
         gates is not a free-fermion gate. Open.
      3. Expand around the mean: psi = det(mean gate) x [1 + sum over bonds of (within-bond 2x2 minor) + ...]: first order is the
         attached step on a dressed determinant; not size-consistent when truncated, singular when exponentiated (94b again).
    (101e) THE PI'S SECOND IDEA (store the fixed-node amplitude correction, then Lanczos for the sign, alternate; verbatim in PLAN),
      against the records: this is the original two-knob design (ROADMAP statements 7-9, 12). Not abandoned; what was found:
      (i) on a lattice the fixed-node energy depends on the guide's amplitudes, not only its signs: for our networks about nine
      tenths of the fixed-node error is amplitude error (statement 9, exact 6x6); (ii) the best amplitudes for given signs are the
      best variational state with those signs (proved), so inside a fixed form "store the fixed-node correction" is almost what
      training already does: the fixed-node-specific part is ~2% at 6x6 (S181); (iii) near a trained sign, sign flips gain nothing
      at 8x8 (statement 8). So both knobs are blocked by the same thing, storage in the form. What IS right and usable in the PI's
      picture: fixed node is the size-consistent projection, sampled; it is the same object as 101a under a sign constraint.

ITEM 102 (2026-12-20 20:50; EXACT TABLES item 4, first round, and item 5; amp lead's statement, JSONs and gates checked by the amp lead, line in delta_today,
    runs/j1j2/exact_tables_kept. Not opened by me.)
    (102a) KEPT FACTOR, FIRST ROUND: share of the pair product's VARIATIONAL energy error removed, 4x4 -> 6x6: fixed tau 0.08: 0.344 -> 0.504;
      energy-optimal one strength 0.674 -> 0.769; two strengths 0.751 -> 0.812 (6x6 strengths -0.191 and -0.195); broken exchange sign
      0.30 and 0.16. MY PREDICTION 98f.4, second half ("falls from 4x4 to 6x6", 80%) FAILS: it rises. 99d ("second strength adds less
      than 0.05", 60%) HOLDS at 6x6 (0.04), not at 4x4 (0.08).
      CAVEAT (amp lead): not like for like. 4x4 state unprojected with error 4.5e-3 per site (the projected 4x4 pair product is exact);
      6x6 state projected with error 6.3e-5; tau not scaled with size.
      READING: "a fixed number of Lanczos steps is not size-consistent" is an asymptotic statement and stays true; at 6x6, on a good
      projected pair product, one attached step with its own strength removes about three quarters of the variational error. I told
      the PI twice that one step "does proportionally less on a bigger lattice" as if it bit at our sizes; at 36 sites it does not.
      Whether it does at 64 is what K4 measures (in fixed-node terms). Variational, not fixed-node: the fixed-node share may differ.
    (102b) 4x4 stored share per round reproduced, 1.00 / 0.975 / 0.873 / 0.689, and unchanged (0.697) with 2000-iteration fits: the decay
      over rounds at 4x4 is the form, not the optimiser.
    (102c) NOT RUN: 6x6 rounds 2-4 (460 core-h per round exact). DECISION: option (b), the first-order (tangent) share of the next step
      at the kept-factor state, reusing the saved exact 6x6 Jacobian; the full fits only if (b) leaves the question open.
      PREDICTION (before the data): tangent share of the second step inside chi(f, b1, b2) at exact 6x6 is 0.5-0.85 (55%), above the
      reviewer's line 0.2 (85%). Below 0.2: the kept factor does not sustain a second round and K5 is not run.
    (102d) ITEM 5 (refit scatter at 8x8): no same-form refit pair exists; one more refit ~850 core-h: NOT SPENT. And the track's "plain
      psi_4" was the null fit's f with its 16 random pieces dropped (they move amplitudes by up to 0.18): not a clean plain refit.
      So in 98a the ratio 1.6 and "the plain refit moves the state more than round 3" are WITHDRAWN as statements about a plain
      round; what stands: rounds 0-3 infidelities 0.031, 0.0025, 0.0009 and the near-orthogonal steps.

ADDENDUM to item 102 (2026-12-20 20:51; exact fixed-node numbers at 6x6 for the pair product with the attached step are being computed, cap 30 core-h; two
    quantities per guide after my correction of the amp lead's "depends only on the signs": (i) lattice fixed-node energy with the guide's own
    amplitudes, (ii) signs-only floor.) PREDICTIONS before the data: share of the pair product's fixed-node error removed by the attached step at
    its energy-optimal strength, quantity (i): 0.4-0.7, below the variational 0.77 (60%: fixed node already repairs part of what the step
    repairs, ROADMAP statement 10). Quantity (ii), the floor: its error falls by 0.1-0.4 only (60%: near a trained sign the step changes few
    signs, statements 8-9). If (ii) falls as much as (i), the step's gain is mostly sign and the PI's "store only the sign corrections" is live.

ITEM 103 (2026-12-20 21:12; the PI's outside-the-box question, verbatim in PLAN: a pair-product determinant is used because it carries the fermionic sign and the
    singlets; is there another construct with these features that does not lose the second and higher order corrections? BLIND GUESSES, no literature
    search yet, nothing tested.)
    (103a) What "does not lose" means exactly (from 101b): a determinant is a Gaussian integral over anticommuting variables,
      det F = int exp(eta-bar F eta). Each local exchange step is an average over a sign of Gaussian gates; summing the sign INSIDE
      the integral gives cosh of a bilinear, i.e. a QUARTIC term. So the object that loses nothing is "a determinant with a
      two-body term in its exponent": the same pairs and the same signs, plus an interaction between pairs. One determinant is the
      free case. That is the construct; the question is which computable forms approximate it.
    (103b) Candidates, in my order of belief:
      1. FERMIONIC TENSOR NETWORK whose free limit is the pair product. Tensor networks are the one class built to absorb a local
         step exactly (the bond grows) and then truncate optimally; our loop IS imaginary-time evolution with truncation in that
         language, and the truncation there is a solved linear-algebra problem, not a fit. Keeps signs and singlets if built from
         paired virtual fermions. Costs: contraction on a periodic lattice; accuracy at our level unproven. The reference list of
         arXiv:2612.11302 has "neural Gaussian tensor networks" (Chi, Chen, Chan 2026) and Gutzwiller-projected forms: NOT READ.
      2. EXPONENTIAL OF EXCHANGES ON THE PAIR PRODUCT (coupled-cluster form), exp(sum_b t_b X_b) |D>: all orders, scales with the
         lattice, strengths free per bond class. Its amplitude at a configuration is the sign-averaged determinant (not cheap);
         chemistry avoids amplitudes and solves projected equations instead. The coupled-cluster method has been applied to this
         very model from Neel references [from memory, to verify]; on a pair-product reference it is chemistry's "correlated AGP"
         line [from memory, to verify]. It would change our game: no guide for fixed node comes out of it directly.
      3. DETERMINANT WITH HIDDEN FERMIONS whose couplings depend on the configuration: keeps the determinant, can hold anything in
         principle; whether a trainable network finds the dependence is the same storage question (our local version failed at entry).
    (103c) My view [opinion]: 1 is the only one where "apply a step, store it" has a controlled storing rule. The cheapest first look
      is not a build: read the Gaussian-tensor-network papers and ask whether our pair product can be written in that form at 6x6.
