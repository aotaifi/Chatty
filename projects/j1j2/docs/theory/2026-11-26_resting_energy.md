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
