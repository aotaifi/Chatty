**CLOSED 2026-12-14 12:11 by the PI ("yes close the angle", recorded in PLAN.md). The sign is now decided inside each loop round and stored with the amplitude. Results: docs/roadmap/ROADMAP.md statements 7-8, TRIED_IDEAS.md. This file is frozen: evidence pointers into it stay valid.**

# PLAN_sign: sign-storage angle (angle lead, session started 2026-10-30; reports to the FN-loop lead)
Shared lessons with the lead: LESSONS.md (read before designing any test; add a row when a lesson costs a run).
Open discussion with the PI (points P1-P8, nothing settled): DISCUSSION_sign_2026-11-08.md.

## Question (one, open)
Can a second network STORE each round's sign s_{k+1} = sgn psi'_k (psi'_k = one signed Lanczos step of the guide
g_k = S_k|A_k|) well enough that the storage costs < 0.5e-6/site of exact E_FN at 6x6, at a walker cost that stays a
constant factor (board 23)? Needed because without storage round k nests k steps (d^(k+1) ratios).
Scope: supervised storage of a known target sign (labels exact at any x with one neighbour sum, so Test W's label noise
does not apply). Not mine: the amplitude network (Pfaffian angle). Passed over: stacked factor nets (A10, unlearnable),
sign from the amplitude network itself (one network two jobs; couples the angles), CNN as the deployed class (cost below).
Budget: S1 ~2 h CPU (worker); S2 <= 3 H100-h, only after S1 and the PI's go.

## Mechanism (derived 2026-10-30, lead of this angle; board blocks 24-26 when posted; Astra cj-34b8f6b3a4c9 asked blind)
Notation: s target sign, phi FN ground state at s (self-consistent magnitude), S stored sign, F = {x : S(x) != s(x)},
K(x) = sum_{y kept} |H_xy| phi(y)/phi(x), V(x) = sum_{y blocked} |H_xy| phi(y)/phi(x), u(x) = E_L^s(x) - E, alpha < 0.
1. Gauge: E_FN depends on S only through bond products S(x)S(y) (blocked set). The error object is the set W of
   bonds with S(x)S(y) != s(x)s(y); a region flipped as a whole costs only on its boundary bonds.
2. Bare cost: delta E_0 = E_FN[S,|phi|] - E_FN[s,|phi|] ~= 2B, B = sum_{(x,y) in W, kept under s} |H_xy| phi(x)phi(y)
   (isolated x: trial chi = phi with chi(x) = 0 gives 2 phi(x)^2 K(x) = 2 phi(x) sum_y |H_xy| phi(y); unrelaxed chi = S|phi|
   gives 4B). Per configuration the cost is 2 phi^2 K, and K grows in the tail, so the phi^2-weighted wrong-sign weight w
   misprices tail errors. Calibration (records): dE/w = 0.61 (Test X, s1 vs s_G at |L|), 1.09 (at |G|), ~0.7 (ViT, s_2).
3. The step repairs isolated errors: a signed Lanczos factor f = 1 + alpha(E_L - E) flips the sign where E_L - E > 1/|alpha|
   (= a Krylov step with T = E + 1/|alpha|; Test X alpha* = -0.183, 1/|alpha| = 5.5). At isolated x in F,
   E_L^S - E = u + 2(K - V), so x is restored iff 2|alpha|(K - V) > f_s = 1 + alpha u. Restored x keeps a magnitude error
   e_x = ln[(2|alpha|(K - V) - f_s)/f_s], which costs only on x's BLOCKED bonds: c_x = sum_{y blocked} 2|H_xy|phi(x)phi(y)(cosh e_x - 1)
   (board 5). Boundary (wall) configurations have only a few wrong bonds, 2|alpha| K_W < f_s, and are not restored.
   G1 = E_FN[step(S|A|)] - E_FN[step(s|A|)] ~= 2 B_wall + sum_{restored x} c_x.
4. Over rounds: s_{k+1} = Krylov-type map of S_k, contraction q ~ 0.02-0.04 per step (sign_learnability), so storage
   errors do not accumulate: steady-state tax ~ G1/(1 - q) per round (perturbed contraction).
Records it rests on: sign_learnability (composite learnable, factors not; one sign hop removes 96-99% of net error;
errors sit in the |psi|^2 < 1e-9 tail; tempered beta 0.5 + one-hop neighbours essential), A8 (self-sealing).

## Pre-registered predictions (written before any run; lead's confidence in brackets)
- P1 (injected errors, exact FN): delta E_0 / (2B) in [0.5, 1.2] for isolated AND wall errors; dE/w differs > 2x between
  the two error types at equal w. [65%]
- P2: after the step, isolated tail errors keep G1/delta E_0 <= 0.3; wall errors keep >= 0.7. [55%]
- P3 (network, S2): complex-PP phase net on s' at 6x6: delta E_0 3-10e-6 (bare fails the bar), G1 0.3-2e-6, central
  0.8e-6. Pass (G1 <= 0.5e-6) [~35%].

## Correction and Astra (2026-10-30, cj-344a55c0d108, /scratch/a/A.Otaifi/astra/sign_angle/ASTRA_sign_design.md, read in full)
- My mechanism 2 had a factor-2 error: for an eigenstate teacher the frozen first-order cost is B_F = 4 sum_F a^2 kappa
  (= E_var[S a] - E0, exact Rayleigh bound), and deleting F gives the floor bound sum_F a^2 kappa/(1 - w) (kappa = H_xx - E0);
  my '2 phi^2 K' was neither. Re-derived the deletion bound myself (cross terms of (H - E0)psi = 0); checked Astra's three
  certificates = var_error/4 from its json. P1's band [0.5,1.2] x 2B is therefore superseded by the bounds below.
- Agreed: only boundary edges of F cost (exact operator identity, Astra eq 2); w misprices; the step repairs isolated signs
  iff 2|alpha| kappa > 1 (2.73) but leaves magnitude ratio rho = 2|alpha|kappa - 1 at the repaired configuration (exact at
  kappa = 5.45); immediate tax = floor difference + difference of amplitude excess (Astra eq 14), i.e. my G1 and G_relax.
- New from Astra: (i) floor certificates on EXISTING N=36 CNN signs (exact ED amplitude, bound (8), not measured floors):
  gs L 4.77e-7, gs XL 1.73e-7 per site bare; composite m2 M 1.66e-5 bare, 2.71e-7 after the sign-only hop. So a stored sign
  with floor < 0.5e-6 exists; the open term is the full step's rho. (ii) PLAN.md's 'each magnitude is best with the sign it
  was built with' is contradicted by Test X itself (|L| improves with s_G); told the lead. (iii) loss: edge-weighted phase
  loss c_xy ~ |H_xy| a_x a_y + small vertex anchor (eq 19); samples must keep support where the FN amplitude is ~0 (A8).
- Astra's forecast for a complex-PP phase net: immediate tax ~2e-6/site (0.2-20e-6, 25% to pass), floor difference ~0.2e-6.
  Mine (P3): 0.8e-6 central, 35%. Both below 70%: no GPU before the replay.

## Tests
- R0 (replaces my S1; Astra's design; CPU, no training, no GPU; worker after the PI's go): frozen N=36 checkpoints from
  /project/theorie/a/A.Otaifi/Chatty/runs/archive/chatty_signlearn (gs XL and composite m2 M). Teacher psi0 (exact), S =
  Marshall x sgn(logit), v = S a0 (a0 = sqrt(p0/n_orb)), v' = v + alpha(Hv - E0 v), alpha = -0.18338 fixed, E = E0.
  Readouts per site: tau = E_FN[sgn v', |v'|] - E0 (immediate tax); tau_sign = E_FN[sgn v', a0] - E0 (sign part only);
  tau_mag = tau - tau_sign; w, weighted boundary C_F before and after; floor bound (8) for sgn v'. ~1 matrix build (15-18 min)
  + ~6 FN solves (~2 min) per checkpoint; ~1.2e9 sparse entries (memory!).
  Pre-registered (lead, before any number; mechanism: repaired configurations keep rho = 2|alpha|kappa - 1, which costs on their
  blocked bonds ~ (0.1-0.3) x the bare floor scale, scaling with w):
    gs XL: tau 2-8e-8 (PASS by ~10x). m2 M: tau 1.5-6e-6 (FAIL), tau_mag >= 0.6 tau. [55%]
  Decision: XL pass and m2 fail with tau_mag dominant -> mechanism holds; the stored sign must reach w ~1e-6 against its
  teacher OR the step must not distort repaired magnitudes (next: derive a repair-aware step, lead's call since it changes
  the loop's step). XL fails -> the full step, not storage, breaks the budget even in the best case: to the lead before any
  network. m2 passes -> repair is benign; go to S2 directly.
- S2 (GPU, only after R0 and the PI's go): complex-PP phase net, S = M sgn Re(e^{-i theta0} P/|P|), independent of the
  amplitude net, on the loop teacher s' = sgn step(s1 |L| e^{4.0 f_J}); edge loss (Astra eq 19); samples tempered beta 0.3-0.5
  from the teacher + all one-swap neighbours + replay of near-zero-FN configurations; CNN as the accuracy control. Grade tau
  and the floor difference. Kill: tau >= 2e-6 converged, 2 seeds. Walker cost (board 23): ~2x the amplitude's (fast det4
  updates); conv complex RBM phase also O(1) per two-swap (Astra eq 18); generic CNN excluded at 14x14.

## R0 RESULT 2026-11-01 (job 17640186, /scratch/a/A.Otaifi/ansatz_runs/sign_r0/r0_result.json; verified by me from the json)
Exact psi0 teacher, alpha = -0.18338 fixed, E = E0, per site; controls C1, C2, C3a, C4 pass, lobpcg residuals <= 3.6e-10,
E0 <= E_FN <= E_var for every solve; C3b (ARPACK cross-check) timed out.
| net | w before | w after step | tau_bare (no step) | tau (full step) | tau_sign | tau - tau_sign | floor bound after step |
|---|---|---|---|---|---|---|---|
| gs XL | 4.37e-7 | 4.95e-9 | 6.00e-7 | 1.498e-6 | 7.4e-9 | 1.490e-6 | 2.3e-9 |
| m2 M | 5.16e-5 | 6.13e-6 | 4.88e-5 | 7.57e-5 | 6.39e-6 | 6.93e-5 | 2.5e-6 |
Predictions: XL tau 2-8e-8 MISSED (1.50e-6, 20-75x); m2 tau 1.5-6e-6 MISSED (7.6e-5); m2 magnitude share >= 0.6 HELD (0.92).
Reading: the step repairs the sign (w 4.4e-7 -> 5e-9, sign-only part 7e-9) but its magnitude at repaired configurations
costs 1.49e-6, 2.5x MORE than not stepping (6.0e-7). Named term: rho_x = 2|alpha| kappa_x - 1 (board 25). My coefficient for
it was 10-30x low: per unit repaired weight the cost is ~124 (total energy), not ~1.4-4, because the network's errors sit in the
tail at large kappa (rho >> 1) and blocked-bond cost grows as cosh(ln rho), not quadratically.
Consequence: stored sign + the loop's plain signed Lanczos step fails the 0.5e-6 bar even for the best stored sign; the
failure is the step's magnitude rule, not storage (floor after the step 2.3e-9).

## R1 (next; CPU; changes rho)
Repair-aware step: where the step flips the stored sign, take the magnitude from the local energy of the REPAIRED sign,
which is exact from data already computed: flipping only S(x) gives E_L' (x) = 2 H_xx - E_L^S(x). Guide:
psi''(x) = S_h(x)|A(x)| |1 + alpha (E_L^{S_h}(x) - E)|, S_h = S sgn(T - E_L^S), T = E + 1/|alpha| (same d^2 cost as the step).
For an isolated error with an eigenstate teacher this gives rho = 1 exactly.
- R1a (N=36 replay, as R0): predicted XL tau <= 3e-8 (pass), m2 tau 6-15e-6 (fail, unrepaired errors). [60%]
- R1b (Test X basis, competitor guide psi_P, no stored sign): does the repair-aware rule keep the competitor's one-step
  gain? Plain 5.574e-6 (control); prediction: within +-1e-6 of it [55%]. Adopt the rule only if R1b <= 5.574e-6 + 0.3e-6
  and R1a XL passes. The loop's step is the lead's call; R1 only measures.

## R1c (added 2026-11-01 on the lead's question; pre-registered before any number): stored sign in the JACOBI loop
Deployable Jacobi guide: psi(x) = S(x) B(x) e^{c f_J[B; S](x)}, f_J with S's OWN walls; no sign step at walker time.
(a) No rho term: the magnitude never comes from |1 + alpha(E_L - E)|. (b) A walker-time sign step S_h feeding the Jacobi
walls is NOT one-level: psi(y) needs f_J(y), i.e. S_h at y's neighbours z, and S_h(z) needs E_L at z, i.e. the guide at w ~ z:
three swaps from the walker, cost d^3. (The same holds for R2G's s_G, computed from psi_P: it must be stored to be one-level.)
So the sign update happens offline (training labels), and the walker uses S directly.
Mechanism: at a wrong-sign x, S blocks the bonds that s kept, so f_J(x) = ln[K_S/(H_xx + V_S - E')] ~ ln(small/2 kappa) << 0 and
e^{c f_J} expels x; neighbours shift by c f_J(y) ~ -2c|H_xy| (a_x/a_y)/K(y), small for tail x. The guide approaches 'delete F',
whose energy is the floor bound of block 24.
Replay (N=36, exact teacher, B = a0, E' = E0, c in {2, 4, 8}; c = 0 is R0's tau_bare 6.0e-7):
  XL: tau_J(c=4) in [0.8, 2.5]e-7, i.e. near the floor bound 1.73e-7, PASS [55%]; decreasing in c from 6.0e-7 toward the bound.
  m2: tau_J(c=4) in [1, 3]e-5 (floor bound 1.66e-5), fail.
Decision: XL pass -> the Jacobi loop's storage tax at the best tested sign accuracy is below the bar; S2 then trains on s_G and
is graded in the loop's own guide (refit magnitude), bar: keep 4.79e-6 within 0.5e-6. XL fail with tau_J >> bound -> the
neighbour term (c f_J at y) is mispredicted: re-derive before S2.

## R1 RESULT 2026-11-01 (jobs 17640421, 17640422; /scratch/a/A.Otaifi/ansatz_runs/sign_r1/r1_result.json, r1b_result.json; verified by me)
Per site above E0; lobpcg residuals <= 6.7e-10, E0 <= E_FN <= E_var for all solves; plain arms reproduce R0 and Test X G (3.5e-10).
Control miss: fJ(s0) max 1.16e-7 instead of < 1e-10. My threshold was set below the stored a0's accuracy on tiny orbits
(max|f - 1| 1.3e-4 there). The effect on the energy is second order (~1e-14), so the readouts stand.
| guide | XL (w 4.4e-7) | m2 (w 5.2e-5) |
|---|---|---|
| S a0, no step (R0) | 6.00e-7 | 4.88e-5 |
| S a0 e^{c f_J[S walls]}, c = 2 / 4 / 8 (R1c) | 4.20e-7 / 3.56e-7 / 4.09e-7 | 2.69e-5 / 2.29e-5 / 3.49e-5 |
| plain signed step (R0) | 1.50e-6 | 7.57e-5 |
| repair-aware step (R1a) | 2.23e-7 | 3.45e-5 |
R1b: repair-aware step on the competitor guide 1.394e-5 vs plain 5.574e-6. It destroys the genuine flips' magnitudes
(repaired/plain magnitude 8.2 on the f < 0 orbits): REJECTED for the Lanczos loop.
Predictions: R1c XL [0.8, 2.5]e-7 MISSED (3.56e-7; still below the 5e-7 bar); m2 held; R1a both missed (XL 2.2e-7 vs <= 3e-8);
R1b missed. Reading of R1c: the cost falls from bare toward the floor bound (1.73e-7) up to c ~4, then rises at c = 8, because the
neighbour term c f_J(y) grows with c. I underestimated that term (cost at c = 4 is 2.1x the bound, not ~1x).
CLOSED (best case): in the deployable Jacobi loop (stored sign used directly, f_J with its own walls, no walker-time step,
one-level cost), a stored sign with ground-state-net accuracy costs 3.6e-7/site with an exact teacher: PASSES the 0.5e-6 bar.
Measured slope tau ~ 0.8 w (XL) / 0.44 w (m2), so the bar needs w <~ 6e-7 against the teacher.
Not shown: (1) a composite loop sign (s_G) stored to w ~6e-7 (the M net on a composite reached 5e-5; XL on a composite untested);
(2) the deployable class (the XL CNN costs ~d full evaluations per two-swap shell at 14x14); (3) a non-eigenstate teacher.
## S2 (proposal, GPU; the lead decides spend under takeover)
Train sign networks on s_G (the 6x6 loop's sign) with the edge-weighted loss (Astra eq 19), tempered samples from the teacher plus
neighbours; two classes: XL CNN (accuracy reference) and complex-PP phase (deployable). Grade: E_FN[S B_3 e^{c f_J[B_3; S]}]
vs the same with s_G (4.786e-6), c rescanned; bar +0.5e-6. Prediction (before any run): XL CNN w 2-8e-6, tax 1-4e-6 (fails)
[50%]; PP phase worse. Value check first (CPU, minutes): the same loop guide under the FREE one-level sign sgn(psi_P) sets what
storing s_G is worth; if s_G's advantage over sgn(psi_P) is < the expected tax, do not store, and use the free sign.

## V1 (lead's GO 2026-11-01, CPU; pre-registered before any number): what storing s_G is worth
Round-3 guide (theta(1200), theta_bar) as sigma B e^{c f_J[B; sigma]} with sigma in {s_G (control), sgn psi_P, s1}, c rescanned.
Run dir /scratch/a/A.Otaifi/ansatz_runs/sign_v1. Only sgn(psi_P) is one-level free: s1 is a Krylov step of psi_P, which with Jacobi
walls needs three swaps, as s_G does. Prediction: sgn psi_P 1.0-2.5e-5, s1 6-10e-6 (B was trained under s_G, so both lose more
than the sign alone) [70%]. Decision (lead's rule): store iff E(sgn psi_P) - E(s_G) > 2e-6 -> then S2 (<= 3 H100-h, lead-approved);
else the deployable loop uses sgn psi_P and S2 is not run.

## V1 RESULT 2026-11-01 (jobs 17640513-15; /scratch/a/A.Otaifi/ansatz_runs/sign_v1/v1_*.json; verified by me)
Round-3 loop guide sigma B e^{c* f_J[B; sigma]}, per site above E0 (c*): theta(1200): s_G 4.786e-6 (3.9), sgn psi_P 8.965e-6 (4.0),
s1 7.278e-6 (3.9); theta_bar: s_G 4.644e-6 (4.0), sgn psi_P 8.755e-6 (4.0), s1 7.133e-6 (3.9). Controls reproduce the readouts
(<= 5e-5 relative); orbit mismatch sgn psi_P vs s_G 0.1163 = Test X. Predictions: sgn psi_P band 1.0-2.5e-5 MISSED (8.8-9.0e-6;
I mixed bare and augmented: bare is 1.9-2.0e-5); s1 held. Decision (lead's rule): s_G's value over the free sign = 4.1-4.2e-6 > 2e-6
-> STORE; S2 approved by the lead under the takeover (<= 3 H100-h).
## S2a (RUNNING; pre-registered in /scratch/a/A.Otaifi/ansatz_runs/sign_s2/ANALYSIS_BRIEF.md before any number)
XL CNN (tested class, accuracy reference, not deployable at scale) trained on s_G with samples from the loop's own augmented guide
(not psi0, not an FN state built with S). Graded inside the loop: tax = E(S B e^{c f_J[B;S]}) - E(s_G ...), c rescanned.
Prediction: w_T 2-8e-6; tax 1-4e-6 (fails 0.5e-6) [50%]; tax < 4.1e-6 (beats the free sign) [65%].
Decision: tax <= 0.5e-6 -> next the deployable class (complex-PP phase) on the same target; 0.5e-6 < tax < 4.1e-6 -> storage pays
but is taxed: next changes the measured error term (boundary weight C_F via the edge loss, Astra eq 19); tax >= 4.1e-6 -> the loop
uses sgn psi_P and the angle closes on storage.

## S2a RESULT 2026-11-01 (Paderborn 4085740, 0.28 H100-h; CPU 17641159/60, 17641316; /scratch/a/A.Otaifi/ansatz_runs/sign_s2/; verified by me)
XL CNN trained on s_G, samples from the loop's augmented theta_bar guide. Orbit order identical to the loop tables (E_var check 4e-16).
w_T 1.07e-6 (6.5% of orbits wrong, all in the tail); C_F 1.08e-5/site. Loop guide S B e^{c* f_J[B;S]} vs s_G, per site:
theta_bar 5.068e-6 vs 4.644e-6 (tax 4.25e-7, c* 4.0); theta(1200) 5.216e-6 vs 4.786e-6 (tax 4.30e-7, c* 3.9).
PASSES the 0.5e-6 bar by 15%. SEED 2 (Paderborn 4085913, new init and samples; v2_S_seed1.json, verified): tax 4.20e-7 / 4.26e-7, w_T 1.12e-6; seeds agree to 5e-9 in energy. Predictions: w_T 2-8e-6 missed (better); tax 1-4e-6 missed (better); tax < 4.1e-6 held.
Slope tax/w_T = 0.40 (R1c XL 0.82, m2 0.44). Worker's note, not verified by me: s_G = -sgn psi0 up to weight 8.4e-7, so the
competitor's one-step sign is nearly the exact ground-state sign, and this target is ground-state-like (cf. sign_learnability gs vs m2).
The stored loop at 6x6 (one seed) is 5.07e-6, still below the competitor's 5.57e-6.
Next: (1) seed 2 DONE, agrees; (2) the deployable class (complex-PP phase, fast det4 updates),
designed on paper first; the XL CNN is the accuracy reference, not deployable at 14x14 (board 23).

## S2b (RUNNING from 2026-11-01, worker; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_s2b; inside the lead's S2 budget, ~2.4 H100-h left)
Why: the Jacobi guide needs S at every two-swap configuration z (walls of f_J at each neighbour y), d^2 ~ 1.5e5 per walker move at
14x14; an XL CNN evaluation there is ~1.7e8 MAC (no cone saving: a 6-layer 3x3 cone covers the 14x14 torus), so ~3e13 MAC per move.
The deployable class needs O(1)-in-N two-swap updates (board 23; Astra eq 17-18):
 (i) complex-PP phase: S = M sgn Re(e^{-i theta0} P/|P|), P = sum over the 576 images of Pf[F(gx)], F complex, no backflow, own
     parameters (independent of the amplitude net); two-swap ratio via det4 with the cached inverse, same cost class as the amplitude.
 (ii) one-layer convolutional complex RBM phase, Im log R = sum over windows: a two-swap updates O(C k^2) hidden fields.
Training as S2a (teacher samples, beta 0.5, one-swap neighbours, logistic loss on the margin s_G(x) Re(e^{-i theta0} P)/|P|),
complex random init (Astra: a real init sits at a zero-gradient extremum). Graded as S2a.
Prediction (before any number): (i) w_T 3e-6-2e-5, tax 1-8e-6 [central 3e-6; passes 0.5e-6: 15%]; (ii) worse than (i) unless
C >= 32 channels with k = 5 [30%]. Evidence: A20 (VMC-trained PP sign, w 2.4e-5 vs exact), sign_learnability (gs at N36 to 1e-3
relative needs ~30k CNN parameters; the PP has ~2.6k).
Decision: (i) or (ii) tax <= 0.5e-6 -> the deployable stored sign exists at 6x6; report and close the angle at this size, next
is 8x8. Both tax >= 4.1e-6 -> no deployable class beats the free sign: the loop's scale claim must use sgn psi_P or a faster
sign class (name the term first). Between -> storage pays with a tax; report the trade to the lead.

## S2b RESULT 2026-11-02 (Paderborn 4086773 PP, 4086774/4086902 RBM, 0.99 H100-h; LMU 17641815, 17642239; /scratch/a/A.Otaifi/ansatz_runs/sign_s2b; verified by me)
(i) complex-PP phase, 2593 params (full f, no translation tying), Marshall explicit: w_T 2.92e-6, C_F 2.69e-5/site; loop grade
theta_bar 6.271e-6 (tax 1.63e-6), theta(1200) 6.450e-6 (tax 1.66e-6), c* 4.0. BETWEEN: fails 0.5e-6, beats the free sign (8.76e-6) by 2.5e-6,
but the stored loop (6.27e-6) is ABOVE the competitor's 5.57e-6. Held-out loss still falling 4% over the last 20% of a schedule that
reached lr 0: the measurement is not at plateau. Slope tax/w_T 0.56 (XL 0.40): the named term is w_T, the class's tail error.
(ii) conv complex RBM (k 5, C 32, 1665 params): did not train (accuracy 0.500, two runs, lr 3e-3); NOT MEASURED, not a capacity result.
Predictions: (i) tax 1-8e-6 held, pass 15% did not pass; w_T band just missed (better).
## S2b' (completing the measurement; inside S2 budget, 1.45 H100-h left; pre-registered before any number)
(i') warm continuation of the PP to a held-out plateau (change < 1% over 20% of steps), <= 0.5 H100-h: predicted tax 1.2-1.6e-6 [70%].
(ii') conv RBM at lr 3e-4, otherwise as (ii), <= 0.15 H100-h: predicted trains (accuracy > 0.9) [60%], tax 2-8e-6 if it trains.
Decision after S2b': best deployable tax <= 0.5e-6 -> pass; else the deployable stored sign costs ~1.5e-6/site at 6x6, which erases
the loop's 6x6 margin over the competitor: report to the lead with the trade, and the next term to change is the class capacity on
the tail (a fast class with more tail resolution: PP x conv-RBM phase product, both O(1) updates), proposed, not run.

## STEP-BACK 2026-11-02 (PI request via the lead; Astra cj-ffe80dbfda01, /scratch/a/A.Otaifi/astra/signstep/EVIDENCE.md, read)
Astra: continue; change the TRAINING before the class. The PP was under-trained (lr -> 0 while the held-out loss was still falling).
The loss was a uniform per-configuration BCE, not the edge loss of Astra's eq 19 (mine: S2b brief specified it that way, my error);
60% of the PP's wrong weight sits outside the training set. No representability barrier is shown.
Two tests, pre-registered here before any number:
T-OTF (lead's idea; CPU; runs first): do not store s_G; compute it at the walker's neighbours (d^2, fast det updates of psi_P), with
the Jacobi walls from the free sign sgn psi_P (no d^3). Guide = s_G B e^{c f_J[B; sgn psi_P walls]}, theta_bar and theta(1200), c rescanned.
Predictions: lead 5.0-6.0e-6; mine 5.5-7.0e-6 (central 6.2e-6: the walls of sgn psi_P differ from s_G's on 11.6% of orbits; V1 showed
the walls carry ~4e-6 between the two signs). Useful iff < 5.57e-6 (beats the competitor) at no storage.
T-EDGE (Astra rank 1; GPU <= 0.5 H100-h per arm): edge loss L = sum_pairs w_xy softplus(-4 y_x y_y cos(phi_x - phi_y)) / sum w
+ 0.1 * mean_x softplus(-4 y_x cos(phi_x - theta0)), w_xy = |H_xy| a_x a_y / q_x for x ~ q (tempered teacher, beta 0.5), y in x's shell;
refreshed teacher samples (new seed); warm start from the S2b PP; constant lr 3e-4 then a short decay. CONTROL = S2b' (i'): the same
start, loss and schedule, uniform BCE, matched budget. Predictions: Astra tax 0.4-0.9e-6; mine 0.8-1.4e-6; edge beats the control by
>= 0.2e-6 [55%]. Kill (lead's): no gain over the control, or settled tax >= 0.93e-6.

T-OTF RESULT 2026-11-02 (CPU 17642561 control, 17642562; /scratch/a/A.Otaifi/ansatz_runs/sign_otf/otf_sGsP.json; verified by me):
guide s_G B e^{c f_J[B; sgn psi_P walls]}: theta_bar 6.483e-6 (c* 3.5), theta(1200) 6.644e-6 (c* 3.4); +1.84/1.86e-6 over s_G's own walls.
Controls reproduce v1_sG. Lead's 5.0-6.0e-6 missed; mine 5.5-7.0e-6 held. Above the competitor (5.57e-6) and above the stored PP
phase (6.27e-6): on-the-fly s_G with free walls is NOT useful. The Jacobi walls must match the guide sign (Test X lesson, again).

## TESTBED QUESTION (PI 2026-11-02: agree with lead and Astra what to test storage on)
Verified by me (exact ED sign sg0, N36 data; p0-weighted wrong weight): Marshall 1.96e-2, s1 7.2e-6, s_G 8.4e-7. At 6x6 from psi_P one
signed Lanczos step already gives a near-exact sign: the loop never updates it, so 6x6-from-psi_P cannot test stored sign UPDATES.
Lead's view: 8x8 infeasible for a 0.5e-6 tax (8x8 FN p=0 2.8e-6/site per 0.4 H100-h -> 1e-7 needs ~800x); test a MOVING target at 6x6
with exact grading: 2-3 sign rounds S_{k+1} = sgn[G_k(1 + alpha_k(E_L[G_k] - E))], G_k the stored guide, each stored by the deployable
class and fed forward, from a start where one step changes the sign on a scale-like weight (weaker psi_P checkpoint or sgn psi_P;
not Marshall). Readout: does E_FN still fall per round, and does the tax accumulate. Astra cj-ed149d8d5be8 asked blind.

## DECISION (PI 2026-11-02, after lead and Astra cj-ed149d8d5be8 /scratch/a/A.Otaifi/astra/sign_target/ASTRA_target.md): MOVING-TARGET TEST at 6x6
Bar (ii): per sign round k, tau_k <= 0.25 Delta_k (Delta_k = e_keep - e_teacher, tau_k = e_stored - e_teacher, each sign with its own
walls, matched amplitude), for three useful updates; and the stored loop keeps >= 75% of the cumulative gain of the same loop without
storage. Two storage seeds. Deployable class only. FIXED AMPLITUDE first (refit only if storage passes).
STEP 0 (qualify a start; CPU; pre-registered before any number): candidate starts = existing exact tables of weaker guides in
Chatty/runs/rbmpp6 (PP-only rpTabPP, rpTabB1/B2, and A for reference). Fixed B = |psi_start|. Chain, exact, no storage:
S_0 = sgn psi_start; G_k = S_k B e^{c_k f_J[B; S_k]} (c_k by exact scan, reported as optimistic); S_{k+1} = sgn[G_k (1 + alpha_k(E_L[G_k] - E_k))],
alpha_k = Ritz one-step Lanczos as in lp6x6.py / test_x.py, E_k = E_var[G_k]. Readouts per k = 0, 1, 2: d_k = Pr_pT(S_{k+1} != S_k),
ED mismatch of S_k, e_keep = E_FN[G_k-type guide with S_k], e_teacher = same with S_{k+1}, Delta_k.
Qualifies iff for k = 0, 1, 2: d_k >= 1e-5 and Delta_k >= 0.5e-6/site.
Prediction: table A fails at k = 1 (S_1 = s_G-like, near exact; d_1 < 1e-5) [80%]; the PP-only table qualifies [55%].
If none qualifies: the 6x6 learned-guide family cannot host three useful sign updates; report to the PI with the chain numbers
(then the 8x8 snapshot test (c) is the only route).

## S2b'/T-EDGE RESULT 2026-11-02 (Paderborn 4087758, 4089690, 4087759; sign_s2b/v2_S_pp2.json, v2_S_edge.json; verified by me)
PP phase to plateau (control): tax 1.447e-6 (theta_bar) / 1.481e-6, w_T 2.57e-6. Edge loss: 1.651e-6 / 1.687e-6, w_T 2.89e-6.
T-EDGE KILL FIRES (no gain over the matched control; settled tax >= 0.93e-6). More training gained 11% (1.63 -> 1.45e-6).
Conv RBM at lr 3e-4: held-out accuracy 0.771 (< 0.9), not graded. One seed each.
## STEP-BACK 2 (2026-11-02; two failed fixes of the PP-phase storage: more training, edge loss)
1. Verdict: change the evidence, not the loss: separate representability from generalisation before any further training variant.
2. Thought: 61% of the PP's wrong weight sits on orbits it never saw, train/held-out loss 0.062/0.081, and the edge loss started
   at its own optimum (batch loss 0.0253 -> 0.0247). My guess, written before the search: generalisation in the tail, not capacity.
   It agrees with Westerhout et al. arXiv:1907.08186 (abstract only): for frustrated magnets, generalisation from a subset, not
   expressibility, is the bottleneck, and the sign is harder than the amplitude. What 6x6 hides: at 14x14 the training set is a vanishing
   fraction of the space, so generalisation is the scale question anyway.
3. Cheapest next test (FULL-SET FIT, ~0.5 H100-h): train the same PP phase on ALL 15.8M orbits (teacher-weighted, no held-out), grade w_T
   and the tax. Prediction: w_T drops to 0.5-1.2e-6 and the tax to 0.3-0.7e-6 (generalisation) [55%]; if w_T stays >= 2e-6, the PP class
   cannot represent s_G to the bar (capacity), and the next step changes the class (parity features, Astra rank 2), not the data.

## CORRECTION to STEP-BACK 2 (2026-11-02; independent Opus review /scratch/a/A.Otaifi/astra/sign_warm_opus/OPUS_warm.md)
My 'generalisation' reading was wrong: the statistic I read it from ('61% of wrong weight off the training set') is 76% for the passing
XL too, so it does not discriminate. Clean test (reviewer, CPU): error rate on own training draw vs a second draw of the same law: PP
1.60% vs 1.72%, XL 0.75% vs 1.16%. The PP UNDERFITS (capacity). The warm start W is ill-posed: psi_P's RBM is complex and carries sign;
the PP-only start is wrong on ~9e-6 of teacher weight. Rule adopted: compute any diagnostic on the passing control first.
## T-CAP (PI 'agreed go' 2026-11-02; consensus with the Opus reviewer ~75%; pre-registered before any number; <= ~5 H100-h)
Arms, each trained to the plateau rule (held-out change < 1% over the last 20% of steps, then 10% linear decay), caps from measured
step counts (1-PP plateau took ~1.0 H100-h: pp 0.59 + pp2 0.41):
 (1) 1-PP phase, NEW random seed, same history as pp + pp2 (cosine run, then warm constant-lr phase), cap 1.0 H100-h: seed scatter.
 (2) 2-PP sum phase, P = P_a + P_b (two independent complex pairings, ~5.2k params), random init, cap 2.0 H100-h: capacity.
 (3) sgn psi_P x sgn(Re(e^{-i theta0}(P_a + P_b))/|.| + kappa), kappa learned from 1.5 (starts exactly at sgn psi_P), cap 2.0 H100-h:
     the PI's step-by-step hypothesis at the same capacity as (2).
Same data, loss (uniform BCE on the margin), grading as S2b (exact FN tax inside the loop guide, c rescanned, theta_bar and theta(1200)).
Decision: scatter s = |tax(1) - 1.447e-6|. Capacity lever iff tax(2) <= tax(1) - max(0.3e-6, 2s). PI hypothesis supported iff
tax(3) <= tax(2) - max(0.3e-6, 2s). An arm that hits its cap is 'not at plateau' and its comparison is not read.
Predictions (lead, before any number): (1) 1.35-1.55e-6; (2) 1.0-1.3e-6 [55% capacity lever]; (3) within 0.3e-6 of (2) [60%].
Reviewer: T-RES 1.0-1.5e-6, <= 1.0e-6 at 20%.
Amendment (takeover, before any number): arm (3) margin normalised l = sP M (m_res + kappa)/(1 + |kappa|) so |l| <= 1 as in (2);
moved to theorie A40 (Paderborn ETA 2 days), caps scaled by the measured 2.2x A40/H100 ratio: (1) 2.2, (2)-(3) 4.5 A40-h each.

## STEP 0 RESULT 2026-11-02 (CPU 17652276-79, 17659148; /scratch/a/A.Otaifi/ansatz_runs/sign_q0/q0_*.json; verified by me)
Fixed amplitude B = |psi_start|, exact chain, no storage (E_FN - E0 per site):
| start (E_var) | k | d_k | Delta_k | ED mismatch S_k -> S_{k+1} |
|---|---|---|---|---|
| A (4.74e-5) | 0 | 1.67e-6 | 1.73e-6 | 1.10e-5 -> 7.8e-7 |
| PP (6.30e-5) | 0 | 2.16e-6 | 2.20e-6 | 2.38e-5 -> 3.8e-6 |
| B2 (1.54e-4) | 0 | 5.31e-6 | 5.27e-6 | 9.25e-5 -> 1.85e-5 |
| B1 (3.87e-4) | 0 | 1.30e-5 | 1.14e-5 | 3.12e-4 -> 6.4e-5 |
| B1 | 1 | 3.51e-5 | -4.3e-7 | 6.4e-5 -> 6.1e-5 |
Control: A's c = 0 step reproduces s_G exactly (alpha -0.18338). NO START QUALIFIES (pre-registered d_k >= 1e-5 and Delta_k >= 0.5e-6
for k = 0, 1, 2). Predictions: A fails at k = 1 MISSED (fails at k = 0 on d); PP qualifies MISSED.
Reading (CORRECTED after Astra cj-35a7f4402d6c): A, PP and B2 stopped on the d gate, so 'only the first step pays' is UNTESTED for them; the second (B1, k = 1) moves the sign on 3.5e-5 of the weight and LOSES
energy. This is A4 again (TRIED_IDEAS: a second Krylov step at fixed modulus fails; 'K1 -> FN refresh -> projected K1'): a sign step
pays only with a magnitude matched to it. So the fixed-amplitude moving-target test, as the PI and I set it up, cannot host several
useful sign updates. I should have checked A4 before proposing 'fixed amplitude first'.

## STEP 0' (AMENDMENT, takeover 2026-11-02, Astra cj-35a7f4402d6c /scratch/a/A.Otaifi/astra/sign_q0/ASTRA_q0.md, 85%; pre-registered before any number)
The original step 0 FAILED its registered gates; that stands. Amendment: the d_k >= 1e-5 gate is dropped as a qualification veto (no
conversion from vertex mass to FN energy; A gains 1.73e-6 at d 1.67e-6); Delta_k >= 0.5e-6/site for three rounds is kept and not lowered.
Start B2 only (largest first gain among the d-stopped starts). Two arms after the shared round 0:
 (a) fixed base B (as step 0);
 (b) exact refresh after each sign step: B_{k+1} = |Phi_FN[J(B_k, T_k)]| / sqrt(n_orb), one converged FN solve, J(B,S) = S B e^{c* f_J[B;S]}.
Grade each round at a COMMON amplitude: Delta_k = F_{B_k}(S_k) - F_{B_k}(T_k) (refresh lowers E_FN even at unchanged sign, so post-refresh
falls do not count). Stop an arm at the first Delta_k < 0.5e-6. Cap 48 CPU core-h. Sensitivity: the fJ-undefined rows and the 1e-15 floor.
Predictions (lead, before any number): (a) fails at k = 1 [65%]; (b) three useful updates [45%].
Decision: an arm qualifies -> propose the storage test on it to the PI at check-in (no GPU in takeover beyond the T-CAP default);
neither -> stop the qualification search, report the chain numbers; no more starts, no alpha change, no size change in takeover.

## STEP 0' RESULT 2026-11-02 (CPU 17662380/1, 27 core-h; /scratch/a/A.Otaifi/ansatz_runs/sign_q0r/q0r_{a,b}.json; verified by me)
B2 start, per site above E0, Delta graded at a common amplitude. Round 0 (shared, reproduces q0_B2): Delta_0 = +5.27e-6.
(a) fixed B, k = 1: Delta_1 = -7.6e-8 (d 4.6e-6). (b) exact refresh: refresh alone lowers F(S_1) 5.88e-5 -> 3.13e-5; then
k = 1 sign step Delta_1 = -2.39e-6 (d 1.4e-6). NEITHER QUALIFIES. Floor/fJ-row sensitivity <= 9e-13. Predictions: (a) fails at k = 1 held;
(b) three useful updates missed. Not checked: c-scan resolution at T_1 (c* moved 5.2 -> 3.0).
Reading: in this 6x6 learned-guide family (A, PP, B1, B2), ONE signed-Lanczos sign step carries all the sign gain that exists;
every second sign step measured (B1 fixed, B2 fixed, B2 refreshed) gains <= 0 while the amplitude refresh gains 2.7e-5. The 6x6 loop
therefore needs ONE stored sign (the s_G type, already shown storable by the XL CNN at 0.42e-6), not a moving one; a moving-target
storage test cannot be hosted at 6x6. Whether further sign steps pay at 14x14 is open and not testable here.
Per the pre-registered rule: qualification search STOPPED (no more starts, no alpha change, no size change in takeover).

## NEXT QUESTION AT 8x8 (Astra cj-9be89de86cff, /scratch/a/A.Otaifi/astra/sign_8x8/ASTRA_8x8.md, 90% in the sequence; awaiting the PI)
Test whether a second sign step pays at 8x8 BEFORE any storage. VMC cannot judge it (exact 6x6 counterexample, B2 first update: FN gain
+5.27e-6, VMC gain -2.04e-6 on the same guides), so FN differences are needed, which means a paired FN estimator validated against exact
6x6. Gates, each a stop point: (1) time the full 8x8 teacher (nested shells up to the 5th), <= 0.25 H100-h; (2) validate paired FN
differences at exact 6x6, <= 48 CPU core-h (+1-2 days of building the driver); (3) 8x8 pilot, <= 1.75 H100-h; (4) second-sign FN
comparison, <= 8 H100-h; (5) storage only if (4) is positive, <= 16 H100-h. Total cap 26 H100-h. Lead's view: run gates (1)-(2) only,
then decide.

## GATES 1-2 (PI 'go with what you both agree on', 2026-11-03; pre-registered before any number)
GATE 1 (teacher cost, <= 0.25 H100-h; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_g1): with the M1 8x8 RBM+PP checkpoint, time complete
GFMC rows for the keep guide G1 = S1 B e^{c f_J[B;S1]} (S1 = one signed-Lanczos sign of psi_M1) and the teacher guide with T1 = sgn step(G1),
each with its own walls, on ~50 held-out roots: deduplicated base queries per row and seconds per row on one H100, and the ratio q to M1's
p=1 row cost (results/m1_8x8). Prediction: keep row 3 shells, teacher row 5 shells; q(teacher) 10-300 [60%].
Rule: q <= 1 -> gate 3 needs kappa <= 0.048; 1 < q <= 5 -> continue only if gate 2 gives kappa <= 0.048/q; q > 5 -> stop the 8x8 FN route
(needs kappa < 0.01, not credible without evidence) and report.
GATE 2 (paired FN estimator at exact 6x6, <= 48 CPU core-h; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_g2): couple two FN populations
(common event randomness, coupled resampling, each arm's own rates and weights), difference over >= 4 independent pair ensembles.
Calibration set (exact differences known): B2 first update +5.27e-6; B2 fixed second -7.6e-8; B2 refreshed second -2.39e-6; S2a stored XL
vs s_G +4.25e-7; zero controls (same sign; global flip); broken control (wall term omitted) must fail.
Pass: every case within 2 SE of exact, replicated, blocking stable; report kappa = Var(paired)/Var(unpaired) at matched work.
Prediction: passes with kappa 0.05-0.3 [45%]; kappa below 0.048 [20%].
Decision after both: gate 3 (8x8 pilot, 1.75 H100-h) only if q*kappa <= 0.048; otherwise close the current investigation as
'second sign step at 8x8 unaffordable to measure with this estimator', 8x8 physics left open.

## PAPER CHECK: is our sign-update rule the wrong one? (lead, 2026-11-03; PI: at scale later sign updates must pay, so a rule that
## never pays at 6x6 is suspect; gates 1-2 PAUSED by the PI until this is settled)
Guide frame of G: E_L(x) = H_xx + V(x) - K(x), V = sum_blocked |H_xy| |G_y/G_x|, K = sum_kept |H_xy| |G_y/G_x|.
(1) Coordinate-wise FN rule (flip x alone, amplitude fixed): in the bound <a|H_FN|a> a kept bond gives -2|H|a_x a_y, a blocked one +2|H|a_x a_y,
    so flipping x lowers it iff V(x) > K(x), i.e. iff E_L(x) - H_xx > 0. Threshold: the off-diagonal local energy, no diagonal term.
(2) Our rule (sign of one signed Lanczos step): flip iff 1 + alpha(E_L - E) < 0, i.e. iff V - K > 1/|alpha| - kappa_x, kappa_x = H_xx - E.
    Its threshold is offset by theta_x = 1/|alpha| - kappa_x, which depends on x through the DIAGONAL energy (1/|alpha| ~ 11-13 here).
    Tail configurations (kappa_x > 1/|alpha|) are flipped even when V < K (wrong by (1)); low-kappa configurations are under-flipped.
    In the full Lanczos vector those wrong flips carry magnitude |1 + alpha(E_L - E)|, small near the threshold, so they are harmless;
    extracting the SIGN alone and rebuilding the magnitude with the Jacobi factor drops that protection.
(3) Mechanism for 'first step pays, second does not': the first step's flips include clear V >> K flips that pass any threshold; once
    those are done, the remaining flips are marginal, and the theta_x offset errors dominate.
Prediction (falsifiable, cheap, existing B2 tables, CPU ~2 h): (a) of the fixed-arm second step's flip weight (T_1 != S_1, p_T-weighted),
>= 50% has V - K < 0 under the parent G_1 [60%]; (b) the rule-(1) sign at the same B gains >= 0.5e-6/site where ours lost 7.6e-8 [40%;
risk: A27, greedy local flips fail under imperfect amplitudes]. Kill of the mechanism: (a) < 20%.
Re-think (lead, 2026-11-03, before Astra):
- (1) is exact as the first-order FN change only if the FN ground state u is close to the guide a. In general the per-bond weight is
  (u_x sqrt(a_y/a_x) + u_y sqrt(a_x/a_y))^2 (Astra eq 3, cj-344a55c0d108), not 4 a_x a_y. So rule (1) is right after an exact refresh
  (u ~ a) and only approximate at fixed B.
- Simultaneous flips: (1) and (2) both decide x alone; two flipped neighbours leave their shared bond unchanged, so Jacobi-style
  updates of all x at once can over-flip clusters (same for both rules).
- Prior art: A27 (greedy signed-bond flips recover 94% of the K1 gain with exact amplitudes, fail at log-amplitude noise 0.3) and A21
  (signed-bond heuristic gives 0 gain in a 20-site chamber transfer). So rule (1) depends on the amplitude's tail accuracy; the test must
  report it.
- Interpretation: (2) is the right sign for the magnitude |1 + alpha(E_L - E)| a; we pair it with a different magnitude (B e^{c f_J}).
  This is the Test X lesson again: a sign must be chosen for the magnitude it will be used with.
Lead's review (2026-11-03): the algebra holds (re-derived). Competing explanation: after step 1 the sign is near exact, so there is nothing
left to fix and any rule's errors dominate. (Against it: B1 after step 1 is 6.4e-5 from ED, 80x s_G, and its step 2 still loses.)
Lead advises against adopting V > K (greedy, single-site, tail ratios: the A27/A21 failure mode) and against pairing the Lanczos sign
with the Lanczos magnitude (that is the competitor, and R0 failed with a stored sign).
T-RULE (lead's design; pre-registered BEFORE Astra's review; CPU ~10 core-h; existing tables; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_rule):
cases B1 k=1 fixed, B2 k=1 fixed, B2 k=1 refreshed. (i) Classify each step-2 flip (T != S) as toward or away from the ED sign, p_T-weighted,
histogrammed by kappa_x and by V - K under the parent. (ii) Hybrid rule: flip iff (Lanczos rule AND V > K), same magnitude; graded Delta.
Prediction (offset story): >= 60% of the away-flip weight lies in the window theta_x < V - K < 0; hybrid Delta >= 0 in all three cases [45%].
Kill: away-flip weight in the window < 30%, OR hybrid Delta < 0 in >= 2 of 3 cases -> the offset is not the cause.
Review: the derivation goes to an independent reviewer to break before the CPU check (agreement point 6).

## T-SPLIT (PI go 2026-11-03; lead's call after the project lead's and Astra's reviews; pre-registered before any number; CPU <= 8 core-h)
Astra cj-807a618b54f5 (/scratch/a/A.Otaifi/astra/sign_rule/ASTRA_rule.md): the offset algebra is right, but 'V > K lowers E_FN' is false
in general (counterexample); the certificate uses the current FN state u (cut score Q). B2 fixed: 97.7% of the second step's flip weight
has V - K < 0 (first step 44%); refreshed: 48%. The hybrid H = Lanczos AND V > K certifiably improves frozen-magnitude FN in B2 fixed,
by >= 7.8e-9/site.
Lead's judgement: B2 fixed is a near-null case (loss 7.6e-8); the real loss is B2 refreshed (-2.39e-6), so the decisive split is there.
Split (Astra eq D): loop change = [E_FN(T, a) - E_FN(S, a)] at the FROZEN parent magnitude a + [rebuild of T's Jacobi magnitude].
Solves, both B2 arms at k = 1: (1) E_FN(L, a) with L = the Lanczos sign T_1, at the parent's frozen a = B e^{c_S f_J[B;S]}
(refreshed: B = B_1, c_S = 5.2; fixed: B = B_0, c_S = 4.7); (3) the hybrid H in the deployable family: its own f_J, c in {3.0, 4.0, 4.7, 5.2}.
Prediction (refreshed arm): (1) frozen sign change in [-5e-7, +2e-7]/site, so most of the -2.39e-6 comes from the rebuild [65%];
(3) H also loses in the rebuilt family [60%].
Decision: |frozen change| < 0.5e-6 and the loop loss is large -> the REBUILD causes it: hand to the project lead (loop design), not this
angle. Frozen change <= -1e-6 -> the FLIP choice causes it: next is a sign rule matched to its magnitude (certificate Q). H gains >= 0.5e-6
in the rebuilt family -> candidate rule, to the lead.

## T-SPLIT RESULT 2026-11-03 (CPU 17683003/4, 17685127, 5.2 core-h; /scratch/a/A.Otaifi/ansatz_runs/sign_split/split_{a,b}.json, diag/; verified)
Energy change per site (positive = loss): fixed arm: frozen-magnitude sign change +6.2e-8, loop +7.6e-8 (both ~0). Refreshed arm: frozen
sign change -3.49e-7 (a GAIN), loop +2.39e-6. Prediction (1) held.
BUT the refreshed loop number is an ARTIFACT of the Jacobi family: orbit 148821 has B_1 ~ e^{-37.9} and no kept bond under S_1
(f_J undefined, set to 0); T_1 flips it, giving f_J = +16.5, so at c >= 3 that one orbit carries 1 - 1e-9 of the guide weight
(diag/collapse_T1B1.json, w_top1 0.999999999 at c = 3). The step 0' refreshed Delta_1 = -2.39e-6 and the H grade in that arm are INVALID.
Corrected reading of step 0': the second sign step gains 0.35e-6/site at frozen magnitude in the refreshed arm and ~0 at fixed B. That is
below the 0.5e-6 'useful' bar, but it is not a loss, so 'every second step loses' is withdrawn; 'gains little at 6x6' stands.
The Jacobi factor is unbounded on tiny-amplitude orbits (f_J ~ ln of a neighbour sum over a tiny B), and a sign flip there can make one
orbit dominate. This is a loop-design defect, handed to the project lead. Not checked: whether any earlier stored-sign grade (S2a, S2b, R1c)
touched such an orbit (their scans were smooth and their energies sane).

T-CAP INTERIM 2026-11-03 (verified from sign_tcap/v2_S_sum.json): arm (2) 2-PP sum, at plateau (17451 steps): tax 2.758e-6 (theta_bar),
2.806e-6 (theta(1200)); w_T 4.65e-6, C_F 3.75e-5. WORSE than the 1-PP's 1.447e-6, so the 'capacity lever' cannot fire whatever arm (1)'s
scatter is, unless s > 0.65e-6. Prediction (2) 1.0-1.3e-6 MISSED. Arms (1) a1pp2 17693076 and (3) res_m4 17678710 running on A40.

T-CAP AMENDMENT 2026-11-03 (lead, before any arm-(3) number): arm (3) as specified was frozen by construction. m_res in [-1, 1], so with
kappa > 1, sgn(m_res + kappa) = +1 everywhere; kappa rose 1.5 -> 3.38 by step 1260. My spec error (and the reviewer's design). Cancelled and
redesigned: l = sP M (1 + A m_res)/(1 + A), A = softplus(.) >= 0 from 1e-3. It starts exactly at sgn psi_P, and flips need A > 1. Prediction
and decision rule unchanged.

## RE-GRADE WITH FIXED f_J (lead's request 2026-11-03; ansatz/code/fj_fix.py mode b1: rows with no kept bond become nodes;
## c_eff = c min(1, f0/|f_J|), f0 = the 0.9999 quantile; pre-registered before any number; CPU <= 24 core-h; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_fix)
Re-grade with the fixed family, at a common B, c rescanned: B1 k=0 and k=1 (fixed B); B2 k=0, k=1 fixed, k=1 refreshed (B_1 recomputed with the
fixed family). Same sign sequences T_k as before (q0_B1s, q0r); controls: the s_G guide unchanged to <= 1.2e-8 (lead's check).
Predictions: B2 fixed k=1 |Delta_1| < 0.2e-6 [75%]; B2 refreshed k=1 Delta_1 in [+0.1, +0.7]e-6 [55%]; B1 fixed k=1 Delta_1 >= 0 [50%];
first steps stay >= +1.5e-6 [80%].
Decision: every second-step Delta_1 < 0.5e-6 -> 'the second sign step gains < 0.5e-6/site at 6x6' CONFIRMED (no longer 'loses');
any Delta_1 >= 0.5e-6 -> the claim is WRONG: report the case, and a moving-target test becomes hostable at 6x6 from that start.

## FIXED-f_J RE-GRADE RESULT 2026-11-04 (CPU 17696058/9, 18.3 core-h; /scratch/a/A.Otaifi/ansatz_runs/sign_fix/fix_B{1,2}.json; verified by me)
Fixed Jacobi family (fj_fix.py b1), common B, c refined to 0.1; top-1 orbit weight <= 9.3e-3 in all grades (no collapse). Delta per site:
B1 k=0 +1.137e-5, B1 k=1 fixed -4.31e-7; B2 k=0 +5.27e-6, B2 k=1 fixed -7.6e-8, B2 k=1 refreshed +3.94e-7 (old -2.39e-6, artifact).
CONFIRMED (pre-registered rule): no second sign step reaches 0.5e-6/site at 6x6 (range -0.43 to +0.39e-6); first steps 5.3-11.4e-6.
Predictions: B2 fixed held; B2 refreshed held; B1 >= 0 missed; first steps held. Not checked: a separate c minimum below 3.

T-CAP RESULT (arms 1-2) 2026-11-04 (verified from sign_tcap/v2_S_a1.json, v2_S_sum.json):
| arm | tax theta_bar | tax theta(1200) | w_T |
|---|---|---|---|
| 1-PP seed 0 (S2b', H100) | 1.447e-6 | 1.481e-6 | 2.57e-6 |
| 1-PP seed 1 (arm 1, A40) | 0.847e-6 | 0.865e-6 | 1.72e-6 |
| 2-PP sum (arm 2) | 2.758e-6 | 2.806e-6 | 4.65e-6 |
Seed scatter s = 0.60e-6 (one pair; different hardware and phase caps). Capacity lever: NO (the sum is worse than either 1-PP seed).
Predictions: arm 1 1.35-1.55e-6 missed (0.85); arm 2 missed. Reading: at this class size the training seed moves the tax by 0.6e-6, as much
as anything else tried; a summed pairing trains worse, not better. Neither a capacity nor a loss change has beaten seed noise.
Arm 3 (residual, redesign 2): A stalls at 0.08 (cos steps 3780-4410), far below the 1 needed to flip any orbit; held-out stays exactly
sgn psi_P. Mechanism: the gradient on m is scaled by A/(1+A), and the 88% agreeing orbits pull A down, so m cannot learn the flips while
A is small: a saddle. This is A10 again: learning only the flips on top of a fixed base does not train. Second failed parametrisation of the
residual -> step-back on arm 3; recommend cancelling 17697011 (it will reproduce sgn psi_P, tax ~4.1e-6) to save ~6 A40-h (PI's call).

## STEP-BACK 4 (2026-11-13 ~19:45; trigger: second failed stored-mask design for T-STRONG, stage-0 threshold sweep then S1/S3)
1. Verdict: SWITCH the next T-STRONG step from "a better mask" to "measure the ceiling": G(-5) = E_FN[s306 with exact one-step sign s_G at |s306|^2 decades <= -5] - E_FN[s306],
   paired estimator, nothing stored. Every mask test so far was bounded by G_exact, which is an ESTIMATE (0.5-3e-5, line "Size of G_exact"), never measured for s306.
2. Thought that changed it: a stored mask can only reach G minus its storage loss; T-NODE (A49) already found no node gain from the exact sign at d <= -7 on |M1| (+8.0(4.1)e-6).
   Cut formula: boundary weight ~ a_x a_y, so d -5/-6 (flip rate 0.22% / 0.94%) carry ~100x more weight per flipped bond than -7; the untried gate is -5, not a better classifier.
   Literature (3 queries): Clark & Changlani arXiv:1404.2296 (abstract only) combine FN + Lanczos steps on tensor networks (triangular Heisenberg, up to 57% of remaining
   energy); nothing on the FN gain of a one-step sign near a strong trial. My guess stands as unpublished.
3. Cheapest next test: build a gated-exact-sign provider for s306 in paired_fn + timing probe (worker, <= 0.5 A40-h + CPU); then one paired run sized from the timing.
   REGISTERED (before any number): gain -Delta >= 1e-5 30%; |Delta| < 3e-6 40%; between 30%. KILL for the T-STRONG stored-mask path: 2-sigma upper bound on the gain < 5e-6
   -> nothing at a strong 8x8 start is worth storing; the angle's weight goes to the bad-start loop at larger L (PI's scalability question).
   Passed over: base-feature head with u_rel (Astra's top representation) -- deferred until the ceiling is known; Astra (2) on S1/S2 (parked).
   Opinion for the PI (mine, ~65%, off the critical path as T-STRONG stands): the PI's stated edge is LARGE L from a bad start; T-STRONG at 8x8 targets ~1e-5/site at best.
   The scalability test (T-BAD storage loss vs L) matters more; its cost is not yet sized.

## G(-5) BUILD + TIMING RESULT 2026-11-13 (cip 17967173, 0.33 A40-h; paired_fn/gated/{controls23.json,timing_a40s24/result.json}; controls read by me)
 Provider ansatz/code/paired_fn/gated_sign.py (GatedGuide, constants from consts_s306_p1.json sha 54add61c, MREF -78.46170). Controls pass and fail when broken:
 gate -inf vs A: Delta 0 over 20 blocks (broken hashed flips: 0.056); gate +inf vs stage-0 K[s306] on 2699 states: 0 mismatches (alpha flipped: 433); gate -5 flip rates
 -5/-6/-7: 0.17(3)% / 0.88(7)% / 3.18(12)% vs stage 0 0.22% / 0.94% / 3.0%, 0 state-by-state disagreements.
 COST: paired gate -5 ~131 s/block vs 10.5 plain (12.5x), GPU-bound: 10.5% of walker neighbours sit at d <= -5 (~14 per row), each needs its own E_L. 600 blocks = ~22 A40-h.
 Precision: flipped neighbours ~0.7% -> separation like the pF 1e-4 probe (sigma 4.1e-6 per 600 blocks at rho 0.74). That detects the >= 1e-5 branch at ~2.5 sigma but cannot fire
 the registered kill (needs sigma <= 2.5e-6). Short restarted chains (T_c ~20 tau, rho ~0.9 by the validated model) give sigma ~2.5e-6 for ~26 A40-h. Beyond my 8 A40-h takeover
 default: decision with the lead (slot owner).

## G(-5) PRODUCTION (lead approved 2026-11-13, -5 gate as designed; registered before submission)
 Design: A = s306 (probe8 guide), B = gated_sign.py at d_gate -5; coupled paired engine; chain table of 4 restarted chains, each 20 burn + 150 measured blocks (dtau 0.1,
 ~17 tau per chain; validated rho model: mbar 0.94, rho ~0.9), distinct X0 starts and seeds from the s306 X0 pool. Errors from the 4-chain scatter (and pooled long-run variance;
 quote the larger). Target sigma ~2.5e-6/site. Registered outcomes as in STEP-BACK 4 (gain >= 1e-5 30%; |Delta| < 3e-6 40%); KILL: 2-sigma upper bound on the gain < 5e-6.
 Placement (lead): identical copy on Paderborn H100 (--qos=express_hpcalot, lead's grant, <= 40 H100-h) AND requeueable on the one cip a40-24gb slice, same chain table and seeds.
 RULE: the first copy to finish with done=true is THE result; the other is cancelled on sight; the two are one sample, never pooled. R1' takes the cip slice the moment its labels exist.
 Job ids: cip 17968152 (RUNNING from 2026-11-13 20:14, control passed; run dir runs/j1j2/sign_strong/g5/cip; setsid watcher g5_watch.sh, job_finish.sh last).
 Paderborn 4245313 CANCELLED by me unstarted: express_hpcalot GrpTRESMins gres/gpu:h100 = 1757 of 1800 min used (43 min left, cannot fit 8 h); normal/cont earliest start
 2026-11-18, after the cip copy's ~25 h. So the cip copy is the only copy; first-finisher rule moot. Broken-control abort of gated_prod verified (CPU smoke: max|delta| 8.6 -> ABORT exit 3).

## G(-5) RESULT 2026-11-15 (cip 17968152 COMPLETED, 4/4 chains; runs/j1j2/sign_strong/g5/cip/{result.json,ANALYSIS.md,gate/}; gate run by me, auto-analysis blocked: no brief)
- KILL FIRED (as registered): Delta = E_FN[B gate -5] - E_FN[s306] = +6.4e-6 +- 3.5e-6 /site (pooled; chain scatter 2.6e-6, chi2/dof 0.62); chains +2.8/+1.2/+11.7/+10.0e-6.
  Gain upper 2 sigma = +0.6e-6 < 5e-6 (t3 95%: +1.9e-6 scatter, +4.7e-6 pooled). quotable.py: NOT QUOTABLE (150 blocks/chain too few for its binning;
  binning levels flat, raw plot gate/dsite_raw.png flat). Burn: drop 50 measured +6.2(2.2)e-6; halves +2.0(5.0) vs +10.8(5.4)e-6. Leans COST at 1.8 sigma,
  same sign as T-NODE (+8.0(4.1)e-6, gate -7, different guide B0): not pooled (different guides/gates).
- Mechanism (equation, re-derived; the 11-03 offset derivation said the same, lead review delta 11-03): E_L - H_xx = V - K (violated minus kept bond weight).
  Single flip at x: dE_var = 4 a_x^2 (H_xx - E_L(x)); FN diagonal penalty changes by K - V. Helps iff E_L(x) > H_xx. Lanczos (alpha = -0.176) flips iff
  E_L(x) > E + 1/|alpha| = E + 5.68. At J2 = 0.5 min H_xx = -16 (Neel = stripe), so kappa_x = H_xx - E >= 15.9 for EVERY x: window E+5.68 < E_L < H_xx always open,
  each flip in it costs 4 a_x^2 (H_xx - E_L) > 0. Not checked: FN weight phi != psi, adjacent flips, the gate boundary (Astra ASTRA_node eq 5/7 is the FN form).
- Astra cj-8a965a47de4e (/scratch/a/A.Otaifi/astra/sign_g5) asked: kill arithmetic and error honesty, the equation, noise vs window, the hybrid F' = F & {E_L > H_xx}.
- Proposed next (NOT run, after Astra): VMC decomposition of (4/N) E_{|psi|^2}[1_F (H_xx - E_L)] into window and good flips at gates -5 and -7 (CPU/1 A40-h);
  prediction to register before it runs. Path closed for the Lanczos mask; F' is a new hypothesis, not a reopening.

ASTRA on G(-5) (cj-8a965a47de4e, /scratch/a/A.Otaifi/astra/sign_g5/ASTRA_g5.md, read in full) 2026-11-15: KILL STANDS as an operational stop for THIS target.
- Arithmetic re-done: 6.418, pooled 3.518, scatter 2.587 (e-6). Kill fails only if sigma >= 5.71 (1.62x). Blocking 1..30 shows no error growth.
  CORRECTIONS to me: blocks are 0.1 tau, so each chain is 2 tau burn + 15 tau measured (the ~100 was aggregate walker time). Drop-50 with the registered
  larger error is +6.15 +- 4.46 (not 2.24); gain upper 2 sigma +2.8e-6 < 5e-6, still fires. Pairing cancels noise, not relaxation or population bias;
  A=B = 0 cannot test either. p(two-sided, Delta = 0) ~ 0.07: zero is still plausible.
- The equation is right for an isolated flip, but "helps iff E_L > H_xx" is wrong for FN. Exact for a set F: dE_var = -4 sum_{bonds with ONE end in F} t_xy a_x a_y
  (my single-flip sum needs +8 sum over internal bonds). FN: Q(phi) = -sum_{dF} t a a (phi_x/a_x + phi_y/a_y)^2, Q(phi_B) <= dE_FN <= Q(phi_A).
  Counterexample (3 states, diagonalised): E_L > H_xx flip lowers E_var by 2/3 but raises E_FN by 1.02. So a variational gain does not imply an FN gain.
- Since H_xx > E + 1/|alpha| everywhere, F' = {decade <= -5, E_L > H_xx}: no Lanczos condition is left. Its single-flip proxy is <= 0 by
  construction (no test); only the boundary cut sum can fail. Astra: 20% that F' gains >= 5e-6/site.
- G(-5) is NOT a ceiling over stored masks: an imperfect mask can omit harmful flips and beat the exact one. The stop holds for "store the Lanczos labels".
- Provenance CORRECTION: s306 is RBM+PP (grade_bare.build_guide: PP2.from_rbmpp_npz), not a CNN. The 64x6 CNN was the S1/S2 stored sign net.
- Consequence for T-VARDEC: it measures dE_var only. Even a precise positive value shows a trial-energy mechanism, not the FN cost. FN needs Q(phi_A) (phi/a at
  both bond ends; forward walking), not yet designed.

## T-VARDEC (lead GO 2026-11-15, cip slice, <= 1 A40-h; REGISTERED before any number)
Exact identity (psi_B = psi_A - 2 psi_F, same |psi|, a^2 = |psi|^2/||psi||^2):
  dE_var = E_var[B] - E_var[A] = 4 sum_{x in F} a_x^2 (H_xx - E_L(x))  +  4 sum_{x != y in F} psi_x H_xy psi_y / ||psi||^2   (single-flip + adjacent-pair term)
         = E_{|psi|^2}[E_L^B - E_L^A]  (paired VMC, exact, no FN).  Per site: /64.  Window flips: x in F with E_L(x) < H_xx (each raises E_var).
Measure on s306 at gates -5 and -7: flipped |psi|^2-mass m_F; window share of m_F; single-flip term, pair term, and their sum vs the direct paired E_L^B - E_L^A.
PREDICTION (mine, before any number): at a deep x, V and K are ratio sums |psi(y)/psi(x)| ~ 10^2, so |V - K| >> kappa - 5.68 ~ 10 and Lanczos flips ~ {V > K}: mostly GOOD.
  gate -5: m_F 1e-4 [3e-5, 3e-4]; window share of m_F 20% [5, 40]%; dE_var/site NEGATIVE, -1e-4 [-5e-4, -3e-5] (65%); pair term < 20% of single-flip term.
  gate -7: dE_var/site negative, -5e-5 [-3e-4, -1e-5].
  I.e. I predict the window exists but does NOT dominate: the single-flip phi = psi picture predicts a variational GAIN where FN measured a cost.
CRITERION: the window mechanism (single flip, phi = psi) explains G(-5) only if dE_var(-5) > 0 and inside the measured 2 sigma [-0.6, +13.4]e-6, with window flips
  carrying > 50% of the positive part. dE_var(-5) < 0 beyond 2 sigma -> the missing term is phi != psi (FN weight on deep x is not a^2; ASTRA_node eq 5/7), unless
  the pair term alone flips the sign (then: adjacent flips). T-NODE (+8.0(4.1)e-6) used |B0| x sgn(M1), not s306: gate -7 here is a sign/order check only.
DECISION TABLE (written 2026-11-15 before launch, lead's request). The Lanczos set F at gate -5 is the calibration point: its FN Delta is measured (+6.4(3.5)e-6, 2 sigma [-0.6, +13.4]).
  A. dE_var(F,-5) inside [-0.6, +13.4]e-6: the trial energy tracks FN for this mask class. Then dE_var(F',-5) <= -1e-5/site -> paired FN run of F' (G(-5) design, 150-block
     burn = 15 tau per LESSONS 32 + 150 measured; ~12 h/chain x 4 ~ 50 h cip, scaled from 7 h per 170 blocks); kill registered then: 2 sigma upper bound on the gain < 5e-6.
     dE_var(F',-5) > -1e-5 -> F' stops (no FN run).
     A makes F' a CANDIDATE only: the ~50 h FN run waits for the PI's choice between F' and T-BAD. The report states that the agreement rests on ONE calibration
     point inside a wide interval (FN 2 sigma width 1.4e-5).
  B. dE_var(F,-5) < -0.6e-6 beyond 2 sigma (a trial-energy gain where FN measured none; my prediction, 65%): the trial energy does not predict FN here -> no FN run on
     T-VARDEC grounds; next = design Q(phi_A) by forward walking (phi/a at both ends of the boundary bonds), paper first.
  C. dE_var(F,-5) > +13.4e-6: the trial energy over-predicts the cost -> treat as B.
  Inconclusive (error > |dE|/2 or < 50 flipped samples in a part): report, no decision; no extension without the lead.
Controls: gate -inf dE = 0 exactly; alpha_flip broken arm large; per-sample identity single + pair == E_L^B - E_L^A to 1e-10. Error target max(3e-6, |dE|/5) per site.
Job: cip 17994713, watcher pid 2516931
Job (rerun): cip 17994730, watcher pid 2585653
T-VARDEC RESULT 2026-11-15 (cip 17994730 COMPLETED, 125 sweeps, 8 chains; runs/j1j2/sign_strong/vardec/out/prod2/{result.json,control.json,gate-5,gate-7}; numbers re-derived by me
from the per-chain series; ALL NOT QUOTABLE: quotable.py length rule, 125 samples/chain; err = max(scatter, binning)). Controls passed: gate -inf 0 exactly; identity 3.1e-13; hashmask
p 0.2 n 400 6.7 sigma. ~1.33 A40-h for the whole step.
  gate -5: m_F 4.70(29)e-5; window share 98.6% (3092 window / 171 good samples); single +4.65e-5, pair -2.21e-5, TOTAL dE_var/site +2.44(25)e-5 (8 chains all positive, +15..+37e-6);
           window-x boundary +2.56e-5, good-x -1.2e-6.  F' total -5.6(1.4)e-7 (171 samples, ESS 26).
  gate -7: m_F 2.74e-5; window 97.6%; TOTAL +1.42(10)e-5.
VERDICT against the table: dE_var(F,-5) = +2.44e-5 > +13.4e-6 -> BRANCH C (treated as B): no FN run on T-VARDEC grounds; next = design Q(phi_A) by forward walking, paper first.
  The trial-energy cost is 3.8x the FN Delta (+6.4(3.5)e-6); difference 1.8e-5, 4.2 sigma. Same sign, so the window carries the trial-energy cost, but phi != psi reduces it in FN.
My registered prediction FAILED on sign (predicted -1e-4), window share (20%) and pair term (< 20% of single; measured 48%); m_F inside [3e-5, 3e-4]. The miss: at a^2-weighted
  flipped states |V - K| is NOT >> 10; flips sit just above E_L = E + 5.68, inside the window.
F' (no decision under C): its trial-energy gain is -5.6e-7/site, 9x below the 5e-6 bar. An FN gain >= 5e-6 would need phi/a amplification ~10x on its boundary bonds.
Q-BOUND ON PAPER (lead 2026-11-15: "can ANY sign change at d <= -5 on s306 gain >= 5e-6 in FN?"; no runs)
- Exact and rigorous: E_FN[B] >= E0 for every sign, so gain <= E_FN[s306] - E0. This is useless here unless E0(8x8) is known to ~5e-6/site, and it is not.
- Exact for each F (ten Haaf + Rayleigh, Astra): gain(F) = -dE_FN <= -Q(phi_B) = sum_{dF} t_xy a_x a_y (r_x + r_y)^2, r = phi_B/a >= 0 (t > 0 = bond violated in A).
  It needs B's own walk, one run per F, so maximizing over F is not tractable.
- First order in the flipped mass (phi_B ~ phi_A; m_F ~ 5e-5): gain over ALL F inside {d <= -5} <= G_max = sum over violated bonds (t > 0) with >= 1 end at d <= -5 of
  t a_x a_y (r_x + r_y)^2, with r = phi_A/a. Every flip set fixes a subset of these bonds and pays for the bonds it breaks, so G_max is an upper bound at this order.
  It is not rigorous beyond first order. It needs r at BOTH bond ends, but forward walking gives r only at the walker. Because r >= 0, (r_x + r_y)^2 <= 2(r_x^2 + r_y^2),
  so G_max <= 2 sum t a_x a_y (r_x^2 + r_y^2): a pure DIAGONAL estimator, standard forward walking.
  Cost: an engine change (save walker configurations and forward-walking weights; 6x6 exact check against ED of H_eff) plus one 8x8 A-arm run (~4-6 A40-h). Not built.
- Answer now: NO bound exists from data in hand. The 8x8 mask question is closed OPERATIONALLY (Lanczos labels: G(-5) kill; local-field rule F': trial gain 9x below
  the bar), not closed for good. My guess, not a claim: G_max < 5e-6 (65%), given FN/trial = 0.26 at G(-5) and F' trial gain 5.6e-7. Building G_max
  serves only this closure; on the PI's large-L goal I would not spend on it before the T-BAD decision.

LITERATURE on F' (lead's item 2, 2026-11-15; arXiv/Semantic Scholar 5 queries + wiki):
- Published in the variational form. Westerhout, Katsnelson & Bagrov, Commun. Phys. 6, 275 (2023), arXiv 2207.10675 (read via the wiki page westerhout2023many.md,
  not the paper): at fixed |psi| the energy is an Ising model on basis states, J_xy = |psi_x||psi_y| H_xy. F' = {E_L > H_xx} is one zero-temperature
  single-spin-flip descent step on it. Their greedy solver needs whole-cluster flips (Methods step d) and exact amplitudes. They test exact signs only up to 16
  sites of J1-J2. ten Haaf et al. PRB 51, 13039 (cond-mat/9412037) give the FN upper bound. Carleo et al. 1003.3696 improve FN by gamma interpolation, not by
  moving the sign. I found no local sign rule applied inside lattice FN (absence after 5 queries, not proven).
- Assumption that breaks for adjacent flips: the field E_L(x) - H_xx uses the neighbours' OLD signs. If x and a neighbour y both flip, the bond term
  4 psi_x H_xy psi_y keeps its sign, so a simultaneous flip is not a descent step (T-VARDEC pair term). A sequential sweep with updated fields restores descent,
  but the sign is then order-dependent and no longer a function of x alone, so walker-time evaluation breaks. Fixed |psi| != phi_FN, and != exact |psi_0|, is
  the second broken assumption.

## T-BAD10 (DECIDED by me 2026-11-15 under takeover, PI: "you have a goal ... should have decided"; registered before any number)
Why this, not 8x8 round 4: the PI's goal is a better sign every round from a BAD start at LARGE L. At 8x8, round 4 sits 4.5e-5 from the VMC sign (good-start tail),
 needs ~1e-5 resolution, and its paired feasibility depends on an unmeasured flip weight. 10x10 from Marshall is the bad-start regime: round gains are ~1e-3, resolvable
 unpaired, and it measures the scalability question directly (does storage loss grow with L?).
Design: amplitude fixed = |published 10x10 ViT| (experiments/addon_10x10, /scratch/a/A.Otaifi/vit10_runs; FN p=0 driver gfmc_guide.py validated 11-03). Sign recurrence as T-BAD FINAL:
 n_0 = Marshall; labels K[n_r] = n_r sgn[1 + alpha(E_L(|ViT| n_r) - E)] on tempered root packets + one-swap neighbours; fit n_{r+1} (64x10 CNN, recipe of screen arm d,
 size-agnostic convolution); grade e_r = FN c = 0 energy/site of (|ViT|, n_r), 2 chains, sigma per arm <= 5e-5. alpha and E: VMC one-step moments of (|ViT|, n_r), read and not recomputed.
Step 0 (now, cip slice, <= 2 A40-h): cost probe (ViT evals/s on A40 for one-swap batches; projected label cost per 1k packets; FN s/block for (|ViT|, CNN sign));
 e_0 = FN of (|ViT|, Marshall) short (sigma <= 1e-4); alpha_0, E_0 from VMC. Size rounds 1-2 from these rates; packets 2k if 8k is unaffordable
 (8x8 learning curve: 2k -> 8k changed held-out error by 7%).
Predictions (mine): e_0 - e_ViT(sign of the ViT, -0.497682) in [2e-3, 6e-3]/site (8x8 Marshall gap was 3.2e-3) 70%; g_1 >= 1e-3 70%; g_2 > 2 sigma 65%;
 contraction gap_1/gap_0 at 10x10 WORSE than 8x8's 0.18 (storage loss grows with L) 55%.
Mechanism behind g_1 >= 1e-3: g_1 = gap_0 (1 - c_1). gap_0 = e_0 - e_ref is the FN error of the Marshall sign, an intensive bulk quantity (the J2 frustration sets
 the density of wrong-sign weight per site); 8x8: 3.23e-3. c_1 = the fraction of gap_0 left after one stored round = (one-step residual) + (storage loss); 8x8: 0.18.
 With gap_0 >= 2e-3 and c_1 <= 0.5 (storage loss at most ~2.5x 8x8's), g_1 >= 1e-3. g_1 < 1e-3 means c_1 > 0.5 or a small gap_0; e_0 from step 0 separates the two.
Cap (lead, takeover default): each test <= 40 H100-h (A40 converted by the measured ratio); each round sized from the step-0 rates.
KILL of "the loop improves the sign every round at 10x10": g_1 or g_2 not beyond 2 sigma with data adequate -> diagnosis + Astra before any verdict.
Step 0 jobs: 17996493 (probe 0a), 17996634 (production 0b)
Reading rule (lead, before data): RESOLVED if g_1 - (|dM| + 2 sigma_d from m64) > 2 sigma(g_1); INCONCLUSIVE (bias-limited, next: longer m64) if only the bound fails;
 KILL INPUT only if g_1 itself is not beyond 2 sigma(g_1).
Round 1 jobs: e0ext 17997720, m64 17997721, vmc 17997722, labels 17997723, fit 17997724, fn 17997725; watchers 600143 600152 600156 600161 600166 600170
Round 1 RESTART jobs (after VMC gate fail; smoke 18000293): e0_m64_c2 18000294, vmc_exact 18000295, labels 18000296, fit 18000297, fn64 18000298; watchers 1546623 1546627 1546631 1546635 1546639; old fit/fn/labels 17997723-5 cancelled by sign angle
ROUND 1 RESTART STOPPED 2026-11-15 20:19 at vmc_exact (18000295): exact two-hop VMC, 400 samples: alpha -0.163(65), E -49.269(43); gate failed (rel err 0.40).
 The alpha estimator is heavy-tailed: step 0's -0.170(20) at 122 samples understated its error (the per-sample spread at 400 implies ~0.12 at 122). m64 c2 COMPLETED (18000294).
 DECISION (takeover, 2026-11-16): alpha is a DECLARED label-rule constant, alpha = -0.170, not an estimate. Three values agree: step 0 -0.170, exact-400 -0.163,
 8x8 loop -0.175. E = -49.269(43) from exact-400. Reason: the FN grade judges the label rule whatever alpha is; alpha's optimum cannot be resolved affordably at 10x10
 (heavy tails). The gate is bypassed by declaration, recorded here. Labels -> fit -> fn64 resume with these constants.
Round 1 RESUME jobs 2026-11-16 (declared alpha -0.170, vmc_exact/consts_declared.json sha 65208b1b; smoke 18007676 PASS; dead 18000296/7/8 cancelled: labels was DependencyNeverSatisfied after the vmc_exact gate FAIL 18000295, fit/fn64 depended on it): labels 18007712, fit 18007713, fn64 18007714; watchers 2456445 2456449 2456458; labels/fit output on /scratch/a/A.Otaifi/runs_bulk/sign_bad10/r1 (symlinks)
ROUND 1 ATTEMPT 1 STOPPED 2026-11-15 by the VMC gate (17997722): the subsampled h2 estimator is ~33x noisier per sample than exact (alpha -0.51(2.69), rel err 5.3).
 e0ext: chains -0.493589(139) / -0.494001(158), 2.0 sigma apart (NOT QUOTABLE); m64 -0.494113(86) lies below both: hint of an M16 population bias of a few 1e-4 (z -1.54). 3.8 A40-h spent.
 DECISIONS (takeover): exact two-hop VMC with 400 samples in >= 8 chains (step 0 had 12% at 122); grade BOTH arms at M=64 (e_0: m64 chain + a new M64 chain;
 n_1: 2 M64 chains); bias bound B64 = (|dM| + 2 sigma_d)/3 replaces B_M in the three-branch reading rule; dead fit/fn jobs 17997724/5 cancelled; cap 24 A40-h.
Not decided here: 8x8 round 4 (paired, needs the flip-weight gate) is PARKED behind T-BAD10.
T-TAN (decided 2026-11-15 on the lead's amplitude-side lesson; runs BEFORE T-SEP; CPU ws1/ws2; registered before any number):
 Can the 64x6 sign CNN even represent each round's label change near its current weights? Linearise the logit l(z; theta) at n_r: target t(z) = -2 l(z) on flipped
 states (K[n_r] != n_r), 0 on kept ones; damped Gauss-Newton fit in sample space (as PLAN_pfaffian Test Theta v2, C(GN) and C(200)) on training states; share
 C = 1 - |t - J dtheta|^2 / |t|^2 on held-out states (same split as the fits), plus the fraction of held-out flips reproduced while keeps stay kept.
 Rounds 2 (K[n_1] at n_1) and 3 (K[n_2] at n_2), with existing labels and nets (runs/j1j2/sign_bad/r{1,2,3}). Retrospective test that can fail: realized contraction
 x6.2 at round 2 and x2.1 at round 3.
 Prediction (mine): C(r3) < 0.5 C(r2) [55%]; C(r3) < 0.1 [50%].
 Decision: C drops >= 2x AND C(r3) < 0.1 -> the fixed class limits storage -> next arm = grown sign class per round (fresh head beside the frozen n_k, initialised so
 the output equals n_k exactly; ask the Pfaffian angle for the construction), and T-SEP is not needed for that decision. C does not drop -> storage is not the limit by
 this measure -> T-SEP decides (label quality). CALIBRATION (lead): compare C with the share each round actually stored = held-out flip reproduction (and the
 keeps-kept rate) of the fitted n_{r+1} against K[n_r], same states and split. If C does not track the realised share at round 2 (within a factor 2), C is not trusted
 at round 3 and T-SEP decides. Controls: a broken target (labels shuffled across states) must give C ~ 0; identity check of J against finite differences.
T-TAN jobs: ws1 th-ws-7010m51 pid 130008 (round 2), ws2 th-ws-7010m52 pid 3698044 (round 3); run dir /project/theorie/a/A.Otaifi/runs/j1j2/sign_bad/ttan
T-BAD10 STEP 0 RESULT 2026-11-15 (cip 17996493 probe, 17996634 prod, ~1.7 A40-h; runs/j1j2/sign_bad10/step0; worker's numbers, raw plot prod/e0_quotable.png looked at by the worker):
 e_0 (Marshall x |ViT|, M 16) = -0.49378(15)/site, NOT QUOTABLE (chain 2 has 249 of 256 blocks; chains agree chi2/dof 1.35). e_0 - e_ViT = 3.9e-3, inside the predicted [2e-3, 6e-3].
 Control: ViT's own sign -0.497713(24) vs 11-03 -0.497682(4), 1.3 sigma. alpha_0 -0.170(20), E_0 -0.49223/site (122 samples: too few, 12% alpha error).
 Rates: ViT 3.0e3 configs/s (f32h); two-hop set 25k states = 8.3 s; labels ~3.1 A40-h per 1000 roots (2.4 for Marshall); fit 64x10 ~1.8 A40-h; FN M16 ~7.5 s/block;
 Marshall per-block sd 2.3-3.0e-3 (the ViT sign's is 10x smaller).
ROUND 1 SIZED (my decision, before any round-1 number): 4000 roots (8x8: 2k -> 8k gained 7% in held-out error); first alpha_0, E_0 from VMC with >= 4000 samples in >= 4 chains
 (minutes); labels K[Marshall] ~9.6 A40-h; fit 64x10 ~1.8; e_0 extended to >= 300 blocks/chain (quotable, sigma ~1.5e-4 suffices for g_1 ~ 1e-3); FN of n_1, 2 chains,
 sigma <= 1e-4. Total ~15 A40-h (~5 H100-h at ~3x), under the 40 H100-h cap. The lead reads the launcher before submission.
T-TAN RESULT 2026-11-15 (CPU ws1/ws2, ~27-42 core-h, over the 20 cap; runs/j1j2/sign_bad/ttan/round{2,3}/result.json, numbers re-read by me; one 24k-state train draw, no seed repeat):
 | round | C(GN) | C(200) | flips stored by the actual refit | flips, linear GN | keeps kept (refit) |
 | 2 | 0.196 | 0.181 | 0.523 | 0.364 | 0.974 |
 | 3 | 0.142 | 0.142 | 0.307 | 0.178 | 0.989 |
 Controls: J vs finite differences 3e-5; shuffled target C -0.04..0.02; positive control C 0.99999994. Calibration: linear flip reproduction tracks the refit within 2x (0.70, 0.58) -> trusted.
 VERDICT by the registered rule: C(r3)/C(r2) = 0.72 (not <= 0.5) and C(r3) = 0.14 (not < 0.1) -> the fixed class is NOT shown to limit storage -> T-SEP decides.
 Both my predictions failed (55%, 50%).
 Facts outside the rule: the stored share of each round's flips fell from 52% to 31%. Per decade, C collapsed at -9..-5 (r2 0.12-0.29 -> r3 -0.05-0.13), where walker
 weight sits, while -13..-11 stayed 0.4-0.5. The refit became more conservative (keeps 0.974 -> 0.989). Hypothesis (not a claim): the mid-decade flips leave the
 tangent space; a grown head aimed at decades -9..-5 is the variant to test if T-SEP says storage.
 Housekeeping: ~9 GB of intermediate matrices are left in my session scratchpad (ttan_r2, ttan_r3); they go to the next cleanup manifest.
T-SEP DESIGN (registered 2026-11-15 before any number; lead granted a 2nd cip slice): paired FN on the 8x8 T-BAD amplitude |M1|, reference A = stored n_3.
 Arms: B1 = ExactStepSign(n_3), i.e. K[n_3] at walker time with nothing stored; B2 = StoredCNNSign(n_4), with n_4 fitted on K[n_3] labels by the round-3 recipe (b): labels + fit ~3 A40-h.
 G_exact = E[n_3] - E[B1], G_stored = E[n_3] - E[B2], f = G_stored / G_exact.
 Gate before FN: rho probe (short paired run) for each arm. The flip weight is large (round-3 labels flip 12% of tempered states), so rho may be low. If rho < 0.5,
 the 8x8 paired run cannot resolve ~1e-5 at reasonable cost -> fall back to an exact 6x6 version (FN energies from ED of H_eff, no noise; mechanism only, not an 8x8 verdict).
 Prediction (mine): G_exact 1.5e-5 [-0.5e-5, 4e-5]; f 0.4 [0.1, 0.8]; storage-limited verdict 55%.
 Branches: G_exact > 2 sigma and G_exact - G_stored > 2 sigma (f < 0.5) -> STORAGE limits -> next arm: grown head aimed at decades -9..-5 (T-TAN per-decade collapse).
 G_exact not beyond 2 sigma -> the LABEL limits (the one-step label carries no gain at round 4) -> label work, e.g. amplitude-aware labels or the joint loop.
 f >= 0.5 with G_exact > 2 sigma -> storage is adequate and the loop is near its one-step fixed point.
 r4_phaseA job 17998002, watcher 822895 (labels done, controls pass; fit stage FAILED: r1_fit.py copy lacked --init)
 r4 fit-only job 17999079 (cip a40-24gb, r4/code/r4_fit.sbatch, watcher pid 1325694, run dir runs/j1j2/sign_bad/r4/fit)
T-SEP PROBES 2026-11-15 (cip 17999272 exact, 17999273 stored4, M 256; /scratch/a/A.Otaifi/ansatz_runs/sign_bad/sep/probe_*/result.json, read by me). n_4 held-out 0.1013 (n_3 0.0986).
 A=A controls exact 0.0 in both. stored4: rho 0.88 (binned 0.92(3)), separation 0.005/tau, 10.6 s/block; short Delta(n_4 - n_3) -3.0(1.7)e-5 (not a measurement).
 exact: 308-432 s/block (30-40x stored; the walker-time one-step needs E_L at every neighbour), separation 0.037/tau from 1 block.
 DECISION: the exact arm at sigma 5e-6 needs ~1500 blocks, ~125+ A40-h: unaffordable at 8x8. Run the STORED arm now (= T-BAD round 4 at 8x8, g_4 = E[n_3] - E[n_4]):
 sigma 5e-6 needs ~1500 blocks at rho 0.88, ~4.4 A40-h. The exact arm moves to the registered fallback (exact 6x6, mechanism only), deferred until g_4 and T-BAD10 round 1 are read.
 Prediction for g_4 (mine): 1.0e-5 [0, 3e-5]; beyond 2 sigma 50%.
 rho probe, arm exact job 17999272 (afterany 17999079; watcher 1425936; /scratch/a/A.Otaifi/ansatz_runs/sign_bad/sep/probe_exact)
 rho probe, arm stored4 job 17999273 (afterany 17999272; watcher 1425937; .../sep/probe_stored4)
T-SEP stored arm (grade4) STAGED 2026-11-16, NOT submitted (lead reads launcher first): runs/j1j2/sign_bad/r4/grade4 -> /scratch/a/A.Otaifi/runs_bulk/sign_bad/r4/grade4; launcher ansatz/code/paired_fn/grade4.sbatch; 4 chains x (150+375), M 256, ~6.4 A40-h
T-SEP stored arm grade4 SUBMITTED 2026-11-16 (lead GO): cip job 18007736, watcher pid 2464268 (marker GRADE4_DONE in slurm-18007736.out); run dir runs/j1j2/sign_bad/r4/grade4 -> /scratch/a/A.Otaifi/runs_bulk/sign_bad/r4/grade4
QUEUED after T-BAD10 step 0 (lead agreed 2026-11-15): 8x8 separating test T-SEP = exact one-step K[n_3] (walker-time, nothing stored) vs stored n_4, paired FN, ~25 h cip.
 Answers the sign half of the PI's joint-loop question: a large gap means storage limits the loop, a small gap means the label does. Register its prediction before launch. (No joint sign+amplitude loop has run yet: lead.)

## T-WHY (copy-loss diagnosis, 2026-11-16, PI: equation before a new idea; REGISTERED before any number; CPU <= 2 core-h; existing round-3 data only)
Equation: walker-weighted miss of the stored round-(r+1) sign M = sum_d w_d m_d, w_d = walker weight in decade d, m_d = 1 - stored share of flips in d.
 The fit minimises BCE over training draws with decade weights q_d, not w_d. m_d has three candidate terms: (a) CAPACITY, flips outside the net's reach
 (T-TAN: C 0.196 -> 0.142, not shown limiting); (b) WEIGHT, q_d/w_d small in -9..-5 (tempered packets push draws to small amplitudes); (c) CONFLICT, one-swap
 neighbours carry opposite corrections, which a smooth CNN cannot follow.
Measure on round-3 labels and n_4 fit (runs/j1j2/sign_bad/r3, r4): per decade q_d (training draws), w_d (walker weight), m_d (held-out, as T-TAN);
 conflict rate k_d = share of flipped states in d with a one-swap neighbour that is kept (in the label set); m_d vs k_d.
Predictions (mine): q_d/w_d in -9..-5 < 0.5 [55%]; k_d in -9..-5 > 0.3 and m_d rising with k_d [40%].
Decision: (b) holds (q/w < 0.5 where m is high) -> fix = refit with walker-weighted draws (cheap, 1 fit); (c) holds -> fix = labels (smooth the correction:
 flip clusters, not single states) or a less smooth net; neither -> capacity again -> grown head (frozen n_k + new part). Control: a decade-shuffled q must
 remove any q/w-m correlation; k_d on the KEPT states (no correction) gives the baseline.
 LEAD (2026-11-16): no objection. Amplitude miss traced to a different term (fit-created heavy near-node rows at decade -9, loss-ESS 2463 -> 640 of 18466):
 too MUCH effective weight at -9, opposite sign to (b); no shared fix claimed before the Pfaffian angle's q_d/w_d in the same bins is compared. Additions: k_d vs |B|
 decade ((c) may be the sign face of the node problem); if (b) fires, ESS of the walker-weighted training set before any refit.
 STARTED 2026-11-16 ~20:30, CPU worker, brief runs/j1j2/sign_bad/twhy/ANALYSIS_BRIEF.md (controls C1 within-decade label shuffle, C2 neighbour finder, C3 q two ways).
 T-WHY RESULT 2026-11-16 (CPU 0.7 core-h; twhy/{result.json,REPORT.md}; w_d re-derived by me from table_r3 roots, ESS 347 of 10240):
 (b) NOT met: q/w is 2e3..12 in -9..-5, the training OVER-weights them (q -9..-5 = 0.63 of rows); q/w < 1 only at d >= -3 (0.96, 0.25, ~0.09 at -1).
 (c) NOT met as registered: k(flipped) 0.88-0.95 in -9..-5 but BELOW its within-decade shuffle (0.99-1.00): corrections cluster, less conflict than chance.
 Controls C1-C3 pass; the registered 'decade-shuffled q' control fails as a discriminator (Spearman m vs q/w -0.60 real and shuffled: driven by 1/w).
 By the registered rule -> capacity -> grown head. NOT acted on, because a premise broke:
 CORRECTION of my T-TAN line "C collapsed at -9..-5, where walker weight sits": under |B|^2 the walker weight in -9..-5 is 0.0175 and 0.982 sits at d >= -4,
 where the labels flip only 0.86% of flipped states (m_d there 0.73/0.55/1.0 on 1323/216/16 flips). Under |B| (root sampling) -9..-5 holds 0.57.
 Which weight sets the FN energy is open: a flip at x costs on bonds |H_xy||B_x||B_y|. Follow-up T-WHY-I (CPU, same worker, registered before the number):
 energy-weighted flip importance I_d per decade from the roots' stored neighbour ratios; M_I = sum I_d m_d split -9..-5 vs >= -4.
 Prediction (mine): I share in -9..-5 = 0.3 [0.1, 0.6], 55% below 0.5. Decision: -9..-5 >= 0.5 of M_I -> grown head aimed there (GPU test <= 6 A40-h, launcher
 to the lead); >= 0.5 from d >= -4 -> the fix is to weight the rare high-amplitude flips in the fit loss (cheap refit, ESS check first); neither -> both, report.

## T-WHY-I RESULT 2026-11-16 (CPU; twhy/importance.json; M_I split re-computed by me from table_r3 roots + lat_pl JB: 0.725 / 0.270)
 Energy-weighted (bond weight |H_xy||B_x||B_y| on flipped roots) copy loss M_I = 1.05(14)e-3 of the bond weight: 72% from -9..-5, 27% from d >= -4, 0.5% below -9.
 Flipped roots carry 0.14% of the bond weight. Control S -> 1 reproduces w_d exactly; a J1-only S moves shares by 6e-3. My prediction (0.3, 55% below 0.5) FAILED.
 Rule -> grown head aimed at -9..-5 (T-GROW).

## T-GROW (takeover decision 2026-11-16; REGISTERED before any number; cip A40 <= 3 A40-h; launcher to the lead before submission)
Question: is the copy loss in -9..-5 a capacity limit of the 64x6 CNN refit from n_2? Labels K[n_2] (r3/labels/table_r3.npz), rows/steps/split as the r3 fit (r1_fit.py,
 1,174,880 rows, 245,800 steps). Arms: G = frozen n_2 + fresh 64x6 CNN head h, final layer zero (output = n_2 at start); W = n_2 widened 2x function-preservingly
 (new channels zero-out), all trainable (same extra parameters, no freezing). Baseline = the realised refit n_3 (T-TAN numbers).
Metric (T-TAN's, same held-out leak-free states): flip reproduction and keeps-kept per decade; M_I-weighted loss with twhy I_d.
Predictions (mine): G cuts M_I-weighted loss by >= 30% vs n_3 [50%]; W within 10% of G [40%]; keeps kept >= 0.98 in both [70%].
Mechanism: T-TAN's linear share fell 0.196 -> 0.142 and the stored share 0.52 -> 0.31; T-WHY excluded training weight and neighbour conflict; with a residual head the
 round's change is fitted from zero instead of competing with the old sign inside one set of weights.
Pass: M_I loss cut >= 30% and keeps >= 0.98 -> paired FN grade of the grown net vs n_3 (8x8, ~6 A40-h, next decision). Kill: cut < 10% in both arms -> capacity is not the
 limit; diagnose (optimiser, label noise) + Astra before any verdict. G >> W -> the freezing matters (design for the joint loop); W ~ G -> plain width.
Controls: at init G and W logits equal n_2 to 1e-6 on 1000 states, and a broken init (non-zero head) must fail; a shuffled-label head must not improve held-out flips.
LEAD 2026-11-16: term (d) OBJECTIVE MISMATCH (the fit's row weights vs the energy's |H||B_x||B_y|) added; third arm O = n_2 capacity, refit with the bond-weighted loss.
 (d) CHECK (me, CPU, table_r3 roots, bond weight bw = |B|^2 S): the fit's row weight is UNIFORM (no row weights), so its rank correlation with bw is nil by construction.
 Within one decade bw is mildly spread (top 10% of flipped roots carry 0.25-0.38, top 1% 0.04-0.15; sd log10 |B|^2 0.25-0.31, sd log10 S 0.19-0.22, uncorrelated).
 Pooled over -9..-5 the top 10% carry 0.88, top 1% 0.34: the mismatch is BETWEEN decades. Rows -5/-9 = 1.8 (q 0.145/0.080) vs flipped bond weight -5/-9 = 12
 (I 3.5e-4/2.9e-5). The fit spends its rows on -9/-8 corrections the energy barely weights. (d) is supported as a candidate; O tests it.
 Arm O: per-row loss weight = bw(x) = |B_x|^2 * Sbar_d (S per decade from the roots; S is not stored off the roots, and its within-decade spread is 0.2 decades),
 for flipped AND kept rows (a spurious flip costs the same bond weight). ESS of the weighted rows reported before submission; registered fallback if ESS < 5e3:
 weight bw^(1/2). Pass/kill as for G/W, applied to O. O ~ G/W -> capacity is not the term; O >> G,W -> objective mismatch is the term (joint-loop design: train on bw).
T-GROW AMENDMENT (takeover, 2026-11-16 ~21:30, after the build and BEFORE any production number; tgrow/controls.json, ess_*.json read by me):
 (1) n_3 was a COLD start (seed 0, no --init), while G/W/O start from n_2: the baseline is confounded with the warm start. Added arm P = plain n_2 architecture,
     --init n_2, uniform loss = the true baseline for G/W/O. n_3 is kept as a second reference.
 (2) O at bw^1 has ESS 271 of 1.17M -> registered fallback bw^(1/2) (ESS 24,372). But then flipped rows carry 0.22% of the loss weight (uniform 12%), so O mostly
     fits keeps. O runs as registered. Added Ob = class-balanced: flipped and kept rows keep their uniform shares (12% / 88%), each weighted by bw^(1/2) within
     its class (flipped-row ESS 7,929). Ob tests (d) as measured, i.e. the between-decade allocation among flips.
 (3) A metric for all arms: E_bw = sum_x bw(x) 1[stored != label] over held-out states, flips AND keeps (the loop's own metric: a broken keep costs bond weight
     too). M (flips only) stays the registered pass metric; E_bw must not rise by more than its error for a pass.
 (4) W is 91 channels (extra 189,027 = 1.02x G), with per-group LayerNorm. Its f32 init deviation is 1.1e-5 (n_2's own f32-vs-f64 deviation is 7.1e-6); in f64 it is
     1.4e-14. Accepted.
 Branches add: G or W >> P -> capacity; P ~ G ~ W -> capacity is not the term; Ob >> P -> objective allocation is the term. Cost now ~4.7 A40-h (cap 6).
LEAD GO 2026-11-16 (launchers read). Reading rule (lead): single seed per arm; if the best two arms differ in M by < ~10 points, run a second seed of both
 (~2 A40-h) and judge by seed scatter before naming a winner. Per-arm M table with E_bw to the lead when all five are in.
T-GROW SUBMITTED 2026-11-16 (worker, submit_arm.sh; verified by me: squeue + watchers PPID 1): P 18021086, G 18021087, W 18021088, O 18021089, Ob 18021090;
 watchers 1539832/1539869/1539920/1539929/1539964; run dirs runs/j1j2/sign_bad/tgrow/<ARM>. After all five: rerun grow_eval with P first (cuts vs P), M table + E_bw to the lead.
GATE NOISE (LESSONS 39): held-out flips in -9..-5 ~ 3e4 states -> per-decade share sigma ~0.005; the 30% M_I bar sits >> noise; bootstrap over chains as twhy.
T-GROW RESULT 2026-11-17 (cip 18021086-90, ~4.5 A40-h; tgrow/<ARM>/{eval.json,fit/fit_8192.json}; numbers read by me from eval.json; controls PASS in all 5):
 | arm | M_I x1e-3 | cut vs n_3 | keeps kept | flip repro -9..-5 | E_bw x1e-5 | dE_bw vs n_3 (paired) x1e-5 | train err | held-out err |
 | n_3 | 1.045(29) | 0 | 0.991 | 0.216 | 1.20(55) | 0 | 0.093 | 0.099 |
 | P | 1.046(29) | -0.1(1.4)% | 0.991 | 0.220 | 1.20(54) | -0.002(19) | 0.094 | 0.098 |
 | G | 1.036(29) | +0.9(1.8)% | 0.991 | 0.201 | 0.88(32) | -0.32(40) | 0.101 | 0.104 |
 | W | 1.045(29) | +0.1(1.6)% | 0.991 | 0.222 | 1.17(54) | -0.03(4) | 0.087 | 0.098 |
 | O | 1.064(30) | -1.8(1.6)% | 0.983 | 0.224 | 0.82(29) | -0.38(39) | 0.106 | 0.103 |
 | Ob | 0.643(36) | +38.5(2.5)% | 0.738 | 0.666 | 2.74(120) | +1.54(101) | 0.300 | 0.271 |
 P = n_3 (warm vs cold start does not matter). KILL FIRES for capacity (G, W cut < 10%) and for bw weighting (O). Ob does not pass: it buys flips by breaking keeps
 (keeps 0.12-0.33 in -17..-6), i.e. it moves along the flips/keeps trade-off, not off it; E_bw rises +1.5 sigma. Seed rule: not applicable (no arm passes; the
 valid arms P/G/W/O all sit within 2 points of zero).
 DIAGNOSIS (before any verdict): learning curves (fit hist): train BCE keeps falling (P 0.194 -> 0.172, W 0.194 -> 0.164) while held-out error is flat at 0.098-0.105
 from the FIRST checkpoint (step 12k of 246k). The extra parameters of W go into fitting training rows that do not generalise. Round-1 roots scan (r1/fit):
 held-out flip miss 0.185 / 0.171 / 0.156 at 2048 / 4096 / 8192 roots (exponent ~0.12), train and held-out error meet at ~0.10: the fit sits near the
 floor of what this label set teaches, not at a capacity or weighting limit. My predictions (G >= 30% cut [50%], W ~ G, keeps >= 0.98) FAILED on the first.
 Term this points to (hypothesis): the label is a step function of the local energy, y = nrel sgn(EL1(x) - alpha) (r3_labels.py, alpha -0.1754); rows with EL1 near
 alpha are set by a cancellation among neighbour terms, the high-frequency part of the target a smooth net cannot generalise. If so, those rows also cost little
 energy (first-order FN cost of a wrong copy ~ |B_x|^2 |EL1 - alpha|), and M_I, which weights every flip by bw alone, overstates the copy loss in energy.

## T-NEAR (takeover 2026-11-17; REGISTERED before any number; CPU <= 1 core-h, worker; existing r3 labels + the 5 T-GROW nets)
Question: are the copy misses concentrated on rows whose label sits near the threshold?
Data: held-out rows of the T-GROW eval (60,000; 7,582 flips); labels at alpha x {0.5, 1, 1.5} (ya05, y2, ya15 in r3/labels/lab_*.npz); EL1 per row.
Measure: per decade, label-unstable rows U = {label at 0.5 alpha != label at 1.5 alpha}; miss rate of n_3 on flips in U vs not in U; share of the M_I miss mass on U;
 margin-weighted loss M_E = sum bw |EL1 - alpha| / S_x 1[miss] over flips, vs M_I.
Prediction (mine, 55%): in -9..-5 the n_3 miss rate on U flips is >= 2x that on stable flips, and U carries >= 50% of the M_I miss mass; M_E/M_I for missed flips
 is <= 0.5 x M_E/M_I for hit flips. Mechanism as in the diagnosis above.
Kill: miss rate on U within 1.3x of stable flips -> near-threshold is not the term; the misses are clear-cut rows the net cannot see -> Astra + a per-row look at
 the largest-bw misses. Pass -> the copy loss is mostly near-ties; report M_E, and the copy is not the blocker for the energy unless M_E stays large ->
 joint-loop / amplitude is the critical path (the PI's 11-16 question). Control: shuffle EL1 within a decade; U-share of misses must fall to U's row share.
T-NEAR RESULT 2026-11-17 (ws, 84 s; runs/j1j2/sign_bad/tnear/{result.json,REPORT.md,tnear.py}; worker; pooled numbers read by me from result.json; grow_eval
 reproduced exactly: n_3 M 1.0453130e-3, flip_repro -9..-5 0.215698). MY ERROR: the registered margin |EL1 - alpha| mixes units; the label is sgn f, f = 1 + alpha (EL1 - E_REF),
 so the margin used is |f|/|alpha| (distance to the threshold in EL1 units); the literal one is in result.json (real_litmargin) and is not used.
 -9..-5 pooled, n_3 (P, G, W, O alike; Ob ratio 0.90): U (label changes between 0.5 and 1.5 alpha) = 39.7% of flips; miss rate U 0.935(6) vs stable 0.685(9), ratio
 1.36(2) (ceiling 1.46 since stable flips are already 69% missed: the 2x bar could not be reached, a registration flaw); U share of the M_I miss mass 0.518(17)
 (shuffle control 0.414(9), ratio 1.00(2): the control works); margin-weighted R_miss/R_hit 0.39(4) (pass bar <= 0.5).
 Reading: PARTIAL. Near-threshold rows are a real but secondary term (+10 points of miss mass over chance). The main fact is that the net misses 69% of CLEAR-CUT
 flips in -9..-5. In margin-weighted units the net holds 57% of the -9..-5 flip mass (ME_hit 7.5e-6 vs ME_miss 5.7e-6) against 34% in M_I units (bw only), so M_I
 overstates the energy-relevant copy loss by ~1.6x (|f|/|alpha| as the energy weight is first-order and UNVALIDATED against an FN energy).
 Next (registered kill branch for the clear-cut part): Astra on the question without my view + a per-row look at the largest-bw clear-cut misses.
ASTRA (cj-f4b619de888a, /scratch/a/A.Otaifi/astra/sign_copy/ASTRA_copy.md, read) + MY RECOMPUTE from table_r3 (D from keys and lat_pl bonds; 0 label mismatches):
 The label is y = sgn(C u + Q), u = nrel (old sign), C = 1 + alpha (D - E_REF) (diagonal self term), Q = alpha u (EL2 - D) (neighbour term, independent of u(x)).
 D ranges -14..+5 on 8x8 J1-J2, so D - E_REF >= 17.9 > 1/|alpha| = 5.70: C <= -2.1 < 0 for EVERY configuration (exact). Hence where |Q| < |C| the label is -u
 whatever u is: it reverses the old net's own sign (a period-2 map if copied), independent of the physics at x. Where |Q| > |C| the label is sgn Q.
 Measured: 97.3% of all 181,330 flip labels are in the reversal class; no keep is. sgn Q is the sign that minimises the single-state off-diagonal energy
 (the FN sign-violation at x given its neighbours); 78.5% of flip labels point AWAY from it (decades -12..-5: 0.78-0.81 ... 0.69). C-free labels sgn Q differ
 from y on 9.7% of rows, all of them harmful flips; they add no new flips. In -9..-5 (P60): all 1,988 near-threshold flips are harmful; stable misses 74%
 harmful, stable hits 39%: the net copies the good flips preferentially.
 Reading: the copy floor is mostly the label rule, not the net. Under a bad amplitude the threshold rule (K1, alpha energy-optimal for the FULL Lanczos vector,
 amplitude included) flips states whose local energy is above threshold under BOTH signs; with the amplitude held fixed that is a reversal, mostly harmful.
 Astra's two-coefficient readout z = a l2 + b sgn(l2) cuts the stable-flip miss 68% -> 26% (keeps 0.3% -> 3.8%): the reversal IS expressible, so copying it is
 a choice we should not want. Not yet shown: that C-free labels improve the FN energy.
## T-CF (takeover 2026-11-17 ~02:00; REGISTERED before any number; cip A40 ~0.8 A40-h, within tonight's 6 A40-h ceiling (T-GROW used 4.48); launcher = launch_P with
 the table swapped, read by me before submission; lead unreachable (hook timeouts), recorded)
Question: with the reversal removed (labels y_cf = sgn Q, u where Q = 0), does the copy floor go away?
Run: r3 recipe from n_2 (as P) on table_r3_cf (= table_r3 with y -> y_cf); grow_eval on the CF table (n_3 and CF) and on the original table.
Prediction (70%): on CF labels in -9..-5, held-out flip reproduction of CF >= 0.75 (n_3 on the same rows ~0.52, from Astra's P60 counts 579/1113), keeps >= 0.98,
 and CF keeps the former harmful flips at >= 0.95 (n_3 ~0.87). Mechanism: y_cf depends on neighbour signs and amplitude ratios only; the reversal labels were
 -sgn of the old net's own logit. Kill: CF reproduction of CF flips < n_3's + 0.10 -> the reversal was not the copy limit; diagnose.
Next if pass: paired FN grade CF vs n_3 at 8x8 (~6 A40-h, beyond tonight's ceiling -> lead/PI at check-in) with a registered energy prediction; the label rule of
 the joint loop changes to C-free (or a positive projector, |alpha| < 1/(D_max - E_REF)) only after that grade.
T-CF SUBMITTED 2026-11-17 by ME (worker staged, did not submit; launcher + grow_eval_cf.py diff read): cip 18026932, watcher 2749137 (PPID 1), run tcf/CF;
 CF table /scratch/a/A.Otaifi/runs_bulk/sign_bad/tcf/table_r3_cf.npz sha aece6d7a. n_3 on CF labels -9..-5 (dry run): flip repro 0.520, former-harmful keeps 0.798 (not 0.87), keeps 0.971.
T-CF RESULT 2026-11-17 (cip 18026932, ~0.8 A40-h; tcf/CF/{eval_cf.json,eval_orig.json}; gate_cf.py run by me; the auto-analysis found no brief in CF/ (brief sat in tcf/), my slip):
 | net | CF flips repro -9..-5 | keeps (CF labels) | former-harmful kept | M on CF labels x1e-4 | E_bw on CF labels x1e-6 | dE_bw vs n_3 |
 | n_3 | 0.520(17) | 0.971 | 0.798 | 5.54(55) | 2.68(123) | 0 |
 | CF | 0.420(15) | 0.991 | 0.932 | 6.39(48) | 2.35(127) | -0.33(46) |
 KILL FIRES: CF reproduces the good flips worse than n_3 (0.42 vs 0.52; bar 0.62). My prediction (>= 0.75, 70%) FAILED. The reversal labels were NOT what limited the copy of
 the good flips. Diagnosis: CF trains on 38,959 flips (2.65% of rows) instead of 181,330 (12.3%) and moves to a conservative point (keeps 0.991, flips 0.42); n_3 flips
 liberally (good 0.52, but 20% of the harmful rows too). Bond-weighted total error on the C-free target is a tie (-0.33(46)e-6). Good flips (old sign locally worse
 given n_2 at the neighbours, y = sgn of sum_z H_xz M_x M_z A_z/A_x n_2(z)) are reproduced at ~0.4-0.5 whatever the label set around them.
 What stays: n_3 carries ~20% of the harmful (reversal) flips, CF ~7%. Whether that matters for the FN energy is untested: paired FN grade CF vs n_3 (~6 A40-h),
 beyond tonight's ceiling (used ~5.3 of 6) -> lead/PI. No more GPU tonight.
LEAD 2026-11-17 ~03:30: grade CF vs n_3 only if a first-order estimate exceeds ~4e-5/site; draft the joint-loop label rule as a positive projector. GPU stays stopped.
FIRST-ORDER ESTIMATE (CPU; tcf/fo_estimate.py; held-out 60k rows, cached logits n_3 5b8b6dc4 / CF 5dcca951, Born decade weights w_d from twhy, errors = bootstrap over origin chains):
 single-flip variational dE_x = -4 P(x) (EL2_x - D_x) per flip relative to n_2 (exact for one isolated flip; ignores flips of neighbouring pairs and the FN vs variational difference).
 dE(CF - n_3) = -3.2(1.0)e-5 per site (uniform weight within a decade); -2.3(0.9)e-5 (|B|^2 weight within a decade). Each vs n_2: n_3 -6.4e-5, CF -9.6e-5.
 BELOW the 4e-5 bar on both weightings -> no grade (lead's rule). Sign favours CF; size ~ 2.5-3.5 sigma of the estimate, but ~1.5x grade4's sigma at most.
POSITIVE-PROJECTOR LABEL (draft for the joint loop; CPU on table_r3, Astra self_terms D): step 1 + alpha'(H - E_REF) with C' = 1 + alpha'(D - E_REF) > 0 on every visited state.
 Sampled D_max = +5.0 -> |alpha'| < 1/(D_max - E_REF) = 0.02709; the global bound D <= 48 gives |alpha'| < 0.01251. Label: flip iff 1 + alpha'(EL2 - E_REF) < 0, i.e. EL2 - E_REF > 1/|alpha'|.
 Since C' > 0, every flip has Qu < 0: all flips point TO the locally better sign, no reversals (checked: True on all rows).
 | |alpha'| | flips, all rows | flips -9..-5 | per decade -9..-5 | share of the C-free flips |
 | 0.02706 (0.999 x sampled edge) | 0.82% (12,067) | 0.64% | .019 .011 .006 .003 .001 | 0.31 |
 | 0.01354 (half) | 0.11% | 0.03% | .001 .0005 .0001 0 0 | 0.04 |
 | 0.01251 (global bound) | 0.10% | 0.02% | .001 .0003 .0001 0 0 | 0.04 |
 Compare threshold rule (alpha -0.1754): 12.3% / 13.1%; C-free (sgn Q): 2.65% / 2.85%.
 Reading: a positive projector is safe but SLOW: one step changes <= 1% of signs, and only those whose local energy sits > 36.9 above E_REF, so the
 loop needs ~1/(|alpha'| gap) steps (power method). The C-free rule is the zero-temperature limit of the same local choice (sign = argmin of the off-diagonal
 local energy given the neighbours, coordinate descent on the violation term), also reversal-free, ~3x the projector's flips per step.
 MY RECOMMENDATION for the joint loop: C-free rule (y = sgn(alpha u (EL - D))) as the label; the projector at the sampled edge as the conservative fallback.
 Caveats: the sampled D_max is not a bound on walker states (global bound 48 needs |alpha'| < 0.0125); the first-order estimate favours CF but is not an FN energy.

## Running (rewritten 2026-11-16 at migrate)
- RUNNING, no VERDICT yet (re-arm waits on '^<ts> VERDICT job <id>:' in delta_today.md):
  T-BAD10 round 1 (10x10, declared alpha -0.170): labels 18007712 -> fit 18007713 -> fn64 18007714 (afterok); run dir runs/j1j2/sign_bad10/r1 (bulk on /scratch/a/A.Otaifi/runs_bulk/sign_bad10/r1);
   briefs per stage; fn64 brief holds the three-branch rule with B64. Watchers 2456445/2456449/2456458.
  8x8 round-4 grade (T-SEP stored arm, n_4 vs n_3 paired): grade4 18007736, run dir runs/j1j2/sign_bad/r4/grade4 (-> /scratch), watcher 2464268; gate grade4_gate.py; prediction g_4 1.0e-5.
  2026-11-16 fresh session: waits re-armed; e_0(M64) arm verified QUOTABLE -0.494079(64), chains chi2/dof 0.36; B64 = 2.64e-4 (gate.json, c1 dM -3.44e-4, sigma_d 2.23e-4) fixed before g_1,
   so RESOLVED needs g_1 > 2.64e-4 + 2 sigma(g_1). ETAs: labels ~15:00, fit ~17:00, fn64 ~midnight; grade4 ~16:30.
- T-BAD10 ROUND 1 RESULT 2026-11-17 (fn64 18007714; runs/j1j2/sign_bad10/r1/fn_net64/{ANALYSIS.md,fn_summary.json}; quotable.py re-run by me on both arms, raw e1 curve read):
  e_0(M64) = -0.494079(64), e_1 = -0.496019(79) per site, both QUOTABLE (chains chi2/dof 0.36 / 1.20; halves |z| <= 1.96, chi2 p 0.37);
  g_1 = 1.94(10)e-3 per site, declared alpha -0.170. Branch RESOLVED: g_1 - B64 = 1.68e-3 >> 2 sigma. Prediction g_1 >= 1e-3 (70%) MET by ~9 sigma.
  Raw curve flat; one c1 block at index ~200 (+4 sigma, tau_int 0.8, fifths p 0.87); c2's last ~100 blocks sit ~5e-4 above its first 200 (fifths p 0.057), which would move
  g_1 by < 2e-4 if it were drift. Contraction gap_1/gap_0 not computed (8x8 comparison open). Capped at round 1 (lead + PI): no round 2.
- grade4 RESULT 2026-11-16 (cip 18007736, 6.9 A40-h; r4/grade4/{result.json,gate/delta_quotable.png,ANALYSIS.md}; gate run by me): g_4 = -0.7(1.9)e-5 (quotable,
  4 chains chi2/dof 1.88), weighted +0.4(1.9)e-5: zero within 0.4 sigma, prediction 1e-5 neither confirmed nor excluded (0.9 sigma). sigma 3.7x target: pairing
  decoupled in 3 of 4 chains (rho 0.88/0.54/0.80/0.60, same_post 0.99/0.62/0.73/0.63) after block ~170; the short probe saw only the coupled start. Not extended (lead).
- grade4 COUPLING vs TIME (lead's request, for joint-loop chain length; from chain_stored4_*.npz, blocks counted from the start incl. 150 burn; windows of 75 blocks;
  entries same_post / corr(E_A,E_B) / sd(Delta)/site x1e-4; Delta in the npz is total, /64 per site):
  | chain | 0-74 | 75-149 | 150-224 | 225-299 | 300-374 | 375-449 | 450-524 | 25-block same_post < 0.9 first at |
  | c0 | .96/.92/1.5 | .99/.87/2.0 | .99/.92/1.4 | .99/.92/1.5 | .98/.89/1.6 | .97/.96/1.0 | 1.00/.72/4.5 | never |
  | c1 | 1.00/.98/0.8 | .97/.90/2.0 | .78/.72/3.5 | .76/.85/2.6 | .68/.73/3.3 | .50/.23/11.6 | .37/.51/4.6 | 129 |
  | c2 | .82/.79/3.5 | .88/.88/1.9 | .77/.76/2.5 | .82/.86/2.5 | .65/.60/4.1 | .64/.71/3.5 | .78/.76/3.0 | 4 |
  | c3 | .99/.94/1.3 | 1.00/.96/0.9 | .96/.90/1.9 | .93/.93/1.7 | .56/.63/4.2 | .35/.37/4.4 | .36/.42/4.1 | 268 |
  Reading: decoupling onset is chain-dependent (4 to never, median ~200 blocks), not a fixed time; decoupled windows have sd(Delta) 2-3x, variance 4-9x.
  The 150-block burn spends most of the coupled lifetime. Design input (mine, not tested): equilibrate one population under A once, branch many pairs from it
  with a short burn (~20 blocks), and end or restart a pair online when its 25-block mean same_post < 0.9; ~100-150 blocks per pair.
  LEAD (2026-11-16): branched short pairs yes, adaptive stop NO (outcome-dependent length may censor Delta, which is plausibly made where A and B guide
  differently) -> FIXED length set before the run from the onset table (e.g. 100 blocks after branching). Accepted.
  CHECKS on grade4 (CPU, 2026-11-16; Delta/site x1e-5, bin-5 errors; coupled = centred 25-block mean same_post >= 0.9, measured blocks only):
  (1) coupled vs decoupled: c0 +0.46(1.32) vs -1.71(2.91) [10 blocks] z +0.7; c3 -1.60(1.92) vs +2.61(3.47) z -1.1; c1, c2 all decoupled; pooled -0.08(1.09)
      vs -0.51(1.56) z +0.2. Does NOT fire. Weak check: excludes only differences above ~4-8e-5, and coupled/decoupled is confounded with chain. Fixed length stays (lead).
  (2) burn transient (4 chains, from X0_B0 starts): blocks 0-19 -1.8(0.9), 20-49 -3.8(2.4) [bin 40-49 -8.4(2.7) from two chain spikes, -20.6 and -15.1],
      50-149 -0.9(0.6), measured -0.4(1.9) (errors = chain scatter of 4). No transient resolvable above ~3e-5; a 20-block burn is NOT certified at the 1e-5 level
      this data cannot reach. Caveat: here both arms start from X0_B0; in the branched design B starts from A's equilibrium, a different transient.
      Cheapest certifying check (not run): in the first joint-loop grade, compare Delta over blocks 20-50 vs 50-100 after branching across all pairs.
- T-BAD10 r1 labels 18007712 COMPLETED 19:18 (4000 roots, controls PASS); fit 18007713 COMPLETED 20:48 (fit_{2000,3200}.json read by me): held-out disagreement
  0.1599 -> 0.1428 (-10.7%, just over the 10% data-adequacy line; 8x8 round 1 had 0.103); train 0.103 -> 0.092. So if g_1 is not beyond 2 sigma, the reading is
  'data-limited, no verdict', not KILL INPUT. fn64 18007714 RUNNING from 20:48 (limit 7.5 h, ETA <= 04:20).
- T-BAD10 CAPPED at round 1 (lead 2026-11-16, PI approved): report g_1 vs prediction and stop; no 10x10 round 2 on any branch until the 8x8 slowdown
  (x5.4, x6.2, x2.1, then round 4) is explained and the lead re-opens 10x10. g_4 goes to the lead at once: it gates the 8x8 JOINT LOOP (PLAN.md).
  Gate-noise lines added to both briefs (LESSONS row 39).
- Next per verdict: g_1 RESOLVED (>= 1e-3 predicted) -> report only (capped); KILL INPUT -> diagnosis + Astra; INCONCLUSIVE -> longer m64. g_4 beyond 2 sigma -> 8x8 loop
  still improving at round 4; not -> storage/label question goes to the exact 6x6 fallback of T-SEP (deferred).
- Closed operationally (numbers above): G(-5) kill, T-VARDEC branch C, F' 9x below bar, symmetry branch (A51). T-TAN: class not shown limiting (C 0.196 -> 0.142).
- PARKED: G_max bound (4-6 A40-h); T-SEP exact arm at 8x8 (300-430 s/block, ~125 A40-h) -> 6x6 exact fallback.
- TAKEOVER in force; PI 2026-11-15: decide, never wait on the PI (memory feedback_takeover_decide_dont_wait). Two cip a40-24gb slices granted by the lead.
- Housekeeping owed: ~9 GB T-TAN matrices in the old session scratchpad (ttan_r2, ttan_r3) -> next cleanup manifest; /scratch at 953 of 973 GB soft quota.

## Where the angle stands (2026-11-09)
- Question now: a BETTER sign every round (PI). One round solved at 8x8 on the loop metric, every round not.
- Stored trained sign nets (PP, frozen-RBM, IW, soft target): KILLED for this recipe (A48; fresh eps^2 0.69-0.70 vs sgn(M1) 0.40; node cost of a stored
  sign on |M1| +4.0(1.3)e-5/site).
- Amplitude-gated exact sign S_-7 (sgn(M1) where decade > -7, exact s_G below): eps^2 0.191 [0.097, 0.285] on 20 fresh blocks (T-K7) = first 8x8 sign
  under the 0.3 bar, nothing stored; first-update cost 0.30 s/request (proxy), real per-move cost 2.65x the plain c = 0 step (T-NODE probe).
  Repeated rounds with exact lower levels: C3/C2 = 22 (rejected). As a NODE at c = 0 on |M1|: no gain (T-NODE, +8.0(4.1)e-6, kill fired; diagnosis + Astra pending).
- Components kept: exact interval pruning (exact, ~2x per level); decade gate. Open ideas: recursively gated lower levels (Astra: worth one capped test,
  no convergence guarantee); k = -6; T-JOINT (one complex net, PI: ask Astra only). Discussion record: DISCUSSION_sign_2026-11-08.md (P1-P9, I1-I5).
- Placement (lead): S_-7 not in the R1 headline; candidate sign for R2 labels/walls once T-NODE shows a node gain and the c > 0 wall cost is timed.

## STEP-BACK 3 (2026-11-04; deployable sign class; third failed fix; provisional until Astra cj-98ed296751e4 and the lead reply)
1. Verdict (provisional): continue on the 1-PP class, but change the lever from class/loss to the OPTIMISER; do not grade arm 3.
2. Thought: zero-compute, from existing run.json: train accuracy orders all five taxes monotonically, the passing XL control included
   (XL 0.9925 -> 0.43e-6; 1-PP s1 0.9864 -> 0.85e-6; 1-PP s0 0.9840 -> 1.45e-6; 2-PP sum 0.9793 -> 2.76e-6; residual 0.9729 -> ~4.1e-6),
   and train-heldout gaps are alike (no overfitting). The 2-PP sum CONTAINS the 1-PP yet fits the training set worse: the optimiser,
   not the class, sets where these runs land (term: optimisation gap L(theta_Adam) - min_C L). Literature (wiki only, papers not read):
   Szabo2020 'Marshall trap', VMC phase optimisation gets stuck; Westerhout 2020 sign generalisation fails in frustrated phases.
   Caveat: unweighted train accuracy is a proxy; linear XL<->s1 interpolation says the bar needs ~0.991 (derived, unvalidated).
3. Cheapest test: 1-PP seed spread, 3 new seeds x ~2.2 A40-h + 3 x ~1 h CPU grading (~7 A40-h). Prediction: spread >= 0.4e-6 [65%],
   best seed <= 0.5e-6 [25%]. Kill of 'optimisation-limited': all seeds within 0.3e-6 and train acc <= 0.988 -> representability
   floor, close the class at the bar.
Lead's view (2026-11-04, blind): optimiser limit, not representability (one tax-vs-train-error curve, tax ~ err^1.75; superset 2-PP worse);
accept ~1e-6 for now (keeps 50-70% of the 2.76e-6 loop margin; V is binding); one discriminator only: 2-PP warm-started from 1-PP seed 1,
lambda ~1e-3, P_2 small. My concern: lambda*P_2 small is the arm-3 bilinear saddle (gradient on P_2 scaled by lambda; A stalled at 0.08),
so 'flat' would not separate a local optimum from a stall. Variant: P_2 = P_1 + small noise, lambda = 1 (same start sign, O(1) gradients);
a run whose ||P_1 - P_2|| never grows is 'stalled, not read'. Decision after Astra.
Arm 3 grading: no outcome changes a decision (held-out = sgn psi_P to 4e-4 accuracy, free-sign tax known), so not run; recorded as
'did not train'.

## T-WARM (lead GO 2026-11-04, cap 4.5 A40-h; pre-registered before any number; submission waits for Astra cj-98ed296751e4)
Question: is the 1-PP seed-1 point (train acc 0.9864, tax 0.847e-6) a local optimum of the 2-PP sum class, or did the optimiser stop there?
Start: P = P_1 + P_2, P_1 = 1-PP seed 1 (sign_tcap/runs_a40s/a1_pp2_m4j), P_2 = P_1 with relative noise ||F_2 - F_1||/||F_1|| = 0.1
(lambda = 1, no small factor: escape from the symmetric point P_1 = P_2 runs on the antisymmetric curvature, ~ ln(1/noise)/|curv|).
Training: as T-CAP arm 2 (same data, uniform BCE on the margin, const lr 3e-4 phase with the plateau rule, 10% decay); grading v2.py.
Checks: step 0 tax within seed scatter of 0.847e-6 (else the start is not the 1-PP point: stop); log ||F_1 - F_2||/||F_1|| at every checkpoint.
Reads: (a) difference grows AND tax <= 0.5e-6 -> optimiser-limited, larger class worth having; (b) difference grows AND tax within
0.847e-6 +- 0.6e-6 -> local optimum of the larger class: accept ~1e-6/site, park the class; (c) tax > 1.45e-6 -> training leaves a good
point for a worse one: the optimiser, not the class, is broken (same reading as arm 2); (d) difference never exceeds 2x its start -> stalled,
decides nothing. An arm at its cap is not read.
Predictions (angle lead, before any number): (b) 55%, (a) 15%, (c) 15%, (d) 15%.

## T-COMB (REPLACES T-WARM's start, 2026-11-04, angle lead's call after the lead and Astra cj-98ed296751e4
## /scratch/a/A.Otaifi/astra/sign_class/ASTRA_class.md (read in full); pre-registered before any number; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_comb)
Astra: containment P_{F,F} = 2P_F gives a constructive optimisation gap >= 0.018 in train BCE for the random-start sum (agrees with lead and me);
but nothing yet shows the best 1-PP can reach 0.5e-6. Its frozen normalised-margin combination m_t = (1-t) m_seed1 + t m_seed0, t = 0.436214
(fit on train BCE only): train BCE 0.0539 -> 0.0474, held-out 0.0732 -> 0.0624, w_T 1.715e-6 -> 1.409e-6. Deployable (two det4 PPs).
Why this start over T-WARM's noisy copy: two different trained optima, not the symmetric point P_1 = P_2, so no saddle escape is needed.
My correction: seed spread costs ~5.2 A40-h per seed (Astra, from the recorded A40 timings), not 2.2; STEP-BACK 3's '~7 A40-h' was wrong.
Step 1 (CPU 4-14 core-h): grade S_t = M sgn m_t with v2.py on theta_bar and theta(1200), own walls, c rescanned; check f_J finite rows,
top-1 orbit share, solver residuals. Prediction: tax 0.55-0.75e-6 (slope tax/w_T 0.40-0.49 x 1.41e-6) [70%]; <= 0.5e-6 [10%].
Step 2 (only if step 1 misses; <= 3 A40-h, inside the lead's 4.5 A40-h): joint warm continuation of both PPs, t fixed at start, same data and
loss, 4000 const 3e-4 + 400 decay, checkpoint chosen by held-out loss, graded as step 1. Prediction: <= 0.5e-6 on both tables [25%].
Reads: any step <= 0.5e-6 on both tables -> deployable stored sign at 6x6, report; step 2 within 0.3e-6 of step 1 -> stop: 'no passing class
found within the tested budget' (not 'none exists'), fallback = best measured deployable sign; step 2 worse than step 1 -> same stop.
Open (Astra): the 1-PP's stored loop is only 0.08e-6 below the competitor on theta_bar and 0.08e-6 above on theta(1200); the lead's '50-70% of
the margin kept' uses R6's amplitude, where no sign tax has been measured. Which amplitude the tax must be measured on goes to the lead.

## T-R6 (lead's request 2026-11-04: grade the stored sign on the amplitude the loop claim rests on; pre-registered before any number; CPU)
Lead retracted 'keeps 50-70% of the margin' (tax measured on the round-3 single-PP tables, not transferable: Test X). Grade S_a1 (1-PP seed 1),
and S_t if T-COMB beats S_a1, against s_G on two two-PP amplitude tables: R6 theta_6 (pfaffian_r6/r6/tab/tab_t6/round_1/la_table.npy, sha 6bb5918d)
and R5 pp2_s1 (pfaffian_r5/pp2_s1/tab/tab_t5/round_1/la_table.npy, sha f5d9d1aa). Grader: v2.py logic with these tables added (copy, not edit).
Controls: s_G on R6 reproduces the readout's bare 7.0612e-6 and aug 2.814e-6 (c* 3.9); on R5 s1 bare 8.3319e-6.
Readout: E_aug(S) per site above E0 vs the competitor 5.574e-6, margin in units of the fit-to-fit scatter 0.2e-6; tax = E_aug(S) - E_aug(s_G).
Bias: theta_6 was trained under s_G, so the grade favours s_G (tax is an upper estimate for a loop trained under S).
Predictions (angle lead, before any number): R6 tax 0.6-1.5e-6 [60%]; stored-sign loop below the competitor by >= 5 x 0.2e-6 [75%].

## T-COMB step 1 + T-R6 RESULT 2026-11-04 (CPU 17715330, 17715406/07, 17717616; 58 core-h, T-R6 14.9 core-h over its cap; /scratch/a/A.Otaifi/ansatz_runs/sign_comb{,/r6grade}; verified by me from the json)
Energy per site above E0, augmented loop guide, c rescanned. Controls: s_G on R6 bare 7.061207e-6, aug 2.813615e-6 (readout 2.814e-6); t=0 reproduces S_a1 exactly.
| amplitude | s_G | S_a1 (1-PP) | S_t (2 PPs mixed) | S_t vs competitor 5.574e-6 |
|---|---|---|---|---|
| theta_bar (round 3) | 4.644e-6 | 5.491e-6 (tax 0.85e-6) | 5.339e-6 (tax 0.70e-6) | -0.23e-6 |
| theta(1200) | 4.786e-6 | 5.651e-6 (0.87e-6) | 5.499e-6 (0.71e-6) | -0.08e-6 |
| R5 two-PP s1 | 3.258e-6 | 4.117e-6 (0.86e-6) | 3.974e-6 (0.72e-6) | -1.60e-6 (8.0 x 0.2e-6) |
| R6 two-PP theta_6 | 2.814e-6 | 3.697e-6 (0.88e-6) | 3.557e-6 (0.74e-6) | -2.02e-6 (10.1 x 0.2e-6) |
The sign tax is ~0.7-0.9e-6/site on all four amplitudes (it does not depend on the amplitude here). On the R6 amplitude the stored-sign
loop beats the competitor by 2.0e-6 (10 x the fit-to-fit scatter). Predictions: T-COMB 0.55-0.75e-6 held; T-R6 tax 0.6-1.5e-6 held; >= 5 x 0.2e-6
below competitor held. S_t misses 0.5e-6. No f_J bad rows for S_t (S_a1: row 0); top-1 orbit 0.93% everywhere.
Step 2 (joint warm training) NOT started: the PI's reframing (below) makes the 6x6 0.5e-6 bar the wrong target.
PI 2026-11-04 (reframing, angle lead agrees, withdrew 'fails the bar'): the bar is the sign tax against the competitor's error AT THE TARGET SIZE;
existing networks are ~100x worse at 10x10 than at 6x6, so a ~1e-6/site tax that does not grow with size is a clear win. Open: does the
per-site tax grow with L? Proposed next (awaiting the PI's yes): stored-PP wrong-sign weight w_T against the on-the-fly one-step target at 8x8 and
10x10 on guide samples (no FN, no exact), tax ~ 0.4-0.6 w_T from 6x6; a few GPU-h per size.

## T-SCALE (PI 'yes' 2026-11-04; design on paper, pre-registered before any number; Astra review of the design before steps 1-2)
Question: does the per-site tax of a cheap stored sign grow with L? (PI: at 10x10 existing networks are ~100x worse than at 6x6, so a tax that
stays ~1e-6/site is a clear win; one that grows like the competitor's error is not.)
Mechanism (6x6, measured): tax_total = N x tax_site ~= kbar w_T, w_T = target-weighted wrong-sign weight. kbar = 36 x 0.847e-6/1.715e-6 = 17.8 (S_a1),
36 x 0.696e-6/1.409e-6 = 17.8 (S_t), 14.3 (XL CNN). So tax_site ~= kbar (w_T/N). Local sign defects at constant density give w_T ~ N, i.e. a flat
per-site tax; worse generalisation at larger L (arXiv:1907.08186, abstract) gives w_T/N growing. Readout: w_T/N at L = 6 (exact 4.76e-8, S_a1), 8, 10.
Target at each L: T_L = sgn[v + alpha_L (H v - E v)], v = that size's best guide (8x8 M1 RBM+PP, 10x10 rbL10_prod RBM+PP), alpha_L from the
VMC energy minimum of the step (6x6 rule: alpha* = -0.18338). Labels exact at any x from one H row (~4N guide calls). Stored class: 1-PP complex
phase, same recipe as S_a1 (tempered beta 0.5 samples + one-swap neighbours, uniform BCE on the margin, plateau rule).
Estimator: w_T = E_{|v'|^2}[1(S != T)], by MCMC on |v'|^(2 beta) with beta 0.5 and reweighting (wrong signs sit in the tail).
Step 0 (worker; <= 1 H100-h + 10 core-h): checkpoints, label cost per sample, PP step cost at L = 8, 10, alpha_L scan.
Step 1 (CPU <= 24 core-h): estimator check at exact 6x6: sampled w_T of S_a1 = 1.715e-6 within 2 SE over >= 4 independent chains; broken control
(no reweighting) must disagree.
Step 2 (<= 10 H100-h total): train and measure at L = 8, 10.
Predictions (angle lead, before any number): w_T/N grows <= 2x from L = 6 to 10 [50%]; grows > 5x [20%].
Reads: per-site proxy kbar w_T/N at 10x10 <= 3e-6 (1% of the ~3e-4 competitor error; 10x10 RBM+PP E/N -0.497272, H7) -> cheap stored sign viable at
scale; growth as fast as the competitor's error -> not viable, report. Not covered: kbar's own L dependence (needs an FN grade at 8x8, unaffordable).

## T-SCALE AMENDMENT (angle lead, 2026-11-04, PI asked whether the prediction was checked conceptually; before any number). Steps 1-2 HELD.
It was not: the 50% prediction was a guess. Flaw found on paper: the target T_L is one global signed-Lanczos step. Its flips need
E_L(x) - E > 1/|alpha_L|. With alpha_L ~ 1/sigma_H^2 ~ 1/N and bulk fluctuations of E_L ~ sqrt(N), the flipped weight shrinks with N
(flips survive only next to the guide's nodes). Equivalently, a fixed number of Lanczos steps improves E/N less and less as N grows
(standard; Becca-Sorella book, not re-read). So the stored sign's absolute per-site tax at 10x10 would be small even if storage were poor:
a pass would be uninformative. Fix: read the RELATIVE retention r = 1 - w_T/d_L, with d_L = weight(T_L != guide sign); at 6x6 the stored PP keeps
79% of the s_G gain (Astra, theta_bar). r can fail at any size. Step 0 also reports d_L. [lead's confidence in the shrinkage argument ~70%]
Consequence for the loop (to the project lead): if one step's sign gain per site shrinks with N, the loop at 14x14 needs many sign updates,
which is the PI's premise, so the scaling question is whether storage errors accumulate across rounds (mechanism 4, contraction q).

## T-SCALE REVIEW (Astra cj-17cae01c48b2, /scratch/a/A.Otaifi/astra/sign_scale/ASTRA_scale.md, read in full; job exit 1 after the file was written)
- My calibration error: the 6x6 w_T used the round-3 Jacobi weight (sign_s2/data p0), not the Lanczos weight |v'|^2 the design samples. Corrected
  (exact, all orbits): w_G(S_a1) 9.355e-7, S_t 6.974e-7, XL 4.503e-7; kbar 32.6 / 35.9 / 33.9 (consistent across copies at 6x6).
- The w -> tax transfer is unsupported across L: a scattered wrong configuration changes O(N) edges (kbar ~ N, factor 2.78 from 6 to 10);
  C_W/N is 21-23x the tax (relaxation factor unmeasured). Tempered estimator feasible: ~5e5 independent draws for a 20% half-width.
- Astra's recommendation (85%): 8x8 first, 10x10 only if the 8x8 result and rates allow; add the boundary statistic C_W/N, two training seeds,
  the no-update control sgn(v) with missed vs false flips; pre-register a 20% half-width; 0.25 H100-h sampler pilot. FN viability needs a paired
  FN grade at size (driver not built), not w.
Angle lead's call: adopt all of it; keep the relative retention r = 1 - w_T/d_L (same idea as the no-update control) as the headline readout,
with C_W/N as the energy-relevant second readout. The test answers 'does the copy stay as good as at 6x6', NOT 'is the FN tax small at 10x10'.
Steps 1-2 re-sized from step 0's timings before any submission.

## T-LCNN (lead's precheck for the 8x8 loop build, 2026-11-04; pre-registered before training; CPU; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_lcnn)
Train the sign class the 8x8 plan uses, the L CNN (sl_train.py SIZES L = 64 channels x 6 layers), on s_G at 6x6 with S2a's recipe
(same data sign_s2/data/N36, beta 0.5, one-swap neighbours, 80000 steps), 2 seeds; grade with v2r.py on R6 theta_6 and R5 pp2_s1, s_G controls as T-R6.
Smaller 'saving' variant: graded too once the lead names it.
Prediction (angle lead): R6 tax 0.5-1.0e-6 [70%] (XL 0.43e-6 on theta_bar, tax independent of amplitude in T-R6; L's floor certificate
4.8e-7 is 2.8x XL's); > 1.5e-6 [10%]. Stop rule (lead): R6 tax > 1.5e-6 stops the 8x8 build.

## T-SCALE STEP 0 RESULT 2026-11-04 (A40 17722680, 17724740, 17721088/9; 1.43 A40-h, over its 1 h; /scratch/a/A.Otaifi/ansatz_runs/sign_scale/STEP0.md; worker's numbers, spot-checks pending)
Guides: 8x8 M1 rbmpp8/rb8_prod/params_final.npz (E/N -0.498672); 10x10 rbmppL/prod/rbL10_prod/backup_paderborn/params_04150.npz (stopped run, E/N -0.497272, no eval chains).
Labels: one guide call per label via rank-2 bond ratios: 1.0 ms (8x8), 3.9 ms (10x10) on A40. alpha_8 = -0.18 (two seeds; analytic -0.171(7), -0.191(7); not quotable, 7 sweeps).
alpha_10 NOT scanned (~2 A40-h).
Flip weight d_L = P_|psi|^2(T != sgn guide) at alpha -0.18: 8x8 1/16384 (6e-5, 95% upper 2.9e-4); 10x10 4/8192 = 4.9(2.2)e-4. Not a test of my shrinkage
argument (alpha_10 unfitted; 10x10 guide is a stopped, worse checkpoint; 1 and 4 events). Taken at face value it does NOT shrink from 8 to 10.
PP sign net: 2.9 s/step (8x8), 15.9 s/step (10x10) vs 0.66 s at 6x6; s2b_train_m.py is hard-coded to 6x6 (lattice, neighbour table, ED loaders):
the data pipeline must be rebuilt from guide labels. Projected: 8x8 labels 0.4-0.6 + training 3.3-7 A40-h; 10x10 training 18-37 A40-h (over the cap).
Consequence: T-SCALE is an 8x8 test (Astra's advice holds on cost grounds too); 10x10 needs the PI's spend decision after 8x8.

## LOCAL-CNN REVIEW (PI request 2026-11-04; Opus reviewer, /scratch/a/A.Otaifi/astra/sign_localcnn/OPUS_localcnn.md; CPU only; fit3.json checked by me)
Verdict: no GPU on the shallow local CNN sign. The best convex correction from all translation-summed 3x3-patch features, added to the 1-PP margin,
moves w_T 1.724e-6 -> 1.712e-6 (-0.7%; -20% needed); on the two-PP mix 1.413e-6 -> 1.408e-6. A planted local rule is recovered (test can see it).
The PP's errors are seed-specific (seeds share 0.61e-6 of their wrong weight), not a shared local motif: this is why mixing two PPs helped.
Parity: an additive local term cannot express 'odd number of local defects'; the right form for local defects is PP x local phase (product).
Cost: L-independent but not cheaper than the PP (2-layer C16: 1.1e10 MAC/move vs PP full projection 4.7e10). Reviewer's better bet (~40%, guess):
a third frozen PP seed in the mix (~5.2 A40-h). Not checked: the product form (stored logits keep only cos of the phase).

## TAKEOVER 2026-11-04 evening (PI: 'discuss with the lead and decide; you are also taking over')
Decision (proposed to the lead, default unless it objects): 8x8 sign network = 1-PP complex phase, 2 seeds + margin mix, on T_8 (M1, alpha -0.18);
readouts per T-SCALE REVIEW. Tonight CPU: general-L pipeline + 6x6 gates G1 (labels = s_G exactly), G2 (sampled w_T(S_a1) = 9.355e-7 within a 20%
half-width; broken control), G3 (margin equality). From 11-05 ~10:00 (lead's takeover GPU default, after Astra): 8x8 labels ~0.5 A40-h, training
2 x 3-7 A40-h on A40. No H100, no 10x10 without the PI. Result that changes the plan: G1 or G2 failing (pipeline wrong) or T-LCNN R6 tax > 1.5e-6
(lead stops the 8x8 build; the PP 8x8 copy test still runs, it does not depend on the build).
Proposed to the lead for the 8x8 loop build: store the sign after every sign update and track the tax over rounds (accumulation at scale).

## T-SCALE 6x6 GATES (2026-11-04 evening; sign_scale/val6; verified from wT_table4.json, exact_S_a1.json, g3_margin.txt)
G2 (table backend, estimator only): sampled w(S_a1) 9.207e-7 [8.87, 9.54]e-7 vs exact 9.355e-7, half-width 3.6%, 4 chain sets, QUOTABLE; broken (no reweight) 6.6e-4.
Exact 6x6 no-update control (Lanczos measure): d_6 = 5.853e-6 (step flip weight), stored S_a1 missed 3.67e-7 + false 5.68e-7 -> retention r_6 = 1 - w/d = 0.84.
G3 margin: identical to s2b_train_m.py (max rel 0; broken 0.30). G1, G3 training, G2 guide backend: running (new worker).
Paderborn H100 queue ~11-21: all GPU on theorie A40; 0 H100-h used.
Added before any 8x8 number: MATCHED-BUDGET 6x6 reference (same pipeline, same 8x8 schedule 2000 cosine + cap 4500 steps, 2 seeds), because 6x6's
r 0.84 came from ~25k steps and 8x8 cannot afford that (2.9 s/step). Read: r_8 within 0.1 of matched r_6 -> copy holds; lower by > 0.1 -> degrades.

## T-LCNN RESULT 2026-11-04 (A40 17747340/44 train+eval, CPU grade 17747342/46; 0.8 A40-h; sign_lcnn/seed{0,1}_gpu/v2_S.json; verified by me)
L CNN (64 ch x 6 layers) on s_G at 6x6, two seeds: R6 tax 1.081e-6 / 1.077e-6, R5 1.065e-6 / 1.059e-6; w_T 2.17e-6 / 2.15e-6; no f_J bad rows.
Stop rule (> 1.5e-6) does NOT fire: the lead's 8x8 build continues. Prediction 0.5-1.0e-6 MISSED (higher). The L CNN is worse than the deployable
1-PP (0.88e-6) and the two-PP mix (0.74e-6) on the same grade. top1 (fixed rerun 17749149/50): orbit 15802042, 0.933% share, top-10 4.17%, = the bulk orbit of all earlier grades (no concentration).

## T-DEEP (lead's lever 2026-11-05; pre-registered before any number)
Lead (Pfaffian angle 9d37e93): at 8x8 the loop's LABELS use the stored sign. At 6x6, S_a1 shifts the round correction by eps^2 0.17, all in the deep
decades (-15 0.61, -14 0.50, -13 0.31, < 0.005 above -8); S_a1 disagrees with s_G on 6.1/2.1/0.35% of orbits at -15/-14/-13. Pass bar at 8x8: eps^2 < 0.3
on decades8's 6332 draws.
Record against loss reweighting: T-EDGE (bond-weighted loss) worsened the tax (1.65 vs 1.45e-6). Untested lever: sample COVERAGE of the deep decades.
(1) 8x8 PP pair (beta 0.5) = baseline; eps^2 measured when it exists. (2) 6x6 coverage arm: 1-PP on a beta mixture {0.5, 0.25}, same pipeline and
schedule as the matched-budget 6x6 reference; grade: R6 tax and eps^2 by decade vs S_a1's 0.17. ~1 A40-h + CPU.
Predictions: -15/-14 disagreement halves [50%]; tax changes < 0.15e-6 [60%]. (3) 8x8 deep arm only if (1) misses 0.3 and (2) cuts eps^2 >= 30%.

## T-SCALE 8x8 FIRST ATTEMPT 2026-11-05 (A40 17749271/72; sign_scale/r8/pp_s*/progress.txt; read by me)
Gates: G1 PASS (0 label differences vs s_G on 665,928 configs; broken alpha=0 9784); G2 guide backend PASS (w 9.07e-7 [7.6, 10.5]e-7 vs exact 9.355e-7,
half-width 16%; d 5.97e-6; r 0.848; one chain set warm-started from table_s13); G3 PASS (200 CPU steps).
8x8 random-init 1-PP does NOT train: held-out acc 0.502 / 0.510 at cosine step 2000 and 0.503 at const step 3000 (BCE 1.41 -> 1.41); the same code and
schedule leave the random start at 6x6 between steps 500 and 1000. Not a symmetry mismatch (Marshall x target invariant, +1.000 translations/flip).
Hypothesis (not derived): the random start is a plateau whose escape time grows with N and |G| (1024 images at 8x8 vs 576). Cancelled (~7 A40-h saved).
Change (before any number): WARM START from the guide's own pairing (M1's PP factor + 1e-2 imaginary part), constant lr 3e-4 + plateau rule, cap 4500;
step 0 = the no-update sign (checked). Matched 6x6 reference with the same warm start (table A parent's PP). One 8x8 seed first. Cap 20 A40-h.
This is also how deployment would start each round. Prediction: trains, and r_8 within 0.1 of matched warm r_6 [45%].

## T-HYB (lead's design 2026-11-05; pre-registered before any number; CPU; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_hyb)
Lead: no stored Jacobi head exists (Theta v2, Test N, M-R failed); walls need S two swaps away, d^2 cost stands. Hybrid: accurate sign at the node,
cheap PP sign in the walls: G = S_node(y) B(y) exp(c f_J[B; S_wall](y)); cost ~2N S_node evaluations + d^2 PP lemma-path evaluations per move.
Grades on R6 theta_6 (and R5), c rescanned, tax vs s_G 2.8136e-6:
 H1 node S_XL, walls S_a1 (the candidate); H2 node s_G, walls S_a1 (pure wall cost); C1 S_XL/S_XL (XL on R6, new); C2 S_a1/S_a1 (must reproduce 0.883e-6);
 C0 s_G/s_G (2.8136e-6).
Prediction: wall cost scales A36's 1.85e-6 (sgn psi_P walls, 11.6% orbit disagreement with s_G) by the |H|-weighted wall disagreement ratio
D(S_a1, S_XL)/D(sP, s_G), computed exactly from the tables before grading. Angle lead's prior: H1 tax 0.5-0.9e-6 [60%]; pass (< 0.6e-6) [35%];
C1 0.40-0.50e-6 [70%].
Pass: H1 tax < 0.6e-6 -> 14x14 sign = CNN/ViT at the node + PP walls. Else the PP-only class stands.

## T-DEEP RESULT 2026-11-05 (A40 17750067/79/145/146, 3.03 A40-h; sign_deep/grade/v2_S_{A,B}.json verified by me; storedsign6 controls pass)
INCONCLUSIVE on coverage: arm B (beta {0.5, 0.25}) stalled at chance through the cosine phase (held-out 0.53 at step 2000; A 0.975 at step 1000) and hit
the 4500 cap still improving. R6 tax A 2.32e-6, B 23.1e-6, S_a1 0.88e-6; eps^2 (old) A 0.473, B 7.76, S_a1 0.171.
Two facts: (1) the 4500-step budget costs 2.6x in tax at 6x6 (A 2.32 vs S_a1 0.88, same data class, ~25k steps): under-training dominates; (2) the lead's
eps^2 tracks the tax: tax/eps^2 = 5.1, 4.9, 3.0 (x1e-6) for S_a1, A, B, so eps^2 on decade draws is a usable cheap proxy at 8x8.
The random-init stall now appears at 6x6 too, with deeper data (B), not only at 8x8: hypothesis (not derived): harder (deeper) label sets lengthen the
random-start plateau. Next (pre-registered before any number): T-DEEP2, warm continuation of the converged S_a1 parameters on A-data vs B-data, const lr 3e-4,
4000 steps each, same seed: isolates coverage without the init stall. Predictions: B2 lowers -15/-14 disagreement vs A2 by >= 30% [50%]; R6 tax
difference |B2 - A2| < 0.15e-6 [55%]. Cap 2 A40-h.

## T-HYB RESULT 2026-11-05 (CPU 17751313-17, ~40 core-h; sign_hyb/{C0,C1,C2,H1,H2}.json verified by me)
R6 tax vs s_G (node/walls): C1 XL/XL 0.439e-6; C2 S_a1/S_a1 0.883e-6 (reproduces T-R6 exactly); H1 XL/S_a1 0.998e-6; H2 s_G/S_a1 0.351e-6.
FAILS the bar (< 0.6e-6): the hybrid is no better than the PP alone (0.998 vs 0.883). The PP walls cost 0.35-0.56e-6 even under an exact node sign,
and wall damage adds to the node tax (H1 ~ C1 + 0.56). The PP's 0.88e-6 splits as ~0.35 walls + ~0.53 node. D-scaling of A36 over-predicted by 1.5-2x.
Reading: the walls must be as accurate as the node (A36 again); a cheap wall sign under an accurate node sign does not pay. PP-only class stands; best deployable
remains the two-PP mix (0.74e-6). Predictions: C1 held; H1 0.5-0.9 missed (higher); pass 35% did not pass.

## T-SIGN8 (critical path, lead 2026-11-05: production 8x8 grading NO-GO until the trained 8x8 sign passes eps^2 < 0.3 on decades8's 6332 draws;
## Astra cj-6a20013aa7ba /scratch/a/A.Otaifi/astra/v_go/REVIEW.md; pre-registered before any number)
Class: a copy of the M1 guide (RBM x PP, M1's own projection) with the RBM parameters FROZEN and the pairing f trainable as a complex phase:
m(x) = Re(e^{-i theta0} Psi(x))/|Psi(x)|, Psi = M1 with f -> f (1 + i 1e-2 xi). Step 0 = sgn(M1) exactly on every sample (gate; fixes the 1344/20000
mismatch of the PP-only start). Deployable: the guide class itself. Train on T_8 data (r8/d81, d82) with const lr 3e-4 and the plateau rule, cap 20000
steps (A40, 'as needed'); checkpoint every 1000 steps. Hand-off: the plateau checkpoint's sign to the Pfaffian angle for eps^2 on decades8 draws.
Prediction: plateau before 12000 steps [55%]; eps^2 < 0.3 [45%] (6x6 S_a1 0.17 at ~25k steps; matched-budget 6x6 arm A 0.47).
Coefficient note (lead): the w -> tax proxy coefficient is kbar = 32.6 (Lanczos measure, Astra), superseding 17.8 in T-SCALE above.

## T-SIGN8 GATE 0 FAIL and fix (2026-11-05; r8f/gate0/gate0.json read by me; 0.09 A40-h)
f -> f(1 + i 1e-2 xi) flips the step-0 sign on 2.08% of held-out configs (5963/287306); eps = 0 gives 0 (model correct). Broken controls reproduce
5.5% (RBM dropped) and 6.7% (RBM dropped + full projection).
Equation: M1's projected Psi = sum_g R(gx) det f(gx) is REAL. With f(1 + i eps xi): Psi = Psi_R + i eps Psi_1 + eps^2 Psi_2 + O(eps^3), so
Re Psi = Psi_R + eps^2 Re Psi_2: the sign flips wherever |Psi_R| < eps^2 |Psi_2|, i.e. at the image-cancellation configs next to the nodes (2%).
And the normalised margin m = Re(e^{-i theta0} Psi)/|Psi| = +-1 has zero gradient at real Psi (d cos/dphi = 0 at phi = 0, pi). The two needs
(exact start, nonzero gradient) conflict for ANY eps in this margin: the term at fault is the |Psi| normalisation.
Fix (changes that term): keep f REAL and use the cancellation-ratio margin m = Psi(x)/A(x), A(x) = sum_g |R(gx) det f(gx)| > 0, |m| <= 1.
sgn m = sgn Psi exactly at step 0; dm/df != 0 at a real f; |m| is small exactly where images cancel, near the nodes. Loss softplus(-s y m) with
a trainable scale s (init 4). Deployable: same evaluations as the guide plus the |terms| sum.
Gate 0 unchanged (0 mismatches). Prediction: Gate 0 passes [95%]; training leaves step 0 within 500 steps [70%].

## T-DEEP2 RESULT 2026-11-05 (A40 17751657/58, CPU 17751659/60; 1.8 A40-h; sign_deep2/code/tdeep2_table.py re-run by me, controls PASS)
Warm continuation of S_a1 (4000 steps): R6 tax S_a1 0.883 / A2 (beta 0.5) 1.148 / B2 (beta mix) 0.999e-6; eps^2 old 0.171 / 0.201 / 0.187;
-15/-14 disagreement B2/A2 0.97/0.98. Coverage lever: NO (eps^2 cut 7%, needed 30%). No 8x8 deep arm. Predictions: >= 30% cut missed; |dtax| < 0.15e-6 borderline.
New fact: continuing S_a1 RAISES held-out accuracy (0.979 -> 0.990, on the pipeline's held-out set, not S_a1's own) while the tax RISES (+0.27e-6):
equal-or-better classification, worse tax. That is the loss-objective mismatch the lead named (uniform BCE does not track the FN tax at this level).
Third proxy point: tax/eps^2 = 5.1 (S_a1), 5.7 (A2), 5.3 (B2) x1e-6 per unit eps^2.
Consequence for T-SIGN8: select and report checkpoints by eps^2 / w_T on separate draws, not by held-out BCE.

## T-SIGN8 RESULT 2026-11-05 (A40 17753590, 17754056; 0.62 A40-h; r8f/HANDOFF.md, grade/dwT_*.json read by me)
Gate 0 PASS (frozen RBM + real pairing, margin Psi/sum|t_g|: 0/287306 mismatches; broken controls 5.1% / 6.7%). Plateau at step 9000.
No trained checkpoint beats the no-update sign: w - d (paired) = +6.6e-5 (s3000), +4.7e-5 (s6000), +4.5e-5 (s9000), +0.9 [-0.9, +2.6]e-5 (final);
d = 1.63e-4 (NOT quotable, chains 2.0 sigma apart). Training fixes ~72% of the missed flips (1.63e-4 -> 4.6e-5) but adds false flips 1.26-1.78e-4.
Held-out BCE fell 0.249 -> 0.149 meanwhile (BCE does not track w, as in T-DEEP2). Predictions: plateau < 12000 held; eps^2 pending (Pfaffian angle, 5 checkpoints).
Note: d_8 = 1.6e-4 is 28x d_6 (5.85e-6): the one-step sign change carries far more weight at 8x8, so storing it matters more there.
Labels used alpha -0.18, E -31.915008; the loop/decades8 use alpha -0.17543, E -31.915136 (target mismatch, size unmeasured).

STEP-BACK 4 (third failed 8x8 sign version: random init stuck; PP-only start wrong; frozen-RBM start adds false flips)
1. Verdict: continue, changing the one term the equation names, then stop. 2. Thought: the graded quantity is w = E_{p1}[1(S != T)], p1 ~ |v'|^2,
but the loss is uniform over samples from q ~ |v'|^(2 beta), beta 0.5, i.e. it weights each configuration by q/p1 ~ |v'|^-1 relative to the grade:
the tail is over-weighted by orders and the bulk, where false flips cost, under-weighted. This is covariate shift; the standard fix is importance-weighted
ERM with a flattening power gamma (Shimodaira 2000, J. Stat. Plan. Inference 90, 227: weights (p/q)^gamma, 0 <= gamma <= 1; from memory, not re-read).
T-EDGE (bond weights on the same samples, 6x6) is a different weighting and does not cover this. 3. Cheapest test (T-IW): from the same step-0 start,
two arms gamma = 0.5 and 1.0, omega_i = (|v'(x_i)|^(2-2 beta))^gamma normalised, clipped at the 99.9% quantile; labels regenerated at the loop's
alpha -0.17543, E -31.915136; same schedule; grade w - d paired, missed/false by |v'| decile. ~1.5 A40-h.
Predictions: false-flip weight of the unweighted final checkpoint sits in the upper half of |v'|^2 [65%]; one arm gives w - d < 0 beyond its 95% interval [40%].
Kill: neither arm below d -> this class + BCE cannot beat the free no-update sign at 8x8 at this data size; report to the lead (8x8 then uses sgn(M1)
or the exact step with its cost).

## 8x8 PP-FULL WARM RESULT 2026-11-05 (A40 17750218 train, CPU 17751790 grade; sign_scale/r8/gradew/wT_ppw_s1.json verified by me)
1-PP complex phase, FULL space-group projection (1024 images), warm-started from M1's pairing without the RBM factor, 4500 steps (cap, not plateau), alpha -0.18 labels:
w_T 5.87e-5 [5.23, 6.50]e-5 vs no-update d 1.63e-4 [1.47, 1.79]e-4 -> r_8 = 0.64; missed 2.22e-5, false 3.65e-5. QUOTABLE (2 chains).
Matched 6x6 (same class and start, 4500 steps): w 2.89e-6 vs d 5.97e-6 -> r_6 = 0.52. Copy quality does NOT degrade from 6x6 to 8x8 at matched budget
(r_8 - r_6 = +0.12 +- 0.03, errors treat w and d as independent). The warm starts differ (8x8 step 0 r = 0.33, 6x6 step 0 r = -0.41), one seed each.
Contrast: the frozen-RBM M1 copy (T-SIGN8, translation projection, exact start) could not beat d. Hypothesis (not derived): the full point-group projection
is the inductive bias that generalises to unseen configurations; the frozen-RBM model's held-out BCE fell while its fresh-chain w rose.
This is the 8x8 stored sign to hand to the Pfaffian angle (export in r8iw/HANDOFF_ppw.md). T-IW extended: PP-full arms gamma 0 / 0.5 / 1 on the loop's alpha/E labels.

## GATE (a) on ppw_s1 (Pfaffian angle, 2026-11-05; PLAN_pfaffian.md "Result gate (a) on ppw_s1"): FAIL
decades8 eps^2 (bond metric with (Delta*_x - Delta*_y)^2, half B): ppw_s1 0.539(44); its PP-full step 0 0.568(32); frozen sgn(M1) 0.400(10); bar 0.3.
w_T fell 3x but eps^2 did not move: 80% of eps^2 comes from bonds the sign wrongly UNBLOCKS (~0.4% of bond weight). w_T is the wrong target metric.
My error: I ranked ppw_s1 ahead of the r8f checkpoints by w_T; the PP-full class starts at 0.57 (RBM sign dropped), r8f starts at sgn(M1) = 0.40.
Next (my call): gate (a) on r8f checkpoints (alpha -0.18) and on T-IW frozen-RBM gamma arms (matched alpha); PP-full gamma arms cancelled.
If none passes 0.3 on B: bond-weighted loss on the loop's measure (|H_xy| B_x B_y (Delta*_x - Delta*_y)^2, unblock errors separately), scored by
split-half eps^2, after an Astra review. If that fails: recommend the lead's Branch 2 (fixed sgn(M1)).

## T-BOND (joint design, lead + angle lead, 2026-11-05, PI: "work together on this one"; pre-registered before any number; Astra review after 15:00)
Lead's lessons (amplitude side): gains came from target and class, not weighting; never weight per configuration by psi^2 (|H| a_x a_y is psi^2-type:
why T-EDGE failed); draw equally per decade (decade -13 band weighs ~120x its |A|^2 share); production loss ansatz/code/pool_fit.py l.11-22.
Cost of one sign error (lead, from fj_fix.py l.14-21; re-derived by me): f_J(x) = ln SK_x - ln den_x, SK = sum_kept |H| r, den = diag - E' + sum_blocked |H| r.
Misclassifying bond (x,y) moves h = |H_xy| |B_y/B_x| between SK and den:
  wrong UNBLOCK: Df_J(x) = ln(1 + h/SK_x) - ln(1 - h/den_x);  wrong BLOCK: Df_J(x) = ln(1 - h/SK_x) - ln(1 + h/den_x).
den_x >~ 9 but SK_x is tiny next to the node, so unblocking a large-r bond there is catastrophic: this derives '80% of eps^2 from unblocking on 0.4%
of bond weight'. w_T (per configuration) and |H| a_x a_y (per bond, psi^2-type) both miss it.
Design: frozen-RBM model at exactly sgn(M1) (eps^2 0.400; B half 0.406). Data: pool8 x-draws (sign-free, rungs beta 1/.5/.25, -7..-9 tail expansion),
ALL ~2N bonds of each x, labels t_xy = s_G(x) s_G(y) from M1 consts (alpha -0.1754318714549749, E -31.915135844116154). Loss: BCE on the bond
product m_x m_y vs t_xy, weight w_xy = |c Df_J(x)|^2 for the error direction (f0-capped as the labels: n-weighted signed q.9999, fj_fix mode 'fix'),
x-end only (y symmetrised by drawing it as x), times the decade band weight. Bond-ESS per decade gate on the sign pool. ~2e5 x: labels ~7 A40-h.
Gate S (angle lead's addition, before training, CPU): on the 6332 decades8 draws (both ends stored), the surrogate W = sum over wrong bonds of w_xy for
sgn(M1), ppw_s1 step 0 and ppw_s1 must order like their eps^2 (0.400 < 0.539 < 0.568) and W/eps^2 must agree across the three within 30%.
Fails -> the weight is not the loop's cost; no training.
PASS: half-B eps^2 < 0.3 for the best-on-A checkpoint, both seeds. KILL: half-A eps^2 not below 0.37 within ~3000 steps in either seed (AMENDED after T-IW, before any T-BOND number: at the plateau or 15000 steps).
Ruled out up front (lead's list): psi^2 or per-configuration weights; walker-count labels; selection on the gate half; parameter-space gates;
f_J non-finite rows -> node; one constant set; exact warm start; strict optimiser acceptance; no 6x6 coefficients; two seeds before any pass.
Predictions (angle lead): Gate S passes [55%]; PASS [30%]; KILL fires [40%].

## T-IW RESULT 2026-11-05 (A40 17754337-39; ~2.7 A40-h; r8iw/HANDOFF.md, train_g0*/grade/dwT_*.json verified by me)
Frozen-RBM class (start = sgn(M1), Gate 0 0/287306), matched labels (alpha -0.17543, E -31.915136; 2640/1.51M training labels changed vs -0.18),
importance-weighted BCE omega = |v'|^((2-2 beta) gamma): paired w - d at the final (cap + decay, step 19998): gamma 0.5 -4.40 [-5.60, -3.21]e-5,
gamma 1.0 -2.16 [-3.31, -1.00]e-5; d = 1.51e-4 (not quotable, chains 2 sigma). Both arms are WORSE than d at steps 3000 and 6000
(gamma 0.5 +7.3e-5, +3.6e-5) and cross below d only after ~15000 steps. Not at plateau. One seed each. Prediction 'one arm below d' [40%] held.
Weighting moved the false flips out of the top |v'|^2 deciles (8-9: 1.75e-5/1.57e-5 -> 8.3e-6/1.8e-6), as the covariate-shift term predicted.
eps^2 (the deciding metric) not yet measured: checkpoints handed to the Pfaffian angle (r8iw/HANDOFF.md).
Consequence for T-BOND (amendment before any T-BOND number): the trajectory gets worse before better, so a KILL at ~3000 steps could fire on a run
that would pass; KILL moved to the plateau or 15000 steps, whichever first.

## ASTRA on T-BOND and T-JOINT (cj-a2cbf28c7311, /scratch/a/A.Otaifi/astra/sign_eps2/ASTRA_eps2.md, read in full; audit.py reproduces the saved eps^2 to 1e-12)
- T-BOND REJECTED as written (not run). The single-edge Delta f_J formula is right, but eps^2 is a weighted graph-Laplacian quadratic form in the label
  errors, eps^2 ~ eta^T L_mu eta (eq 1): endpoint cross terms; a configuration flip changes f_J at x AND all its neighbours; errors at one x add INSIDE
  the logs (A_x = sum sigma_e h_xe), not as squares (counterexample: block + unblock at one x costs 0, the surrogate charges 0.08). Multiple wrong bonds
  per root are the rule (5085/5724 M1 roots). Saved decomposition: x-end square 0.07-0.09 of eps^2 0.40-0.57; the y end carries most.
- Gate S is not a validation: an incomplete diagonal surrogate passes its ordering and 30% tests on these files (false positive shown). Gate S stopped.
  Partial Gate S numbers (worker, from the Pfaffian angle's per-file outputs; sign_bond/gateS/dev_on_reference_outputs/): x-end W = 4.87(92)e-4 (M1),
  4.44(76)e-4 (step 0), 6.7(3.4)e-4 (ppw_s1): wrong ordering, W/eps^2 spread 1.56x -> the x-end surrogate fails Gate S anyway, consistent with Astra.
- Consistent eps^2 (full / A / B): sgn(M1) 0.400 / 0.394 / 0.406; ppw_s1 0.551 / 0.564 / 0.539; PP step 0 0.568 / 0.543 / 0.593. Half B is now a reused benchmark.
- Recommendation (Astra): finish the A/B eps^2 grades of the T-IW exports (~18-20 core-h, no new labels); continue the lead's Branch 2 meanwhile.
  P(this PP/frozen-RBM family reaches eps^2 < 0.3 on honest held-out data in one practical two-seed attempt, corrected objective) 20% (10-35%);
  T-BOND unchanged ~10%. Any new loss must form the full kept/blocked sums before the logs and be checked against the hard-sign evaluator directionally.
- T-JOINT: worth one bounded 6x6 comparison after fixing definitions (own sign defines own walls; no literal complex regression to a real target;
  cross-grade amplitude/sign to separate losses); P(joint <= separate) 45%. No topological reason that a sign change forces small |A|.
My call: agree. T-BOND not trained; T-IW eps^2 grades are the next number (with the Pfaffian angle); recommend Branch 2 to the lead now; T-JOINT is
the PI's to schedule.

## T-B2P1 (lead's request 2026-11-05: 6x6 analogue of the Branch-2 headline; pre-registered before any solve; CPU; run dir /scratch/a/A.Otaifi/ansatz_runs/sign_b2p1)
Guide psi_1 = (1 + alpha (E_L - E)) S |B_k|, E_L of S|B_k|, alpha from the moment formula (Astra eq) or a line search as for the competitor;
exact 6x6 FN with psi_1's own sign and magnitude, c = 0. Arms: (a) S = s_G on B_6 (R6 theta_6) and B_5 (R5 pp2_s1); (b) S = sgn(psi_P) on B_6.
Bar: competitor 5.574e-6 (psi_P + p=1 + FN). Controls: S = sgn(psi_P), B = |psi_P| reproduces the competitor's 5.574e-6; alpha = 0 reproduces
bare E_FN[S, |B_k|] (R6 s_G bare 7.0612e-6).
Predictions (angle lead): (a) B_6 3.5-5.0e-6, beats the bar [65%]; (b) 4.0-6.5e-6, beats the bar [45%]. (Lead: (a) 60%, (b) weaker.)
MECHANISM (written after launch, before any number; PI: think first): both factors are one relaxation step of the FN equation (H_FN - E) psi = 0.
Jacobi: e^{f_J} = SK/(H_xx - E' + V), i.e. the step preconditioned by the local diagonal D(x) = H_xx + V(x) - E'. Lanczos: 1 + alpha (E_L - E) =
1 + |alpha| (K - V - H_xx + E), the same step with ONE constant preconditioner |alpha|. Next to the node V(x) and D(x) vary by large factors, so the
constant-alpha step cannot adapt there and should recover only part of the bare -> augmented gain (7.06 -> 2.81e-6). The Lanczos step also flips the
sign where 1 + alpha(E_L - E) < 0: on s_G that is a second sign step (<= 0.5e-6 at 6x6, A41); on sgn(psi_P) it is the first (~4e-6).
Revised predictions: (a1) 4.0-6.0e-6, beats the bar [50%] (was 65%); (b) beats the bar [40%].
Design point the equations show: at a FIXED sign, Branch 2 can keep the Jacobi head at walker time (the walls need the fixed sign two swaps out, which a
lemma-path evaluator of sgn(M1) gives cheaply); the final Lanczos step at c = 0 must DROP the head (c > 0 with a stepped sign is d^3). So Branch 2 must
choose between (i) fixed own sign + Jacobi head and (ii) one Lanczos sign step without the head. Arm (c) added: S = sgn(psi_P) on B_6 with the head.
Read: (b) beats the bar -> Branch 2's 8x8 headline has a 6x6 precedent; (a) beats but (b) not -> the gain needs the stepped sign inside the loop
(stored s_G), and Branch 2 at fixed own sign loses it; neither -> the loop's 6x6 advantage lives in the augmentation, which the c = 0 final step drops.

## T-B2P1 RESULT 2026-11-05 (CPU 21 jobs, 11.9 core-h; sign_b2p1/*.json verified by me; controls: Test X 5.573833e-6 rel 2e-10, alpha=0 7.0612e-6)
Exact 6x6 FN per site above E0, one signed Lanczos step on S|B_k| at c = 0, moment-formula alpha (= line-search optimum within 0.02e-6):
| arm | E_FN | vs competitor 5.574e-6 |
|---|---|---|
| (a1) s_G, B_6 + step | 2.646e-6 | -2.93e-6 (also below the Jacobi-augmented 2.814e-6) |
| (a2) s_G, B_5 + step | 3.211e-6 | -2.36e-6 |
| (b) sgn(psi_P), B_6 + step | 3.705e-6 | -1.87e-6 |
| (c) sgn(psi_P), B_6 + Jacobi head (c* 4.0), no step | 7.202e-6 | +1.63e-6 |
MY MECHANISM WAS WRONG: I predicted one constant-alpha Lanczos step recovers only part of the Jacobi gain (a1 4.0-6.0e-6); it recovers MORE
(2.65 vs 2.81e-6). At s_G the step changes the sign on only 1.2e-6 of the weight, so nearly all of the 7.06 -> 2.65 gain is magnitude. The diagonal
preconditioning argument does not hold here; not yet understood why (candidate: alpha is variationally optimal for the step, c = 4 on f_J is a fixed
heuristic power).
Branch 2 consequence: a 6x6 precedent exists for 'fixed sign + amplitude loop + one final Lanczos step at c = 0' (b: 1.87e-6 below the competitor),
and the alternative 'fixed own sign + Jacobi head' (c) is WORSE than the competitor. So Branch 2 must end with the Lanczos step, not the head.
Caveats: one network per table; B_6 was trained under s_G (helps (a), and (b) uses that amplitude under another sign); exact tables, no sampling.

## GATE (a) on T-IW finals (Pfaffian angle 2026-11-05 16:05; gate_a/round2/{g05_19998,g10_19998}; step-0 control reproduces sgn(M1) 0.4002 exactly)
eps^2 (full, -2..-9): gamma 0.5 final 0.642(23), gamma 1.0 final 0.724(37), gamma 0.5 s6000 0.941(47); all WORSE than sgn(M1) 0.400. The w_T gains
(w - d -4.4e-5) do not carry to the loop metric. Branch 1 (stored sign in the loop) is NOT reopened by this class; the lead started Branch 2.
Angle status: storing the 8x8 sign with the deployable PP/frozen-RBM class does not reach the loop's bar (best eps^2 = the no-update sign itself).
What the angle delivers instead: T-B2P1 (one final Lanczos step at c = 0 beats the competitor at fixed own sign at 6x6; the head at fixed own sign does not).

## T-CERT and T-SOFT1 (PI go 2026-11-08: cheap checks with kill tests; a fired kill is diagnosed (budget, tweak) and sent to Astra before any
## verdict; pre-registered before any number; both run on the 8x8 decades8 draws (s_G at x and y, ln|B_y/B_x| stored), not 6x6)
T-CERT (Astra's certified partial sums, ASTRA_ideas.md eq 8): P(x) = (1 + alpha(H_xx - E)) S(x)|B(x)| + alpha sum_y H_xy S(y)|B(y)| with S = s_G (round-1
sign), coefficients from |M1| ratios. A child y is CHEAP if the stored net (T-IW g05 final) is confident there (|m_y| >= tau), else EXPENSIVE. Add cheap
children (using the stored sign), order expensive ones by |a_j|, resolve until |K| > R. Report per x: certified with 0 expensive resolves (fraction),
mean expensive resolves vs all expensive children, and the certification error rate vs the exact sgn P (cheap children may be wrong).
Controls: all-exact signs -> 0 errors; deliberately underestimated R -> errors appear. Taus 0.01/0.03/0.1/0.3.
Kill: mean resolves >= 50% of the expensive children on rows with any expensive child, at every tau. Prediction: passes at some tau [45%].
T-SOFT1 (I5 amended, information check only, no training): on the same draws compute u(x) = P(x)/D(x) (D = sum of absolute terms of P) and v = P/psi.
Question: does small |u| mark the bonds that carry eps^2 (the costly wrongly-unblocked bonds of ppw_s1 / T-IW g05)? Report the share of the eps^2
numerator on bonds whose endpoint |u| is in the lowest 1/5/10%, the ROC AUC of |u| for 'costly bond', and the pole fraction of v (|v| > 10).
Kill: AUC < 0.6 for u AND for v. Prediction: AUC >= 0.7 [55%]. Pass -> stage 2 (training BCE vs Huber + sign term, two seeds, ~3-4 A40-h + grades).

## T-CERT RESULT (first pass) 2026-11-08 (CPU ~3 core-h; sign_cert/full.json, 6332 decades8 draws; numbers from the worker, read)
Pruning WORKS: resolves / expensive children 0.02 / 0.04 / 0.11 / 0.25 at tau 0.01 / 0.03 / 0.1 / 0.3 (kill 0.5 does not fire); with NO stored
signs at all the certificate alone resolves 0.48 of the children. BUT the certified sign is wrong on 8.9 / 8.6 / 7.5 / 3.7% of draws, all in decades
-7 and below (4-30%), because cheap children are confidently wrong (stored sign wrong on 10% of children with |m| >= 0.1). Order does not matter;
sgn(M1) as the cheap sign is worse. Not usable as is. Diagnosis (PI rule) running: V1 cheap = confident AND g05/g10 agree; V2 safety margin from
p_wrong(|m|) calibrated on A, evaluated on B; V1+V2. Then to Astra before any verdict.

## T-CERT VARIANTS 2026-11-08 (CPU ~4.5 core-h; sign_cert/cert2.json; calibration half A, evaluation half B, 3160 draws; worker's numbers, read)
V1 (agreement gate) does NOT help: g05 and g10 agree on 94% of children and are wrong together (13.3% wrong given agreement vs 14.6% overall):
at 8x8 the two nets' errors are SHARED (unlike the 6x6 seed-specific finding), which weakens I1.
V2 (safety margin from p_wrong(|m|)) WORKS for the error: 2x margin 0.54-0.82% at tau <= 0.1; 3x margin 0.28-0.38%; 3x + p_wrong per decade group
0.16-0.22%; with 11-20% of all ~140 children resolved (27-43% in decades -12..-9, ~0 above -5). Small counts (4-12 error rows of 3160).
MY CRITERION WAS WRONG for many rounds: each resolved child needs the previous round's exact sign, i.e. recursion. Bounded cost over rounds needs
mean resolves per row < 1 in the recursion's own distribution, not a fraction < 0.5. Here mean resolves ~ 0.15 x 140 ~ 21 per row -> ~21^k instead
of 140^k: a big saving for 2-3 rounds (e.g. two sign rounds ~6x cheaper than full nesting), not unbounded rounds. To Astra (PI rule) before verdict.

## ASTRA on T-CERT (cj-54e43141d188, /scratch/a/A.Otaifi/astra/sign_ideas/ASTRA_cert.md, read; replay reproduces all 112 cert2 summaries)
CONTINUE narrowly. Pruning screen PASSES; not yet a certified bounded-cost every-round updater: V2's margin is a smoothed expectation, not a bound
(one-child counterexample); B is now development data (thresholds compared on it); the replay gave the exact SELF sign sx for free, which is itself a
previous-round request (a self chain alone prevents bounded cost); deep decades -12..-9 need ~51-56 children per row. 21^k is a conditional forecast.
I1 drops to last (shared errors). Ranking now I5 > I2 > I4 > I3 > I1.
Next (T-TRACE, frozen V2deck3 tau 0.01; pre-registered before any number): real two-sign-round call trace on 32 decade-stratified roots + the 5 failure
rows, previous-step signs from the actual evaluator incl. the self dependency; compare unpruned / exact interval pruning / V2: raw and memoized calls,
CPU time, sign differences. <= 1 core-h. Exact pruning must equal unpruned (else fix code); if V2/exact pruning does not cut evaluator cost -> stop
this accelerator; if it does -> next gate is hard-sign eps^2 and a matched-cost refreshed-round comparison on fresh blocks.

## T-TRACE RESULT 2026-11-08 (CPU ~0.3 core-h; sign_cert/trace/{trace.json,analysis.json}; worker's numbers, read)
Real two-sign-round evaluator (ELnp2 s_G reproduces all stored labels). 32 decade-stratified roots (deep-heavy) + 5 failure rows:
(a) unpruned 4342 round-1 calls, 198 s; (b) EXACT interval pruning 2140 calls, 99.5 s, signs identical to (a) on 37/37 (broken-bound controls differ
on 8-21 roots); (c) V2deck3 1087 calls + gate evals, 62 s, wrong only on the 5 known failure rows. Split: decades >= -8: (c) 15 calls vs (b) 1066;
decades <= -9: (c) 1040 vs (b) 1042 (stored signs unreliable there). Self chain costs 1 call per round (no branching). Oracle ordering would save <= 1/3 of (b).
Reading: exact pruning is a free, exact 2x per level; stored signs add large savings in the bulk only. The walker-weighted cost (deep decades are
rarely requested) is NOT measured and decides the practical value. To Astra with that question.

## ASTRA on T-TRACE (cj-4a0834d51330, /scratch/a/A.Otaifi/astra/sign_ideas/ASTRA_trace.md, read; replay reproduces analysis.json)
CONTINUE. Exact pruning PASSES as a two-round accelerator (2.0x CPU). Weighted by a REQUEST proxy (MBAR weight x R_B, one-swap requests), the hybrid's
mean resolved children per request is 0.59-0.79 (< 1), vs 21 on the decade-stratified panel; roots weighted by |B|^2: 0.038. Forecast at 8x8: one
extra sign round costs ~1.5-3x the previous round's sign work (proxy, conditional). Not passed as an every-round updater: bulk substitution errors remain,
gate evaluation dominates time (a shared shell evaluation could remove it), third-round composition unmeasured. Scaling with N: no constant factor shown.
Next (T-ROUND3, pre-registered before any number): third sign round on request-proxy-sampled configurations (MBAR x R_B) + the 2 surviving failure rows
as stress cases; exact pruning vs hybrid, explicit self calls, cache counted; record CPU, gate cost, unique (round, config) evaluations, hard children
that produce hard children. Criterion (Astra's): request-weighted third/second-round CPU ratio <= 3, not dominated by a few hard branches.
If it fails: diagnose (gate cost vs hard-descendant expansion) before changing the policy, then Astra. If it passes: next gate = hard-sign eps^2 < 0.3.

## T-SOFT1 RESULT 2026-11-08 (sign_soft1/{soft1_result.json,yend_result.json}; eps^2 reproduced 0.5514 / 0.6416; worker's numbers, read)
KILL FIRES on the registered (unweighted) reading: AUC of small |u| at x for costly bonds 0.545 (ppw_s1) / 0.557 (g05); v 0.501 / 0.540; per decade
-9/-8 ~0.44 (chance or below). Weighted pooled u 0.66 / 0.63 is carried by the decade mix, not supported per decade. Diagnosis: at the OTHER end y the
signal is REVERSED: LARGE |u_y| marks costly bonds (AUC of +|u_y| ~0.61-0.69; 1185 sampled bonds, not importance-weighted; may be a decade proxy).
Reading (angle lead): the costly errors are NOT where the step's target is near zero (ambiguous); they are where it is clearly nonzero and the stored
net is confidently wrong (cf. T-CERT: 10% wrong among confident children). So I5's mechanism (soft targets inform the boundary) does not address the
costly errors; their cause is generalisation/coverage in the deep decades. Not yet a verdict: to Astra (PI rule).

## T-ROUND3 RESULT 2026-11-08 (CPU 0.69 core-h; sign_cert/round3/analysis3.json; request PROXY MBAR x R_B; worker's numbers, read)
Third/second-round CPU ratio, request-weighted (bootstrap 16-84%): exact pruning 40.3 (38-42); hybrid with recursive fallback 4.25 (3.3-5.3);
hybrid with exact fallback 6.0 (4.8-7.3). Criterion <= 3 FAILS in every mode (measured, not inconclusive).
Causes: exact pruning = hard-descendant expansion (21-93 resolved children, each a full round-2 evaluation). Hybrid: bulk (97% of requests) ratio 2.15 =
pure GATE cost (removable in principle by a shared shell evaluation, Astra); the excess comes from mid decades -8..-6 (3.2% of requests, 50% of round-3
CPU): 2 of 3 mid requests resolve 43/52 children, 35/50 of which resolve their own. Dominated by a few hard branches (only 3 mid samples).
Signs: hybrids agree with exact on 15/15 proxy requests. Caveats: proxy, not an FN request stream; g05 stands in for a round-2 net; no amplitude refresh.
Angle lead's reading: vs the original ~140x per extra sign round, ~4x per round is a large reduction, but not bounded; the mid-decade hard branches are
the term to change (a better stored sign there, or a shared-shell gate). Not a verdict: to Astra with T-SOFT1 at 00:10 (quota).

## T-GATE RESULT 2026-11-08 (job 17843726, ~40 core-h; sign_gate/result.json; controls reproduce 0.6416 / 0.7244 / 0.4002; worker's numbers, read)
Keep-old-sign hybrid (stored g05 where |m| >= tau, sgn(M1) elsewhere): eps^2 falls MONOTONICALLY as the stored sign is used less: tau 0 0.642, 0.01 0.588,
0.03 0.523, 0.1 0.422, 0.3 0.397(10), sgn(M1) 0.400(10). Best on A (tau 0.3) vs sgn(M1): -0.0035 +- 0.0020 (1.7 sigma, not beyond error); B -0.0022 +- 0.0021.
g10 same (no tau beats sgn(M1)). I1keep (disagreement -> sgn(M1)) 0.569. Disagreement covers only 21% of g05's eps^2 error.
Reading: on the loop metric the stored sign adds no value over sgn(M1) ANYWHERE, even where it is confident; its confident changes are net harmful
(consistent with T-CERT and T-SOFT1: confidently wrong). Exact-s_G repair arms (S', I1 exact) not computed: 17-450 core-h (control 1000 core-h).
Prediction (best tau beats sgn(M1)) [30%] missed.

## T-AMP (PI's idea 2026-11-08: the amplitude decides what is hard; pre-registered before any number; CPU)
S_k(x) = sgn(M1)(x) if decade(x) > k, else exact s_G (Lanczos one-step sign; with exact interval pruning for cost). k in {-4,-5,-6,-7,-8,-9}.
(1) Accuracy: decades8 eps^2 (A/B/full) of S_k; exact s_G needed only at deep configurations (x, y, two-swap z) -> cost only there.
(2) Cost: T-ROUND3 machinery with the decade gate instead of the confidence gate: request-weighted third/second-round CPU ratio, breakdown.
Pass: some k with eps^2 < 0.3 on A (then B) AND ratio <= 3. Predictions: eps^2 < 0.3 at k >= -7 [65%]; ratio <= 3 at that k [35%].
If a kill fires: diagnose (deep children of shallow roots, -8..-6 hard branches), variants, then Astra.

## T-AMP PARTIAL 2026-11-08 23:51 (sign_amp/{parent_result.json,count_deep.log}; ~15 CPU-min; worker's numbers, read)
Pre-registered S_k not run (exact s_G at ~20k two-swap z per x: 330-3400 core-h offline). Zero-cost VARIANT (z inherits its parent's gate):
eps^2 full k = -4 0.012, -5 0.048, -6 0.100(9), -7 0.197(12), -8 0.329(12), -9 0.380(10); A and B agree; controls sgn(M1) 0.4002, exact 0 pass.
sgn(M1)'s eps^2 sits mostly in decades -3..-7 (not only the deepest). eps^2 < 0.3 for k >= -7 (variant). Cost part not run. My brief swapped the two
controls' k labels (worker ran both correctly). To Astra with the cost question.

## ASTRA combined review (cj-abd055cffe3d, /scratch/a/A.Otaifi/astra/sign_ideas/ASTRA_soft1.md, read)
MY ERROR: T-SOFT1's spec built the target with psi = s_G|B|, i.e. P_2 (the NEXT round's numerator), not P_1 = [1 + alpha(H - E)](sgn(M1)|B|), whose sign
s_G the nets copy (u_2 disagrees with s_G on 1604/6332 roots; u_1 on 0). Corrected (no new labels): AUC of small |u_1| at y for costly bonds 0.785 (ppw_s1)
/ 0.768 (g05). The I5 kill is WITHDRAWN, and so is my reading 'costly errors are confident-wrong, not borderline': small target magnitude IS enriched on
costly bonds (student confidence and teacher margin are different quantities).
Hybrid (confidence gate): FAILS the every-round cost screen; exact pruning kept as a component (H3r ~25x faster than E3 on the proxy).
T-AMP: the parent variant's 0.197 is NOT the eps^2 of S_-7; its bias is uncontrolled (also affects f_J(x)); k = -7 is a candidate, not a pass.
ONE next step (Astra; T-SOFT2, pre-registered before any number): corrected I5 stage 2: matched BCE vs bounded-numerator Huber + explicit sign term,
both storing sgn P_1 = s_G, same frozen-RBM class, exact warm start at sgn(M1), same label constants, coverage and optimizer budget, two seeds per arm;
select on development data, judge full hard-sign eps^2 on FRESH process blocks; pass eps^2 < 0.3 in both seeds of the Huber arm, M1 control reproduced.
Planning estimate ~3-4 A40-h training + grading (~12 core-h per candidate) + fresh blocks. PI GO 2026-11-09. Predictions (angle lead): Huber arm eps^2 < 0.3 in both seeds [30%]; Huber below BCE by > 2 sigma [50%]. A fired kill is diagnosed, varied and sent to Astra first.

## T-SOFT2 RESULT 2026-11-09 (A40 ~5.4 h, CPU ~53 core-h fresh blocks; sign_soft2/grade/fresh/paired_fresh.json verified by me)
20 FRESH process blocks (960 draws), jackknife over blocks; QUOTABLE halves. eps^2: sgn(M1) 0.401(34); BCE 0.690(94) / 0.701(92); HUBER 0.699(79) / 0.701(86).
HUBER - BCE paired: +0.009(35), -0.000(22). Every trained net ~0.30(10) ABOVE sgn(M1). PASS FAILS (bar 0.3); predictions [30%] / [50%] missed.
Spec change by the worker (judged OK): trainable output scale g = a m (literal Huber pulled margins down 6x; dev eps^2 4-10).
Diagnosis: the excess is in SHALLOW decades -6..-2 (M1 0.03-0.47, nets 0.41-0.84); deep decades -10..-8 ~ M1; wrongly blocked weight 0.0037 -> 0.0064;
82% still from wrongly unblocked; coverage is not the cause (123k-228k configs per decade -9..-6); more steps / lambda x4 give 0.68-0.69.
BCE and Huber end as the SAME sign function (held-out error vs s_G 0.061 in all four runs).
Reading: supervised training of this class does not carry the step's sign onto the loop metric; it adds damage where sgn(M1) is already nearly right.
Sixth failed training variant (BCE, IW, PP-full, gate/keep, soft target...). Step back: stop training stored signs of this class; the live route is the
EXACT sign where it matters (amplitude gate + exact pruning), whose accuracy looked good (parent variant) and whose cost is unmeasured. To Astra (PI rule).

## ASTRA on T-SOFT2 (cj-37ea7c904156, /scratch/a/A.Otaifi/astra/sign_ideas/ASTRA_soft2.md, read; all fresh numbers reproduced to 3e-16)
KILL further BCE/IW/Huber training of the frozen-RBM real-pairing sign class under this recipe (a practical stop, not an impossibility theorem).
Term: training moves toward the target, but its induced change of the kept-bond sum (small denominator next to the node) is too distorted to pay:
in the exact decomposition the squared-change term outweighs the cross term in every arm. (Correction: BCE and Huber are NOT the same sign function:
27/960 roots, 4351 neighbours differ.) Fresh blocks are time-limited (done=False), so errors are block jackknife, not a converged FN measurement.
Parent-spliced eps^2 KILLED as the gate's acceptance test (it grades a different correction). Exact pruning CONTINUES as a component.
NEXT (T-K7, pre-registered before any number; CPU 3-4 core-h, cap 8): the TRUE amplitude-gated sign S_-7 (eq 4: s_0 = sgn(M1) where decade > -7, s_G
where <= -7, applied separately at x, y and every z). Accuracy: exact mixed f_J(x) on the 20 fresh blocks; 256 outer reference bonds stratified by block
and y decade (cover -8/-7/-6) with inclusion probabilities, complete one-swap neighbourhood of each sampled y, parent result as control variate (eq 5).
Cost: complete caller request scopes on a small fixed trace, gate decided from log amplitudes, r = 2 and 3 timed with exact ungated lower levels, plus the
absolute cost of the first-update Jacobi caller. Pass: eps^2 interval < 0.3 AND C3/C2 interval < 3 (absolute cost reported). Lower bound above a limit
rejects that claim; cap reached unresolved = inconclusive. Predictions (angle lead): eps^2 < 0.3 [55%]; C3/C2 < 3 [35%].

## T-K7 RESULT 2026-11-09 (job 17852399, ~4.6 core-h; sign_k7/result.json verified by me; controls pass)
ACCURACY PASSES: true amplitude-gated sign S_-7 (sgn(M1) where decade > -7, exact s_G where <= -7, at every x, y, z): eps^2 0.191 +- 0.048,
95% [0.097, 0.285] on 20 fresh blocks (252 sampled outer bonds, eq 5; halves 0.154 / 0.231, QUOTABLE). First 8x8 sign below the 0.3 bar.
Remaining error sits in shallow decades -6..-3 (0.157 of 0.191), where S_-7 = sgn(M1); deep decades nearly clean.
COST: first-update caller C1 = 0.30 s per request (7.6 ELnp2 calls; proxy trace) = CHEAP. Repeated rounds REJECTED: C3/C2 = 22.3 [19.9, 25.1] with exact
UNGATED lower levels (hard-descendant expansion, 2.4k-50k calls per request at r = 3; heavy requests capped, lower bounds).
Reading: a gated exact one-step sign is cheap AND passes the loop's bar for ONE sign update, with nothing stored. Every-round updates with exact
lower levels are unaffordable. Untested: recursively GATED lower levels (a different updater, Astra) and a gate at k = -6/-5 to remove the shallow part.
Predictions: eps^2 < 0.3 [55%] held; C3/C2 < 3 [35%] missed.

## T-NODE (lead 2026-11-09; pre-registered before any number; runs AFTER Astra's preconditions (cj-e7eef3719cc1): real walker cost, walls, f0)
Question: is S_-7 a better NODE than sgn(M1) at 8x8? FN-GFMC at c = 0 on the fixed amplitude |M1| with sign S_-7 (sgn(M1) where decade > -7, exact s_G
where <= -7; s_G needed only at deep walker neighbours, one level), same code and settings as M1's p=0 (-0.4987565(28), gfmc_m13b/prod/rb8).
Also measure the REAL per-move cost (time per walker step, fraction of moves needing exact s_G) from that run; the proxy trace does not count.
Placement (lead): not in the R1 headline; candidate sign for R2's labels and walls only.
Prediction (angle lead): gain over sgn(M1) of 5e-6 to 4e-5 per site [55%] (cf. M1 p=1 full step, sign + amplitude, -0.498946: 1.9e-4).
KILL: no gain beyond 2 sigma -> S_-7 is not used (a fired kill is diagnosed and sent to Astra first). Precision target sigma(diff) <= 4e-6
(two chains; error of the difference). A40 inside the lead's ceiling.
Code (lead): copy of /scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/grade_bare (gfmc_b2.BareM1Sign, M 1024, dtau 0.1; code shas in prod/run_metadata.txt:
gfmc_b2.py f768e05b, grade_bare.py aa0cf6af, gfmc_aug8.py 8c383172, pp2_lemma.py ef50e129), S_-7 added as a sign option, all else identical; sgn(M1) arm = its B0_k3..k5
(-0.498762 / -0.498755 / -0.498749) reused if the code path is unchanged for that arm, else rerun. Ran on Paderborn H100 originally; A40 or H100 express.

## ASTRA on T-K7 (cj-e7eef3719cc1, ASTRA_k7.md complete despite the job's quota exit; read) 2026-11-09
T-K7 accuracy PASS is sound (replayed exactly); recursion with exact ungated lower levels rejected (C3/C2 >= 22.3, censored). S_-7 = viable candidate
for ONE frozen sign update; FN-energy benefit and real walker cost unproved; recursively gated lower levels = a different updater, worth a later capped
test, no convergence guarantee; k = -6 plausible later (first-round calls 15.4 vs 7.6), -5 not justified now.
Preconditions for T-NODE: freeze B0 = |M1| inside the gate even when the amplitude is refitted; s0 = sign Re[w M1] with the SAME global phase on both
sides of the gate; m_ref -67.03209121446969, alpha -0.1754318714549749, step E -31.915135844116154 (distinct from the Jacobi E' -31.920416); c = 0
needs only x/y signs (simplest first test); time the complete production move (not 0.30 s / 7.6 calls); fix the wall-time ceiling before launch.

## T-NODE STATUS 2026-11-09 (no energy yet; sign_node/; worker's numbers, read)
Controls pass: (1) forced-s0 path reproduces the B0 code path bitwise on one device (30 blocks; broken input differs); (2) S_-7 = stored decades8
labels at 954 x / 134,684 y (0 disagreements; gate off: 1254); (3) walker E_L vs direct ELnp2 5.0e-11 at flipped deep signs; global phase 1.8e-16.
REAL COST (A40, 6 chains): S_-7 2.65x the plain c = 0 step (0.029 vs 0.011 s/move); s_G needed in 45% of moves, 2.1% of neighbour evaluations,
2.9 s_G per move; s_G differs from s0 at 24% of deep neighbours. Spec change: s_G via the pp2_lemma GPU path (= make_sG8; matches labels exactly).
BLOCKED: Paderborn express November quota is nearly used (hlp1_prodA reserves 1072 of the remaining minutes). sigma(diff) <= 4e-6 needs both arms
rerun (~3.0 H100-h +-30%); reusing B0 gives sigma(diff) >= 4.8e-6 (detects gains >= ~1e-5). A40 production ~63 h per S_-7 chain: impractical.
Probe 4186269 pending (express). Decision with the lead: QoS / timing.

## T-NODE BRANCHES (written 2026-11-09 before the verdict of job 4187008)
Measured cost already: S_-7 costs 2.65x the plain c = 0 step per move (A40 probe). Branches by the energy gain G = E(sgn M1) - E(S_-7) per site:
(A) G >= ~2e-5 (large): the first sign update is worth a lot at 8x8 -> (1) hand S_-7 to the lead for R2 labels/walls; (2) every-round becomes the priority:
    next test = Astra's capped RECURSIVELY GATED second round (lower levels also S_-7-gated): its eps^2 and C3/C2 on the proxy, then a real trace;
    (3) k = -6 accuracy/cost (first-round calls ~15 vs 7.6).
(B) 2 sigma < G < ~1e-5 (small but real): S_-7 is useful but modest -> hand it to the lead (their call whether 2.65x per move pays in R2); every-round
    stays open at lower priority; the amplitude loop is the bigger lever at 8x8; next sign test only if the lead's R2 needs it.
(C) G not beyond 2 sigma (KILL as registered): do not use S_-7 as a node. Diagnose first: eps^2 measures damage to the round labels, the node energy
    measures FN at c = 0; walkers rarely visit decades <= -7, so the node test may be blind to where S_-7 differs. Then the sign's value, if any, is in
    the labels/walls (c > 0): the decisive test becomes an R2 label comparison (labels with S_-7 vs sgn(M1)) rather than the node. To Astra before any verdict.
Cost axis for all branches: c > 0 walls need S_-7 two swaps out (d^2 per move); that real cost is unmeasured and must be timed before R2 uses S_-7 in walls.

## T-NODE RESULT 2026-11-09 (Paderborn H100 express 4187008, ~3.4 H100-h; sign_node/prod/{ANALYSIS.md,summary_node.json,post.log}; verified by me from the json)
- KILL FIRED (as registered): E(S_-7) - E(sgn M1) = +7.96e-6 +- 4.1e-6 /site paired (unpaired +8.4(3.6)e-6): no gain; S_-7 leans WORSE at 1.9 sigma.
  Predicted gain >= 5e-6 excluded at 3.2 sigma; >= 2e-5 at 6.8 sigma. sigma(diff) 4.1e-6 vs target 4e-6 (just missed: S_-7 chains hit maxsec at
  2171/2160/2150 of 2950 blocks; F arm complete).
- Arms (quotable.py, 3 chains each, chains agree): S_-7 -0.498746(2.7e-6) [chi2/dof 0.15]; sgn(M1) -0.498754(2.3e-6) [chi2/dof 1.33] (B0 earlier -0.4987565(28)).
- CTRL1 on H100: F_k3..5 = B0_k3..5 bitwise, 1550 blocks each, 0 differing fields; broken arm differs.
- Cost on H100: 5.47 vs 2.01 s/block (2.72x); s_G 75% of S_-7 time; 45% of moves need s_G.
- [WRONG, see ASTRA below] Why the node test cannot see the eps^2 gain (my equation reading, Astra asked blind): S_-7 differs from sgn(M1) only at d <= -7. Walkers spend
  frac_x_deep = 1.8e-3 of their time at such x, and s_G flips 5.4% of those (~1e-4 of walker time); flips at deep neighbours 23.6% of 2.1% of evaluations.
  eps^2 draws equally per decade, so its 0.40 -> 0.19 gain sits where the walker measure is ~1e-3. Per-decade E_mix differences are noise-limited
  (largest |diff| 2.7e-4 at d = -2, where the signs are identical). 6x6 already said this: s_G's step gain was almost all amplitude (A47).
- ASTRA on T-NODE (cj-9c2bd0991219, /scratch/a/A.Otaifi/astra/sign_ideas/ASTRA_node.md, read in full; audit files there): run sound (controls
  re-checked, raw curves audit_raw_*.png, diff k3 fifths chi2/dof 2.40 p 0.048 > cutoff 0.01); keep the operational stop on S_-7 as a node on B0,
  but it is not proof of zero benefit (+-2 sigma interval [-0.1, +16.1]e-6). CORRECTION of my reading above: frac_x_deep x flip_x_frac (1e-4) is a
  fraction of ROW EVALUATIONS, not walker time, and the test was NOT blind: power 68% at a 1e-5 gain, ~100% at 2e-5. My prediction (5e-6..4e-5)
  was a bet without a mechanism; the run lowers it. Exact fixed-amplitude identity: dE_FN = -sum_{dF} t_xy a_x a_y int (u_x/a_x + u_y/a_y)^2 (eq 5).
  The +8e-6 lean may be noise or a sign-amplitude mismatch; not separable from this run (eq 7), and NOT a tax to carry onto B1.
  Label route OPEN with a mechanism: delta f(x) = log(1 + v_x/K) - log(1 - v_x/D), so a sign change moves the Jacobi target strongly where the kept sum
  K is small (eq 9, checked on 960 roots to 1.6e-15). Decisive test = R1' sign ablation: same B0, pool roots, warm start, budget, c, f0, E' as R1;
  S_-7 frozen on B0, its own labels and RE-SAMPLED blocked partners (old pool partners miss newly blocked bonds); grade the bare guide S_-7 x B1_S vs
  R1's -0.498803(3.2e-6), sigma(diff) <= 4e-6, gain > 2 sigma. Cost NOT 3.1 H100-h: ~5.5 H100-h fit + grade (2.72x grade) plus relabelling of
  2.0e6 roots x 2 partners, possibly ~500 core-h (unmeasured). "Walls must match the node" is the chosen iteration, not a theorem.
  Next (Astra): <= 1 core-h offline relabelling/cost pilot (64 roots over the 8 fitted decades, 2 partners each, full neighbourhoods, gate, labels, rho;
  gate-off control reproduces old labels; wrong-endpoint-sign broken control). Not approved by Astra: k = -6, longer k = -7, online c > 0.
  Code defects to fix before reusing the provider: GatedSign.__init__ sets self._elnp = None (shadows the method; small-margin fallback would crash;
  sg_recheck = 0 in all runs, so these results are unaffected); analyze_node.py reports complete=true from status OK (S7 chains completed=false).
- Branch C: S_-7 is not used as a NODE. Its value, if any, is in the labels (c > 0); test only on the lead's loop metric.
- Lead 2026-11-09 (verified the gate; paired per chain +10.9 / +1.5 / +7.8e-6; kill stands). Label-route metric = the refit net's bare FN energy at
  c = 0, same code, vs R1's -0.498803(3); eps^2 is only a screen (8x8 link to energy uncalibrated). T-HYB constraint: walls must match the node, so
  S_-7 walls in f_J force an S_-7 node, which costs +8e-6 -> a label gain must exceed ~1e-5 to show. Cost R1' fit ~1.7 + grade ~1.4 H100-h, after the
  headline and only if Astra leaves a mechanism. Lead's prior 25%. Design nothing until Astra replies.

## RELABEL PILOT RESULT 2026-11-09 (sign_relabel_pilot/{PILOT.md,pilot.json}; 0.51 core-h; worker; numbers checked by me in pilot.json)
- Full-pool S_-7 relabelling of R1's pool (2,000,175 roots, K = 2) = 15,458 (+-524) core-h, 4.9e8 exact s_G calls (0.11 CPU s each); decades -7..-9
  are 83% of it (s/root 4.2 at d -2 -> 41.9 at d -9; s_G calls/root 8 -> 381). Stored gate-off labels 0.38 s/root. Cache hit ~30%.
- Controls: (a) gate off reproduces stored R1 labels/partners/rho on 64 roots to 8.9e-13; (b) negating gated endpoint signs changes 63/64 labels
  (max |d lnT| 5.3; the 64th root never reaches the gate). Fixed-provider fallback agrees; the original crashes (TypeError), as Astra found.
- Blocked sets change at 59/64 roots (11.7% of S_-7-blocked bonds not blocked under sgn(M1)); 6/128 sampled partners new (all at d -8/-9): old
  partners not reusable. Caveats: shared workstation (load ~10), sg_chunk 16; Wbar not computed.
- Bill of the R1' ablation: ~15,500 core-h relabel (a GPU port is unmeasured; my rough scaling from T-NODE's s_G throughput is ~25 H100-h, a
  guess) + ~5.5 H100-h fit/grade. My recommendation: park the S_-7 label route (one round only, lead's and my prior 25%). Cheapest untried variant:
  a 10% sub-pool (~1,550 core-h) with its own s0 control fit (+2 fits, +2 grades, ~9 H100-h). Lead decides.
- PARKED by the lead 2026-11-09: 15.5k core-h for one round at a 25% prior does not pay; 10% sub-pool variant recorded as cheapest untried (TRIED_IDEAS A49).
  Every-round question goes back to the PI; lead's input: 8x8 headline interim lean -1.5e-5 (2.5 sigma, final tonight), its limits ranked overlap ~50%, sign ~30%, deep fit ~20%.

## T-RG (PI 2026-11-09: "the exact sign where the wavefunction is tiny had a lot of hope, and repeating it"; pre-registered before any number)
Question: can S_-7 be REPEATED every round at bounded cost if the lower rounds are gated too (Astra's eq 1, ASTRA_k7.md (3)):
t_0 = s0; t_{r+1}(x) = s0(x) outside D (decade > -7), sgn[b_x t_r(x) + sum_y a_xy t_r(y)] inside D; b_x = 1 + alpha(H_xx - E), a_xy = alpha H_xy B_y/B_x.
Equation for the cost (why T-K7's repetition blew up): a deep root has on average 132 deep neighbours (ASTRA_k7, 385 fresh deep roots), so
C_r ~ (unpruned deep children)^r; shallow children cost nothing (known s0). The only lever is exact partial-sum pruning: stop expanding when
|known sum| > |b_x| + sum of unresolved |a_xy| (cheap shortcut certified 0/385 before any deep child is resolved; adaptive pruning untested).
Test: T-K7's cost machinery (sign_k7/cost, same proxy trace and request scopes) with eq-1 recursion, shallow children from s0, deep children resolved
cheapest-first with certified pruning, cache per (round, configuration). Report C1, C2, C3 (request-weighted CPU s), C3/C2 with bootstrap interval,
deep children resolved per request, and roots whose t_2 differs from t_1 (Astra: 175/960). Controls: r = 1 reproduces S_-7 at every root (T-K7 labels);
pruning off gives identical signs (exactness); a broken certificate (drop the unresolved sum) must give wrong signs.
PASS: C3/C2 interval < 3. KILL: lower bound >= 3 (then diagnose: fan-out per level, Astra). Cap 8 CPU core-h; capped requests = lower bounds.
Prediction (angle lead): pass 20% (deep configurations cluster). Cost only: round-2 accuracy needs its own reference, designed only if this passes.
Run dir /scratch/a/A.Otaifi/ansatz_runs/sign_rg (worker).

## FRESH-EYES CONSULT (Fable, no CLAUDE.md, PI request 2026-11-09; /scratch/a/A.Otaifi/astra/fable_fresh/FRESH.md, read)
Main claim (80%): the second sign step changes only node-shell configurations, so its gain is second order and need not grow with L (6x6: second
steps -0.43..+0.39e-6 vs first 5.3-11.4e-6); the lever is the base guide (our M1 VMC -0.498674(12) vs published RBM+PP -0.498886(1),
2005.14142; Varbench RBM+PP -0.498963(2) below our p=1 FN -0.498946(5): checked against TRIED_IDEAS I2 and PLAN.md l.19-20).
Ranked: guide first then p=1 + FN + variance extrapolation 75%; restricted-class E_FN gradient on the real PP pairing only (C15 stage (c), never run)
45%; Ising-ground-state sign labels at fixed amplitude (2207.10675) 40%; forward-walked ln g instead of the Jacobi head 30%.
My check: its "0.18% of walker weight" reuses frac_x_deep, which Astra showed counts row evaluations (walker residence below -7 is tau 1.1e-3);
its claim that the S_-7 null was predictable by weight counting is therefore unsupported (Astra: 68% power at 1e-5). "6x6 second steps small" is 6x6 (PI: not a verdict).

FABLE AFTER THE PI'S PUSHBACK (FRESH.md section 10, read): concedes the frac_x_deep error and that the S_-7 null was a measurement, not predictable.
2a holds only near convergence: round r's gain ~ remaining wrong-sign weight, contracting by c_r per round (A1: 18x, then 5x from Marshall), so the
loop needs r* = log(w0/w_floor)/log c rounds (1 from M1, 3-4 from Marshall). Case for the loop over SR: the Marshall trap (2002.04613), since a
projection step flips bulk signs without driving amplitudes through zero. Proposed 8x8 bad-start test (Marshall x |M1|, A13 reference/held-out):
A = rounds 2-3 of the stored loop (one-hop labels); B = Ising-ground-state labels at fixed amplitude (2207.10675); C = SR training of the same net at
equal GPU-h (Marshall-trap control, run first). PASS c_2 >= 3 and c_3 >= 2; KILL c_2 < 2; loop unnecessary if C reaches w_2(A). ~12 A40-h + 0.4 H100-h.
My check: c_r is a wrong-sign-WEIGHT metric, and LESSONS says cutting w_T can raise the label error (8x8 gate (a)), so the grade must be the FN energy
per round (lead's metric), with w only as a screen. 12 A40-h exceeds my takeover ceiling (8): design at the check-in with Astra's answer (QUESTION8 (6)).

## T-LEV (takeover, angle lead's call on Fable's step; pre-registered before any number; CPU <= 10 core-h)
Question: does the fixed-amplitude SECOND sign step have more leverage at 8x8 than at 6x6 (PI's premise "a better sign every round" vs Fable's 2a)?
m2(x) = [1 - alpha(H_xx - E)] s_G(x)|B_x| - alpha sum_y H_xy s_G(y)|B_y| (s_G = first-step sign, fixed |B|);
Lambda_L = (1/N) sum_x p(x) |V(x) - K(x)| [sgn m2(x) != s_G(x)], p = walker residence weight by decade with the panel's inclusion weights
(8x8: sign_k7 960-root panel, p from sign_node prod tau_dec of the sgn(M1) arm; 6x6: exact B2-fixed tables, p exact).
CALIBRATION GATE (first, LESSONS: check a proxy on known cases): at 6x6 the same proxy for the FIRST step (s0 -> s_G) and the SECOND step must order the
measured gains (first 5.3-11.4e-6, second -7.6e-8 /site, STEP 0' arm (a)): Lambda_6(first)/Lambda_6(second) >= 10, else the proxy is uninformative
and nothing below is read. Broken control: proxy with p uniform over decades must change the 8x8 number (shows p acts).
Reads (recommendations to the PI, not automatic): R = Lambda_8/Lambda_6 <= 3 -> second step at 8x8 likely ~1e-6/site: recommend the PI move effort
to the guide; R >= 10 -> premise alive: GATE 1-2 plan; between -> GATE 1 only. Bootstrap interval over roots; a read needs the whole interval in a band.
Caveat: misses the refreshed-amplitude second step (needs the second shell). Prediction (angle lead): R <= 3 [45%], R >= 10 [20%].
Run dir /scratch/a/A.Otaifi/ansatz_runs/sign_lev (worker).
STOPPED 2026-11-09 (partial, 0.15 core-h, sign_lev/lev8.json): Lambda_8 = 4.9e-5 [95% 1.5e-5, 1.1e-4], one d -5 root ~half; 177/960 roots flip; no calibration, no Lambda_6, no read. (PI: the goal is a method that scales; at large L the starting network is bad). T-LEV measures leverage from an
already-good sign (M1), so no outcome changes the decision. Fable's 2a holds only from a good start. Our own records from a BAD start contradict it:
A1 (6x6 from Marshall, wrong weight 2.0e-2 -> 1.1e-3 -> 2.3e-4: the second step gains ~5x again); C1 (exact loop from Marshall converges, iteration
count flat 16 -> 36 sites); A13 (8x8 from Marshall: stored net + exact hop closes 98.5% of the Marshall -> ViT gap).
Hypothesis (angle lead, ~55%): storage is easy while the remaining sign errors sit in high-amplitude configurations (bad start, A13), and hard once
only deep-tail errors remain (good start, A48); the tail is then the endgame, where Fable's second-order argument applies. Test regime for
"every round" = a deliberately bad start at 8x8 (Marshall or a weak network) standing in for large L; design at the check-in, Astra first.

## T-BAD (PI GO 2026-11-09 21:10: "go for testing"; DRAFT pre-registration, finalised after Astra QUESTION8 (6) and the cost probe, before any number)
Question: from a BAD start at 8x8 (stand-in for large L), does the stored loop keep lowering the energy in rounds 2 and 3? Round r: labels = the
one-hop threshold-step sign of guide r; store them in a sign net; guide r+1 sign = net_{r+1} + one exact hop (constant cost per round, no nesting).
Base: A13 machinery (experiments/signs_8x8, results/signs_8x8; runs Chatty/runs/signs8): amplitude a = projected ViT fixed, start Marshall M;
round 1 is DONE there: s_net^M + hop, paired VMC-referee E -0.498711(71) vs ViT sign -0.498785(52), Marshall -0.493748(238), K1_M -0.498186(129).
Arms: A = rounds 2 and 3 of the stored loop; C = SR (variational-energy) training of the same sign-net class from M at equal GPU-h (Marshall-trap
control; Fable: run first). B (Ising-ground-state labels) deferred.
DESIGN ISSUE found while drafting (not in Fable's cost): A13 trained on samples + ALL their one-hop neighbours. Round-2 labels at a NEIGHBOUR y need
s_1 on N1(y), i.e. r_net at two hops from y = a on the THREE-hop set of the sample (~3-4e5 ViT evals, 70-90 s/sample on a 2080 Ti); labels on samples
x alone need only the stored two-hop set. So round >= 2 either trains on samples only (many more samples: two-hop data ~2 s/sample) or pays three hops.
This is the real per-round cost of storage; it is constant in r but sets the sample budget.
Metric: screen = A13's paired variational referee (RB-type, per-chain SE); deciding = FN energy at c = 0 on fixed |amplitude| per round (lead's metric
class; asked to confirm). Reads (draft): PASS g2 = E1 - E2 and g3 = E2 - E3 both beyond 2 sigma (paired); KILL g2 not beyond 2 sigma (storage caps
the loop at one round); loop unnecessary at 8x8 if arm C reaches E <= E2(A) at equal GPU-h. Prediction (angle lead): g2 > 2 sigma 60%, g3 40%.
Budget: PI GO; proposed cap 20 A40-h + 1 H100-h for stage 1 (A, C screens), FN grade only if the screen passes.
SCREEN CALIBRATION (lead 2026-11-09, registered before running): FN c = 0 on the fixed amplitude for the round-0 (Marshall) and round-1
(s_net^M + hop) signs. The VMC screen is trusted for rounds 2-3 only if FN ranks round 1 below round 0 as VMC does AND the FN gain E0 - E1 is within a
factor 2 of the VMC gain (5.04e-3 - 7.4e-5 = 4.97e-3 /site, paired, results/signs_8x8). Otherwise FN grades every round from the start. Inside the 20 A40-h cap.
Now: cost probe (worker, <= 1 A40-h): two-hop data rate on A40, round-1 net + hop evaluation rate, three-hop rate on 20 samples. Run dir sign_bad.
COST PROBE RESULT (A40 job 17870133, 0.21 A40-h; sign_bad/probe/PROBE.md, read): two-hop data 2.13 s/sample (10,157 states); round-1 net + hop sign
0.037 s at a fresh x, its local energy 2.35 s/sample; three-hop set 4.6e5 states, 87 s/sample. Rounds 2+3 without training: (a) samples-only, 32k/round
+ referee 55.7 A40-h (33.0 with the ViT data cached, fixed amplitude); (b) A13-style three-hop 130.9 (77.3). Per 1000 samples per round: (a) 0.70 h,
(b) 29.3 h. Neither fits 20 A40-h; (a) fits at ~10-12k samples/round uncached. Risk: samples-only training gives far fewer training states than A13
(2048 samples + ~3e5 neighbours), and A13's nets were data-limited, so a weak round-2 net could fire a false kill. ViT parity with the old run exact.
/scratch is at 958G of 972.8G soft quota: any cache goes under /project/theorie/a/A.Otaifi/runs/j1j2, not /scratch.
Decision after Astra (QUESTION8 (6)): round 2 only first (the kill is g2), sample count vs data-limit risk, and whether the cap must rise (PI's call).

ASTRA ON T-BAD (cj-9a275217f646, /scratch/a/A.Otaifi/astra/sign_ideas/ASTRA_fnsign.md section 6, read in full): GO on the question, amended:
(1) recurrence (6a): n_{r+1} <- fit(S_r), S_{r+1} = K_T[n_{r+1}] (fit the DEPLOYED sign, then one hop). My draft fitted K[S_r] = two ideal steps per round and
needed three-hop data; (6a) needs only the two-hop set for neighbour labels (CPU check 2.85e-14). (2) 8,192 tempered root packets/round with all ~145
neighbour labels, learning curve 2k/4k/8k, doubling to 16k if still improving; failure while still data-limited = no verdict. (3) VMC referee = diagnostic,
NOT a veto (disagrees with the lead's calibration logic: a large round-0->1 agreement does not calibrate the small round-1->2 sign). (4) Decide by FN c = 0
of the DEPLOYED S_r; g* = 1e-5, sigma(g) <= 3.5e-6; kill only if g + 2 sigma < g* after data adequacy. (5) SR control with a continuous phase, same capacity,
matched compute, FN-graded; Ising arm deferred (2207.10675 is a greedy heuristic). Budget A + C ~22 A40-h (35 with doubling) + an UNMEASURED FN bill:
a full row of the ViT + hop sign costs 2.35 s on an A40, so FN on the A13 amplitude may be unaffordable (100k rows ~65 A40-h).
MY DECISION (takeover): price FN before any learning spend. Stage 0 on the |M1| amplitude (T-NODE-validated GFMC, cheap amplitude) instead of the ViT:
time FN c = 0 per move for Marshall x |M1| (bare), a stored CNN sign (net-only), and net + hop (deployed S_r); short Marshall x |M1| FN run (round-0 point).
Cost <= 2 A40-h. With |M1| the A13 round 1 must be redone (its labels used the ViT amplitude). Full T-BAD budget goes to the PI at 09:00 with these numbers.
STAGE 0 RESULT 2026-11-10 (A40 jobs 17872472/3, 17874751; 2.28 A40-h; sign_bad/stage0/STAGE0.md, read): s/move at M 1024: sgn(M1) 4.85e-3, Marshall 4.9e-3,
stored CNN (net-only) 1.61e-2, deployed net + one hop 0.77 (+-30%; 87% sign evaluation, ~1e4 unique net states per move). Controls pass (generic path =
BareM1Sign bitwise 20 blocks; broken differs 6554/6554; hop sign vs recomputation 4.5e-11, 0 mismatches). Round 0 Marshall x |M1|: -0.495471 / -0.495477
(225 blocks/chain, NOT QUOTABLE, plot only), ~3.3e-3 above sgn(M1). FN on the deployed hop sign: 292-1837 A40-h per chain at sigma 1e-5 = UNAFFORDABLE.
DECISION (takeover, branch pre-stated in Running): deploy and FN-grade the STORED NET ALONE each round (the scalable deployment: per walker step cost =
one net evaluation per neighbour, 3.3x bare); the hop is used only offline to make labels. Scope change recorded: this tests "store each round's one-step
sign and use the stored sign", not Astra's "net + hop" deployment. Finding in itself: a one-hop dressed sign costs ~150x per FN walker step at 8x8.
T-BAD FINAL (registered 2026-11-10 before any round-1 number):
 recurrence: n_0 = Marshall M; labels_r = K[n_r](z) = n_r(z) sgn[1 + alpha(E_L(|B0| n_r; z) - E)] on training states z (root + all valid one-swap neighbours),
 alpha -0.1754318714549749, E -31.915135844116154 (the loop's sign step, = threshold T = E - 1/alpha); fit n_{r+1} (A13 CNN class, D4 x flip averaged,
 Marshall x sgn(logit)); deploy n_{r+1}. Amplitude fixed |B0| = |M1| everywhere. Data: tempered (beta 1/2) root packets with two-hop |B0| sets;
 learning curve 2k/4k/8k packets (held-out label disagreement and held-out complete-neighbourhood E_L error); final net from 8k; doubling to 16k if 4k->8k
 still improves held-out error by > 10% (relative).
 Metric: e_r = FN c = 0 energy/site of (|B0|, n_r), 2 chains from the T-NODE starts, quotable.py; sigma per arm <= 3e-5 (gains from a bad start are
 >> 1e-5; refine only where a decision needs it). g_r = e_{r-1} - e_r, sigma(g) from both arms.
 Reads: round r USEFUL if g_r > 2 sigma(g_r). KILL of "storage carries the loop past one round": g_2 not beyond 2 sigma with data adequate
 (4k->8k change < 10%) -> diagnose (storage loss: compare held-out label error of n_2 vs n_1; and the exact one-step leverage of K[n_1] on a panel), Astra.
 Data-limited (still improving) -> no verdict, double data.
 Predictions (angle lead): g_1 in [1.5e-3, 3.3e-3] 75%; g_2 > 2 sigma 60%; g_3 > 2 sigma 45%. Control C (SR, continuous phase) after round 2.
 Budget from measured rates: data ~0.5 A40-h/round, fit ~1-2, FN ~2 chains x (1-4) A40-h per sign; ~10 A40-h per round.
ROUND 1 PHASE A RESULT 2026-11-10 (A40 17875220 data 1.55 h, 17877190 fit 1.33 h; runs/j1j2/sign_bad/r1, sign_bad/r1/; worker's numbers, read):
 10240 tempered roots (8192 train / 2048 held-out by chain), 1,468,952 states, labels K[M] (minus share 25.6%). Label controls: 20 states vs direct
 recomputation 1.5e-10, 0 sign mismatches; wrong alpha changes 3.9-25.6% of labels. Learning curve (held-out disagreement / E_L mean abs err, total units):
 2k 0.110 / 3.52; 4k 0.106 / 3.22; 8k 0.103 / 3.00 (no-flip 0.257; Marshall E_L err 4.42). 4k->8k 3% (< 10%): no 16k. Train error RISES with n
 (0.084 -> 0.099): optimisation/capacity-limited, not data-limited. By |B0|^2 decade: 0.1% at >= -1, 3.3% at -5, 12% at -7, 22% at -9, chance below -13.
 n_1 = runs/j1j2/sign_bad/r1/fit/net_8192.pkl, sha256 33349343...93ddc. Worse fit than A13 arm M (held-out 6.7% on neighbours), on another amplitude.
 DECISION: grade round 1 now (launchers read by me; Marshall 2 h, net 16 h ceilings, 350 blocks/chain, 2 chains each) and, in parallel, a FIT-RECIPE
 CHECK before round 2 (registered now): 8k roots, steps 60/root and a second seed; adopt for round 2 if held-out disagreement drops > 10% relative;
 n_1 is regraded only if g_1's decision depends on it. <= 2 A40-h (raised to 4 A40-h on measured cost 0.75 h per 30-step fit: three fits ~3.7 h).
FIT-RECIPE CHECK RESULT 2026-11-10 (A40 17885650-52, 3.70 A40-h; runs/j1j2/sign_bad/r1/fitcheck; worker's table, read): held-out disagreement
 0.1029 (30 steps, seed 0) / 0.1019 (60, seed 0) / 0.1028 (30, seed 1) / 0.1025 (60, seed 2); seed spread ~0.1%, recipe effect <= 1% (threshold 10%):
 KEEP 30 steps/root. Train error falls slightly with steps, held-out does not: the CNN class (or optimiser), not data or length, limits the fit; deepest
 decades at chance for every fit. Caveat for the kill rule: a round-2 null could be capacity-limited; the diagnosis must test a larger class before a verdict.
ROUND 2 PHASE A started 2026-11-10 (before g_1, to save wall time; g_1 partial is far below Marshall): labels K[n_1] on the round-1 roots/states (same split),
 fit n_2 with the round-1 recipe, stage FN of n_2 as for n_1. Run dir sign_bad/r2.
ROUND 1 FN RESULT 2026-11-11 (A40 17885644 Marshall, 17885645 net; sign_bad/r1/fn_*/ANALYSIS.md; raw curves quotable_*.png looked at by me: stationary,
 one single-bin excursion in chain k4 near block 80): e_0 (Marshall x |M1|) = -0.495522(23), e_1 (stored n_1 x |M1|) = -0.498158(17), both QUOTABLE
 (2 chains each, chi2/dof 0.35 / 0.01). g_1 = 2.636(29)e-3 /site: USEFUL, inside the predicted [1.5, 3.3]e-3 band. Reference sgn(M1) -0.498754(2.3e-6):
 n_1 closes 82% of the Marshall -> sgn(M1) gap (remaining 5.96e-4). Round 2 FN 17893815 decides whether storage carries a second round.
ROUND 2 PHASE A RESULT 2026-11-11 (A40 17888468, 1.86 A40-h; runs/j1j2/sign_bad/r2; worker's numbers, minus-share definition checked by me in r2_labels.py):
 labels K[n_1]: controls pass (20 states vs direct 1.2e-11, 0 mismatches; Marshall in place of n_1 reproduces round 1 on all 1,468,952 states; broken differs).
 K[n_1] != n_1 on 17.1% of states (0.1% at d >= -1, 6.3% at -5, 20.6% at -7, 38-45% at -9..-11); many repair n_1's own fit errors (n_1 held-out 10.3%).
 (minus_share 0.499 is the ABSOLUTE sign share, not comparable to round 1's relative 25.6%.)
 n_2 fit: held-out disagreement 0.1042 (n_1: 0.1029), flips 0.198, keeps 0.069, E_L err 3.37 vs Marshall 4.69; deep decades near chance as before.
 n_2 = runs/j1j2/sign_bad/r2/fit/net_8192.pkl sha256 c7b16b7b...6c (checked). FN of n_2 submitted (launcher read by me: copy of r1 with paths/seeds 41/42).
ROUND 2 FN RESULT 2026-11-11 (A40 17893815; sign_bad/r2/fn_net/ANALYSIS.md; raw curve quotable_n2.png looked at by me: stationary, chains overlap):
 e_2 (stored n_2 x |M1|) = -0.498658(9), QUOTABLE (chi2/dof 0.02). g_2 = e_1 - e_2 = 5.00(19)e-4 /site: USEFUL (26 sigma). Prediction (g_2 > 2 sigma, 60%) held.
 Gap to sgn(M1) -0.498754: 3.232e-3 (Marshall) -> 5.96e-4 (n_1) -> 0.96e-4 (n_2): contraction x5.4 then x6.2 per round.
 READING: from a bad start at 8x8, storing each round's one-step sign in a CNN and deploying the stored net carries the loop through TWO rounds with
 large, contracting gains, at a per-walker-step cost of one net evaluation per neighbour (3.3x bare). Fixed amplitude |M1|; the net class is capacity-limited.
 Next: round 3 (labels K[n_2], same pipeline; g_3 now ~1e-4 scale, sigma per arm ~1e-5 suffices); then control C (SR, continuous phase, matched compute).
ROUND 3 PHASE A RESULT 2026-11-11 (A40 17899661, 2.94 A40-h; runs/j1j2/sign_bad/r3; worker's numbers, launcher diff vs r2 read in its report):
 labels K[n_2]: controls pass (direct 1.2e-11, 0 mismatches; n_1 in place reproduces round 2 on all states; broken 16.6%). Flips K[n_2] != n_2 12.3%
 (round 2: 17.1%); 13.5% at d -7, 31-40% at -9..-12. n_3 held-out disagreement 0.0986 (n_1 0.1029, n_2 0.1042), E_L err 2.62 (heavy-tailed, rms 7.9).
 n_3 sha256 5b8b6dc4...a8f1. FN of n_3: 17900939 (16 h), watcher 2544452 (PPID 1); gate r3/code/r3_analyze_fn.py (g_3 = e_2 - e_3).
STORAGE SCREEN (PI asked 2026-11-11 whether this is the best training; registered before any number; offline on the round-3 labels, <= 3 A40-h):
 arms at 8192 roots, same held-out table: (a) warm start from n_2, same steps; (b) warm start, half the steps; (c) wider CNN 128 channels x 6 from scratch;
 (d) deeper 64 x 10 from scratch. Baseline n_3 (0.0986 / 2.62). Adopt for round 4 an arm that lowers held-out E_L error or disagreement by > 10% relative,
 or matches them at < 60% of the cost (seed spread ~0.1-2%). Label accuracy is a screen only; the FN grade of round 4 decides. Pair-product full-projection
 class: a larger build, deferred.
STORAGE SCREEN RESULT 2026-11-11 (A40 17901025-27, 17900956 bench; 2.51 A40-h; runs/j1j2/sign_bad/screen; worker's table, read):
 held-out disagreement / E_L abs err: n_3 0.0986 / 2.62; (a) warm, full steps 0.0984 / 2.64; (b) warm, half steps 0.0989 / 2.65 at 51% cost; (d) 64x10
 0.0913 / 2.62 at 1.8x cost (-7.4% disagreement, better at d -7..-13 by 0.01-0.03); (c) 128x6 not run (3.5x per step). Rule: (b) adopted for round 4
 (same accuracy, half the training cost); warm start gives no accuracy gain. (d) is the only real accuracy gain, below the 10% bar and costlier per walker
 step; kept as the candidate if round 3/4 stall. Depth helps more than training length: consistent with a class limit.
ROUND 3 FN RESULT 2026-11-11 (A40 17900939; sign_bad/r3/fn_net/ANALYSIS.md; raw curve quotable_n3.png looked at by me: stationary within noise, chain k3
 possibly drifting up ~1e-4 over the last third; k4 fifths chi2/dof 2.08, p 0.08; chains agree chi2/dof 1.17; scatter error quoted):
 e_3 = -0.498709(10). g_3 = e_2 - e_3 = 5.1(13)e-5: USEFUL (3.9 sigma). Prediction (g_3 > 2 sigma, 45%) held.
 Sequence e_0..e_3: -0.495522(23), -0.498158(17), -0.498658(9), -0.498709(10). Gap to sgn(M1) -0.498754: 3.23e-3, 5.96e-4, 9.6e-5, 4.5(1.0)e-5;
 contraction x5.4, x6.2, x2.1: the gains are slowing; the loop has not yet reached the VMC-trained sign.
 Reading (hypothesis): the storage loss (CNN at chance below d -11) is starting to dominate the one-step gain. Test of it below (T-CAP8).
NEXT, registered 2026-11-11 before any number (takeover):
 T-CAP8 (capacity attribution at fixed labels): FN c = 0 of the screen arm (d) net (64x10, round-3 labels, sha 86c5dc8e...499e) vs e_3 (64x6, same labels).
  Prediction: e(d) below e_3 by > 2 sigma, 40%. If yes, storage capacity limits the loop -> round 4 with the deeper class; if no, labels/step limit -> round 4
  with the current class to test convergence. 2 chains, 350 blocks, seeds 61/62.
 CONTROL C (SR, PI's question 2026-11-11 "is the loop cheaper than VMC"): same 64x6 CNN class with a continuous phase output theta(x) (psi = |B0| e^{i theta}),
  from Marshall (theta = 0 relative to Marshall), SR/minSR on the variational energy at fixed |B0|, matched compute = labels + fits of rounds 1-3
  (~7.7 A40-h); hard sign extracted from cos(theta) with a frozen convention; graded by the same FN c = 0. Reads: e_C <= e_3 at matched compute -> the loop has
  no demonstrated advantage at 8x8 (not a statement about larger L); e_C clearly above e_3 -> loop beats gradient training of the same class.
T-CAP8 RESULT 2026-11-12 (A40 17905447; sign_bad/cap8/fn_net/ANALYSIS.md; raw curve quotable_deep.png looked at by me: stationary, chains overlap):
 e_deep (64x10, round-3 labels) = -0.498731(9), e_3 (64x6) = -0.498709(10): d = 2.2(14)e-5, 1.6 sigma: NOT beyond 2 sigma (prediction 40% did not hold),
 but a lean of half the remaining gap to sgn(M1) (e_deep is 2.3e-5 above it). Reading: INCONCLUSIVE at this resolution (Astra's rule: "not beyond 2 sigma"
 alone is not a verdict). Registered branch said "round 4 with the current class"; I HOLD round 4 instead (decision, takeover): its expected gain (~1e-5) is
 below the unpaired resolution (sigma(g) ~1.3e-5), so it would read null whatever happens. The paired FN estimator is now the bottleneck for T-BAD round 4,
 T-CAP8's resolution and T-STRONG alike.
CONTROL C PHASE 1 RESULT 2026-11-12 (A40 17924353 7.72 h + probe 17905531 0.2 h; sign_bad/ctrlC; worker's numbers, launcher read by me):
 minSR (written here; validated: gradient vs autodiff 8e-14 / FD 2e-8, broken Re-for-Im off by 4.2; E_L of theta = pi set vs r1_lib 2.1e-14) on psi = |M1| M e^{i theta},
 64x6 CNN phase, 1457 steps at matched compute 7.72 A40-h. theta = 0 is a stationary point (E_L real): a 0.02 rad start collapsed back to Marshall on 4x4,
 so production started at 0.3 rad rms (accepted by me; recorded deviation from "small"). E_var -0.49367 -> -0.49695(32), still falling slowly;
 hard sign flips only ~1.6% of sampled configurations vs Marshall (loop n_1: 28% of tempered states); hard-sign variational E -0.4958..-0.4971, flat
 after 50%. Suggestive of the Marshall trap (gradient training barely moves the sign), NOT a verdict: FN of the hard sign decides (gate reports D vs e_0..e_3).
CONTROL C RESULT 2026-11-12 (cip a40-24gb slices 17931121 k3, 17931262 k4 (k4 stopped at maxsec, 322 of 350 measured blocks); ctrlC/fn_net_slice/fn_summary.json, w_k4/ANALYSIS.md):
 e_C (SR-trained phase net, hard sign, 7.7 A40-h, matched to the loop's rounds 1-3) = -0.497651(15), QUOTABLE (chains chi2/dof 0.58).
 vs the loop: D_0 = -2.13e-3 (C beats Marshall), D_1 = +5.07e-4, D_2 = +1.007e-3, D_3 = +1.058(18)e-3: LOOP_BEATS_C at 59 sigma (registered read on e_3).
 The loop's ROUND 1 alone (~2.9 A40-h of labels + fit) is already 5.1e-4 below SR at 7.7 A40-h. Scope: one SR setting (minSR, eta 0.05, 0.3 rad start, 1024 samples),
 still falling slowly at the end; hard sign moved only 1.6% of configurations from Marshall (the Marshall-trap picture of 2002.04613). It does NOT show SR cannot
 get there with other settings or more compute; it shows the loop is far cheaper for this class at 8x8 from a bad start.
## T-RG RESULT 2026-11-09 (Slurm 17867357, 36 tasks rc 0, ~1.5 core-h; sign_rg/{RESULT.md,result.json}; numbers checked by me in result.json)
KILL FIRED: C3/C2 = 18.3, 95% [17.1, 19.5] (C3 a lower bound: 5/18 requests capped at 600 s). C1 0.25 s (7.6 calls), C2 5.46 s (168), C3 >= 99.7 s (>= 3171).
Gating the lower rounds cut C2 ~10x vs T-K7's ungated recursion, but the ratio per round stays ~18.
Diagnosis (equation): C_{r+1}/C_r ~ (deep children per deep node) x (fraction left after pruning) ~ 25 x 0.3-0.4. Measured: level 2 634 -> 191 resolved
per request (70% pruned); mode 3 level 2 10877 -> 4249 (61%), level 3 365 -> 99 (73%). The certificate almost never closes before a deep child is
resolved (0 at level 2, 0.71/request at level 3). The term is the fan-out of deep children, ~25 per level: deep configurations cluster (ASTRA_k7: ~132 deep
neighbours per deep root). Pruning would need to remove ~95% per level to reach C3/C2 < 3.
Controls: r = 1 reproduces T-K7 S_-7 0/351; pruning off identical 0/351 (r = 2; r = 3 only 0/2, affordable on 2 requests); broken certificate wrong 99/351 (r = 2), 33/145 (r = 3).
t_2 != t_1 at 97/351 deep configurations (27.6%): the second gated round changes deep signs a lot.
Cheap untried variants (for Astra, before any verdict): other pruning orders (largest |a| first was used); a deeper gate (k = -8 or -9: fewer deep
children per node); exact sign for the deepest decades only plus storage for the rest. Verdict deferred to Astra (QUESTION8 item 7).

ASTRA ON THE FN-TRAINED SIGN (same file, sections 1-5): the finite-cut majorisation is exact (dE <= Q = -sum_cut t a a (g_x+g_y)^2, g = u/a), and it
removes the explicit 1/K label pole, but mixed walkers alone do not give g (off-diagonal FN-state ratios); hard signs have no gradient (a continuous
phase changes the problem). The P4 rule with FN ratios is not a descent certificate unless a ~ u. Precedents: McFarland-Manousakis 2112.14182 (direct
DMC-energy gradient, molecules), Nakano JCTC 2024 (restricted-class FN optimisation), Caffarel 2609.01301 (SHDMC can RAISE E_FN). Prior that a
restricted FN-aware learner gives a useful stored second update at 8x8: 30-40%. Cheapest test: <= 8 CPU core-h on the 6x6 exact B2 tables (sign_q0r),
an information-cost test of the estimator, not a verdict on 8x8. Not run yet (T-BAD first); offered at the check-in.
T-RG (section 7): cost kill stands; my diagnosis double-counted pruning (~25 is already the post-pruning paid fan-out; 87-111 candidates per level
would need ~97% pruning). Only variant worth a capped screen: deeper gate k = -8/-9 (<= 4 core-h), if the angle keeps exact recursion open.
## T-FNI (takeover; Astra ASTRA_fnsign.md section 5, registered there before any number; CPU <= 8 core-h)
Information-cost test of an FN-trained stored sign on the exact 6x6 fixed-B2 parent (sign_q0r): (1) reproduce full-cut Q for saved cuts + controls
(g = 1, off-diagonal omitted must fail); (2) train one frozen sign class's small parameter subset once on the exact-u cut objective vs the supervised
target, same data/cost, held-out roots; (3) exact Q (and FN solve if the margin warrants) for the hardened sign; (4) error of a deployable estimate of
g = u/a vs exact g, and the effective sample size it implies. Reads as in ASTRA_fnsign.md section 5 (mechanics pass; estimator passes only if its error
< descent margin). Scope: estimator information cost on a GOOD 6x6 parent; no verdict on 8x8 or on bad starts. Run dir sign_fni (worker).

T-FNI RESULT 2026-11-10 (CPU 2.9 core-h; Slurm 17875420; sign_fni/{RESULT.md,result.json}; key numbers checked by me in result.json):
 Step 1 PASS: cut bound Q reproduced to 8e-14 (lanczos +8.97e-8, hybrid -7.84e-9 /site); g = 1, diagonal-only, mixed-as-pure controls all fail (6-91%).
 Step 2 (deviation: no stored class fits this parent; 6-parameter head on the frozen 1-PP margin): FN-objective head Q -1.05e-11 /site (746x smaller than
 the hybrid cut), supervised head +9.18e-8 (worse); optimiser hit its 48-evaluation cap. Step 3: mechanics pass, dE_FN <= Q holds for every sign
 (hybrid dE -1.25e-8 vs Q -7.84e-9; random cut +3.1e-8); no false certified decrease. Step 4 FAIL (certificate level): the deployable g estimate
 (one Jacobi ratio, median error 0.65-1.8%) has Sum|dW| 6-10x the descent margin; certifying the hybrid margin needs ~1e9 independent roots.
 Reading: FN-energy training of a stored sign works in exact arithmetic but its walker estimator cannot certify the TINY margins of a good 6x6 parent
 (~1e-8/site). Scope: good parent only; from a bad start margins are ~1e-3, so the same estimator error may be affordable there (untested). Parked behind T-BAD.
## T-STRONG (lead's question 2026-11-11, PI yes; DESIGN ONLY, nothing runs before T-CAP8 and CONTROL C close)
Question: can ONE stored sign round started FROM a strong network's own sign end BELOW it? Base: rb8_retrain s306 (sha 45fa54e6, 'simple' projection,
full-projection VMC -0.49891 on 2 seeds). Bar: FN c = 0 p = 0 of the base with its own sign (Pfaffian angle runs it), same code path as T-BAD.
Mechanism (the term a sign round can lower): at fixed amplitude a, E_FN[a, s] changes by a sign change on a set F through the boundary bonds only
(ASTRA_node eq 3/5: dE = -sum_{dF} t_xy a_x a_y int (u_x/a_x + u_y/a_y)^2 dlambda). One Lanczos step flips x where 1 + alpha(E_L(x) - E) < 0, i.e. where the
guide's local energy is far above E because its node blocks bonds (large V(x)); those flips turn blocked bonds into kept ones where u is still large and
lower the sign-flip potential the walkers feel. The network's own sign has no such step built in; VMC optimised it for the variational energy, which can
move against E_FN (6x6: E_FN -5.27e-6 while E_VMC +2.04e-6). So the available gain is G_exact = E_FN[a, s_base] - E_FN[a, s_G], the exact one-step
sign at fixed amplitude. A stored round can only reach G_exact minus its storage loss L.
Why the gate (a) failures need not apply (and where they still might): gate (a) graded TRAINED REPLACEMENT signs on the label metric eps^2, and training moved
errors into high-amplitude decades (-2..-5) where the old sign was nearly right. Here: (i) storage is RESIDUAL, s = s_base x c(x) with c = flip indicator
trained on K[s_base]/s_base with a strong no-flip prior, so the base sign is kept exactly wherever c = +1 and copy errors can only be false or missed flips;
(ii) grading is the deployed FN energy, not eps^2. Where they still might apply: false flips in the bulk (P3: a stored sign differing in the bulk cost
+4.0(1.3)e-5 on |M1|) and the 64x6 class (held-out 10% in T-BAD, chance below d -11).
Size of G_exact (estimates, not measurements): 6x6 exact, sgn(psi_P) -> s_G on B_6: 1.06e-6 (A47); 8x8 first-step weight ~28x -> <= ~3e-5. Against:
A13 arm V (ViT sign) one Krylov step was a VMC null step at +-3e-6; T-NODE: the deep part (d <= -7) gives no node gain. So G_exact is likely 0.5-3e-5.
Prediction (angle lead): stored round below the base by > 2 sigma: 20% (lead 25%). Lower because T-BAD round 3 already stalls 4.5(1.0)e-5 above sgn(M1)
with gains shrinking x2, which suggests a storage loss of a few 1e-5 for this class near a strong sign, the same size as G_exact. Rises to ~30% if T-CAP8
shows the 64x10 net lowers e_3 beyond 2 sigma at fixed labels (storage loss reducible).
Kill test: g_S = E_FN[a, s_base] - E_FN[a, s_base c] not beyond 2 sigma(g_S) with sigma(g_S) <= 6e-6 -> KILL for this class at 8x8 (diagnose: false/missed
flip rates by decade; Astra). Stage 0 gate (cheap, before any FN): labels K[s_base] on a T-BAD-style sample at fixed |base| (flip fraction per decade);
residual CNN fit; if held-out FALSE flips in decades >= -5 exceed the true flip rate there, stop without FN (the stored round would add bulk errors).
Cost: stage 0 <= 3 A40-h (labels need |base| on two-hop sets; base is RBM+PP, cheaper than the CNN); stage 1 FN, two arms, sigma per arm ~4.2e-6:
~4.5x T-BAD's 350 blocks -> ~60 A40-h (net arm) + ~20 (base arm), i.e. ~80 A40-h or ~25 H100-h; theorie H200 from 11-22 or Paderborn cont preferred.

LEAD'S CONDITIONS (2026-11-12): stage 0 GO after T-CAP8 + CONTROL C close (no re-ask). Before FN: (1) resolution: grade g_S PAIRED with sigma <= 2.5e-6, or
state why not and the unpaired cost; (2) reuse the Pfaffian angle's B_0' FN p=0 arm on the same s306 base if the codes match; send launcher + GPU-h before
submission; R1 of the loop has priority on shared GPUs.
MY ANSWER on (1): common-random-number pairing in this GFMC code gives nothing: T-NODE measured block-energy correlations +0.039 / -0.016 / -0.015 after
burn, population hashes never re-align (ASTRA_node.md section 1), paired sigma 3.8e-6 vs unpaired 3.6e-6. Unpaired sigma(g) 2.5e-6 needs sigma per arm
1.8e-6 = ~26x T-BAD's 350 blocks: ~360 A40-h for the net arm alone: not reasonable. A real paired estimator (correlated sampling of the two guides on one
walk, validated against exact 6x6 = gate 2 of "NEXT QUESTION AT 8x8": <= 48 CPU core-h + 1-2 days of driver build) is the route; build and validate it
during stage 0, then FN. On (2): our generic path equals BareM1Sign bitwise (stage 0 control); the s306 amplitude loader and the Pfaffian angle's
launcher are compared at stage 0 before reusing their arm.

PAIRED FN ESTIMATOR (lead 2026-11-12: build first, SHARED tool under ansatz/code/ with README; validate vs exact 6x6 incl. a broken reweighting that
must miss; report weight distribution near flips at 6x6 and an 8x8 pilot; pointer to the lead when gate 2 passes; <= 48 CPU core-h + build).
Design asked of Astra first (cj-1470845f5b1a failed on quota; resubmitted cj-c9a7d4cfa462, astra/paired_fn/QUESTION.md -> ASTRA_paired.md); build by a worker to that spec.

T-STRONG STAGE 0 (lead GO 2026-11-12, start now; registered before any number; <= 3 A40-h; NO FN until the paired estimator passes its 6x6 gate at sigma <~ 3e-6):
 base s306 (rb8_retrain params_final sha 45fa54e6, 'simple' projection, 256 images; own sign sgn Re w psi), amplitude |s306|, code path = the Pfaffian angle's
 base_s306_p0 run (runs/j1j2/base_s306_p0/code; FN p=0 bar -0.4988780(27), Paderborn 4222088). Sample: T-BAD layout (tempered beta 1/2 of |s306|^2, 2560 chains x 4
 roots, 80/20 by chain, roots + all one-swap neighbours). Labels K[s_base](z) = s_base(z) sgn[1 + alpha(E_L(|s306| s_base; z) - E)], alpha and E the loop's
 sign-step constants for this base (from the base's own consts; state them). Report flip rate K != s_base per |s306|^2 decade.
 Residual mask: c(z) = K/s_base learned by the 64x6 CNN (BCE), deployed flip only where logit < -tau, tau chosen on the TRAIN split so that train false flips
 in decades >= -5 do not exceed train true flips there. Held-out gate: false-flip rate vs true-flip rate per decade; STOP (no FN ever for this design) if
 held-out false flips in decades >= -5 exceed the true flip rate there. Also report missed flips per decade and the fraction of true flips captured.
 Prediction (angle lead): flip rate above d -5 below 0.5% [70%]; gate passes [45%].
 SEALED PREDICTION (2026-11-13, before any stage-0 number; constants = headline_s306/inputs/consts_s306_p1.json sha 54add61c..., alpha -0.17605(337e-5),
 E -31.926142, read not recomputed). Basis: labels from a near-converged sign put flips in the tail: T-BAD K[n_2] vs n_2 (n_2 ~1e-4 above sgn(M1)): 0 at d >= -1, 0.2% at -3,
 2.5% at -5, 13.5% at -7, 31% at -9..-12; S_-7 on sgn(M1): s_G != s0 at 5.4% of deep roots, 24% of deep neighbours. s306 is a better sign than n_2 and than M1 (VMC
 1.6e-4 below M1), so per decade I predict flip rates of: <= 0.1% at d >= -3; 0.3-1.5% at -5; 3-10% at -7; 15-30% at -9..-11 (each band ~60%); overall ~2-6% of tempered
 states. Gate (held-out false flips in d >= -5 do not exceed true flips there): passes 45% (the 64x6 CNN had ~10% held-out disagreement on T-BAD labels; with
 flips ~1% at -5 the no-flip prior must hold false flips below ~1%). If the gate passes, G_exact stays 0.5-3e-5 and the stored round below the base by > 2 sigma 20%.
STAGE 0 (previously stopped 2026-11-12: no sign-step constants (alpha, E) for s306 exist (consts_s306.json has only w); lead: one constant set only, from the headline VMC job (headline_s306/scripts/vmc.sbatch, rerun by the Pfaffian angle on theorie A40, ~10 A40-h), installed at headline_s306/inputs/consts_s306_p1.json; the lead sends path + sha when its gate passes; stage 0 waits.
 Lead's follow-up to Astra (after cj-c9a7d4cfa462 lands): can the paired estimator grade a p=1 guide (Pfaffian headline B_k + p=1 vs B_0' + p=1)?
ASTRA ON THE PAIRED ESTIMATOR (cj-c9a7d4cfa462, /scratch/a/A.Otaifi/astra/paired_fn/ASTRA_paired.md, read): A-only path reweighting is INVALID for sign
 changes (B opens bonds absent from A's walk; exact counterexample). Recommended: one joint run of two COUPLED populations, each with its own configuration,
 rates, weights and multinomial resampling marginal: per bond b, both arms swap at min(r_A, r_B), A-only / B-only at the remainders; at block ends a maximal
 categorical coupling of the two parent laws by configuration. Cut formula Q_A is a derivative/bound, not the finite difference (FNI: Q -7.84e-9 vs
 Delta -1.25e-8); measuring both E_L on A's walk misses a first-order response term. Efficiency: sigma^2 x GPU-h = c_pair (S_A + S_B - 2 S_AB); reaching
 2.5e-6 at the old budget needs kappa_work <= 0.20 (rho >= 0.80 at equal cost); book NO speedup until a pilot measures rho. Staged validation:
 rows/finite propagators -> exact 6x6 calibration (>= 4 ensembles, sigma <= |Delta|/3) -> systematics (M, dtau, memory) -> broken versions miss
 (wrong ratio, omitted V_sf) -> 8x8 pilot (owner's OK). Astra 80% that this is the right estimator to test, LOW that it reaches 2.5e-6 at the old budget.
BUILD (takeover decision, lead GO): shared tool ansatz/code/paired_fn/ (README, Astra's interface section 5), validation stages 1-4 on CPU (<= 48 core-h),
 worker; 8x8 pilot only after I read stage 4.
PLAN ADOPTED (lead + PI, 2026-11-12): estimator build with an EARLY 8x8 RHO PROBE right after stage 1 (~0.25 A40-h; s306 vs s306 x random sparse flip mask at the
 expected density; A = B sanity arm must give rho = 1, a broken coupling must not): report separation time, recoupling rate, long-lag rho; STOP the build if
 rho < 0.5. Guesses (mine, recorded as guesses): rho mask 0.6-0.9 > size round 0.3-0.6 > p=1 < 0.3. If rho is low, sign tests make the effect bigger
 (cumulative 2-3 sign rounds, weaker start, 10x10) with a coarser bar stated as "cannot see below 1.2e-5"; no 360 A40-h budget. Parallel: R1-R3 unpaired
 (Pfaffian angle), stage 0 waits only for the s306 constants (A40 VMC job by the Pfaffian angle, 11-12 10:32; the lead sends the sha).
PAIRED ESTIMATOR STAGE 1 PASS 2026-11-12 (ansatz/code/paired_fn, committed; /scratch/a/A.Otaifi/ansatz_runs/paired_fn/stage1/stage1.json, VERDICT_STAGE1 PASS; worker's
 numbers): rows equal independent rows exactly; joint-generator marginals 4e-16; resampler marginals z <= 1.03; finite-T propagator matches on amplitude-only,
 sign-only and both pairs (|z| < 2.6); reweight_A raises SupportViolation on sign changes; broken versions miss at 10-437 sigma (inverse ratio, omitted V_sf,
 omitted changed walls, forced parent law, unchecked reweighting). 6x6: 95-97% of walker pairs still coupled after 30 blocks (bare S0->T0).
 8x8 RHO PROBE approved and submitted by the builder (launcher read by me: 30 min, 0.25 A40-h; A = B control 40 blocks first; s306 vs s306 x hash-random flip
 mask at density 1e-3 of configurations, i.e. uniform over the walker measure: HARSHER than T-STRONG's mask, which flips mostly deep configurations, so its rho
 is a conservative bound). Gate: stop the build if long-lag rho < 0.5.
PAIRED ESTIMATOR STAGE 2 + 8x8 PROBE 2026-11-12 (builder's numbers; probe Paderborn H100 4227108, paired_fn/probe8_20261112d/result.json; 6x6 job 17932399,
 stage2/analysis6.json; ~32 CPU core-h + 0.37 H100-h + 0.30 A40-h wasted on jit shapes):
 6x6 stage 2 PASS (coarse): 8 exact pairs x 4 ensembles all within 2 sigma (max |z| 1.34); micro-scale pairs resolved: first -5.68(34)e-6 vs exact -5.27e-6,
 refr2 +2.35(31)e-6 vs +2.39e-6, bareS0T0 +1.59(23)e-6 vs +1.30e-6; rho 0.60-0.998, kappa_work 0.003-0.6 (best for small differences).
 8x8 probe: A = B control exact (Delta == 0, zero exclusive hops). s306 vs s306 x hash-random mask pF = 1e-3: Delta = +7.0e-4/site (a LARGE perturbation,
 walker weight share in F 1e-3), separation time 32 tau, resampling recoupling alpha = matched fraction (0.335: NO net recoupling at 8x8), long-lag rho 0.25
 (binned 0.34(16)), kappa_work 0.65. REGISTERED GATE FIRED (rho < 0.5): stages 3-4 stopped.
 DIAGNOSIS (before any verdict, PI rule): the probe mask was harsher than T-STRONG's by design (uniform over the walker measure, 1e-3 weight share; Delta 7e-4
 is ~25-100x the expected T-STRONG gain). At 8x8 nothing re-pairs once arms separate, so rho is set by the separation time against the energy memory, and
 separation scales with the exclusive-edge rate ~ the walker weight touching F. A residual mask flips mostly deep configurations (walker weight ~1e-4 or less).
 Cheap variant (takeover decision): two more probes at pF = 1e-4 and 1e-5 (<= 0.5 H100-h each). Read: rho >= 0.5 at the density matching T-STRONG's
 stage-0 flip weight -> keep the tool for sign-only residual grades; else stop the build for 8x8 and use the fallback (cumulative effects, coarser bar).
 Prediction (angle lead): rho >= 0.8 at pF = 1e-5 [55%], >= 0.5 at 1e-4 [50%]. For amplitude/size rounds (B_k vs B_0') rho stays unmeasured at 8x8.
SEALED PREDICTION for the pF 1e-4 / 1e-5 probes (PI rule, projects/j1j2/CLAUDE.md point 1; written 2026-11-12 BEFORE either probe ran):
 Mechanism: at 8x8 separated arms never re-pair (alpha = matched fraction), so rho = mbar(T) x h(pF):
   mbar(T) = (tau_s/T)(1 - exp(-T/tau_s))   [run-averaged matched fraction],   tau_s(pF) = tau_s(1e-3) x (1e-3/pF)   [separation flux ~ walker weight on F ~ pF],
   h(pF) = 1/(1 + kappa_h x 146 pF)          [matched walkers with a flipped neighbour have different E_L; 146 = valid one-swap neighbours].
 Calibration on probe8_20261112d (pF 1e-3, T = 421 blocks x dtau 0.1 = 42.1 tau): measured mbar = alpha_mean 0.335 -> effective tau_s(1e-3) = 15 tau (the per-walker
 separation time is 32.3 tau; population branching roughly halves it); h = rho/mbar = 0.25/0.335 = 0.74 -> kappa_h = 2.4. Check: kappa_work = r(1 - rho) = 0.93 x 0.75 = 0.70
 vs measured 0.65. 6x6 consistency: rho -> 0.88-0.998 as the pair difference shrinks (1e-7, 1e-8 pairs), as the model says.
 Predictions at the same run length (42 tau):
   pF 1e-4: tau_s 150 tau, mbar 0.87, h 0.97 -> rho 0.84 (band 0.70-0.93); separation rate 3.1e-3/tau (+-x2).
   pF 1e-5: tau_s 1500 tau, mbar 0.99, h 0.997 -> rho 0.98 (band 0.93-1.0); separation rate 3.1e-4/tau (+-x2).
 Miss = the result: separation rate not proportional to pF within x2 names the flux term; rho(1e-4) < 0.6 with the rate as predicted names h (E_L differences at
 matched walkers) or genealogy.
 T-STRONG density: pF_eq = walker weight on flipped configurations. Proxy (s306's mask is unmeasured until stage 0): T-NODE S_-7 on |M1|: residence below d -7 1.1e-3
 x 5.4% root flips = 6e-5 (range 2e-5..2e-4). Production with chains of T_c = 50 tau from shared starts: pF_eq 6e-5 -> tau_s 250 tau, mbar 0.91, h 0.98 -> rho 0.89;
 pessimistic 2e-4 -> rho 0.68.
 Need: kappa_work = r(1 - rho), r = 0.93. sigma(diff) 2.5e-6 at the old 5.6e-6 budget needs kappa <= 0.20 -> rho >= 0.785. Any rho > 0 is cheaper than unpaired.
 So rho at the stage-0 density is predicted > 0.5 (0.68-0.89): the probes are worth their <= 1 H100-h.
 AMENDMENT (same day, before any probe number was seen: the builder had already submitted Paderborn 4227404 / 4227405 when the hold arrived; it reports
 them only after this seal). The probes run ~1100 blocks = 110 tau, not 42 tau; the SAME equations at T = 110 tau give: pF 1e-4: mbar 0.71, rho 0.68 (band 0.50-0.85);
 pF 1e-5: mbar 0.96, rho 0.96 (band 0.88-0.99). These 110-tau numbers are the ones to score. Placement note: the builder used Paderborn EXPRESS (<= 1 H100-h)
 against my takeover rule (no express; reserved for the lead's headline); reported to the lead.
T-STRONG STAGE 0 RESULT 2026-11-13 (A40 jobs 17950928-30 + labels 17951033/34/107; runs/j1j2/sign_strong/s0/r/{ctl1,ctl2}.json, fit/fit_8192.json; read and recomputed per
 decade by me): controls pass (s306 evaluator vs the Pfaffian angle's: dlnpsi 2e-13, 0 sign mismatches over 2656 neighbours, broken w differs 1241; labels vs direct 1.6e-10,
 0 mismatches; alpha = 0 -> no flips; wrong alpha changes 3.8-5.6%). Constants read from consts_s306_p1.json (sha 54add61c).
 Flip rate K[s306] != s306 on 1,455,822 tempered states: 11.4% overall; by |s306|^2 decade: 0 at d >= -2, 1.2e-5 at -3, 3.4e-4 at -4, 0.22% at -5, 0.94% at -6, 3.0% at -7,
 7.5% at -8, 15% at -9, 24% at -10, 33% at -11, 42-60% below -12. vs the sealed bands: d >= -3 hit; -5 0.22% (band 0.3-1.5%: miss low); -7 3.0% (band 3-10%: edge);
 -9..-11 15-33% (band 15-30%: hit); overall 11% (2-6%: MISS: the tempered sample puts most states in deep decades; my overall share used the wrong weight).
 Mask (64x6 CNN, BCE on c = K/s306, tau = 0 by the rule): registered GATE PASS (held-out false flips d >= -5: 1 vs 88 true), but VACUOUSLY: the mask captures
 0/79 true flips at -5, 0.3% at -6, 0.5% at -7, 1.1% at -8, 3.2% at -9, 7.1% at -10, 16% at -11, 33-100% only below -12 (where it also has 9-43% false flips).
 Held-out disagreement 10.0% vs no-flip 11.1%. MY ERROR: the gate checked false flips only, not capture; a mask that never flips passes it.
 Reading: the stored round would change the node only in the deepest decades, where T-NODE found no node gain even for EXACT flips (+8.0(4.1)e-6). The FN stage on this
 mask is not worth running. Diagnosis (equation): BCE with positives at 0.2-7% in d -5..-8 is minimised by "no flip" there (class imbalance; the loss gain from a correct
 rare flip is smaller than the loss of the false flips it brings). Cheapest variant (registered now, before any number): class-weighted BCE (weight on flips = 1/flip rate per
 decade, capped at 100), same class and data, tau chosen on train so that false flips <= true flips captured in d -8..-5. Reads: captured fraction >= 50% at d -7..-5 with
 false/captured <= 1 -> a usable mask, then decide FN (paired estimator permitting); captured < 20% -> the 64x6 class cannot store the strong-start sign step at 8x8 (record,
 Astra before verdict). Prediction: usable 35%. Cost ~1 A40-h.
 AMENDED (lead, 2026-11-13): first a THRESHOLD SWEEP of the existing net on held-out states (minutes; a class weight w only shifts the BCE-optimal logit by ~log w), per
 decade and in energy cost (cost(z) = |B0(z)| sum_y |H_zy| |B0(y)|, tempered-to-|B0|^2 reweighted bond weight). If no threshold reaches capture >= 50% at d -7..-5 with
 false <= captured (counts and cost), skip the weighted run: the limit is the features -> class question to Astra. Else seal the operating point, then run it.
THRESHOLD SWEEP RESULT 2026-11-13 (worker; sign_strong/s0w/{sweep.json,sweep_table.txt}; 41 thresholds on the stage-0 net's held-out logits): read (2): NO threshold works.
 First threshold with capture >= 50% at each of d -7/-6/-5 (t = 2.47): captured 0.65/0.55/0.56 (~710/200/44) vs false 6701/2985/980, i.e. 5-20x more false than captured;
 at t = 3.0 pooled d -8..-5: 3605 captured vs 34385 false, held-out disagreement 32% (no-flip 11%). Where false <= captured, capture < 1%. Energy-weighted (lower bound:
 only 3.6% of neighbours present in the table): false cost > captured cost at every threshold (t 3.0: 1.06 vs 0.154 over d -8..-5). The weighted BCE run is SKIPPED.
 Reading (kill of "imbalance" fired; diagnosis, not a verdict): the CNN's logit does not separate flip from no-flip states at mid decades, so the limit is the features/class.
 Equation: the label is sgn[1 + alpha(E_L^{s306}(z) - E)], a threshold on the base guide's local energy = sum over ~146 neighbours of H_zy psi(y)/psi(z) of a Pfaffian+RBM;
 a spin-input CNN must reproduce that whole sum near its threshold, and the near-threshold states are exactly the rare mid-decade flips. Not tested: a pass of a weighted net
 (the sweep tests only a logit shift); a regression target (the continuous v = 1 + alpha(E_L - E), Astra's pole-free u = P/D) instead of the hard sign; inputs from the base
 network itself. Next: Astra on the class question (QUESTION9) before any verdict.
ASTRA ON THE CLASS (cj-074111444526, /scratch/a/A.Otaifi/astra/sign_ideas/ASTRA_class8.md, read in full; audit_class8_symmetry.{py,json}):
 KEY FINDING: s306's 'simple' projection ({E, R_pi/2} x translations x flip; not a group) is NOT D4 invariant, so its labels are not either, but the CNN (s8_net.py) trains with
 random D4 images under the ORIGINAL label and deploys the D4-averaged logit: an enforced symmetry the teacher violates. Direct check: all 9 selected held-out flip orbits at
 d -7/-6/-5 carry both labels across their 8 D4 images (lower bound 19/96 errors on that enriched panel; e.g. a -7 flip with v = -17.9 whose 7 other orientations have v > 0);
 translation and spin inversion preserve labels to 1.8e-14; the wrong "all D4 labels equal" assumption fails on 9/12 orbits. Exact sorted-score replay: no per-decade threshold
 reaches 50% capture with FP <= TP (largest capture with FP <= TP: 0.09% / 0.27% / 0% at -7/-6/-5). Correction to my equation: flips are NOT all near-threshold (median v
 -0.43/-0.38/-0.28; only 16-25% have |v| < 0.1). T-NODE does not fix which s306 decades matter (exact cut formula; no per-decade bound).
 Ranking: base-feature head with bounded target u_rel > symmetry-correct spin CNN > bigger spin class > regression alone > T-JOINT as is. Recommended FIRST (diagnostic value):
 the same 64x6 CNN with translation + spin inversion only (no D4 augmentation or averaging), inner chain-separated validation for the threshold, screen per decade -7/-6/-5:
 capture >= 50% and FP/TP <= 1 (a pass needs a FRESH panel before any FN claim). ~0.75 A40-h.
 MY ADDITION (hypothesis): T-BAD used |M1| = rb8_prod, 'translations' projection, also NOT rotation-projected, with the same D4-enforcing CNN, so its "class-limited" fits and the
 round-3 slowdown may partly be this obstruction. Cheap test: the D4-orbit contradiction rate of the T-BAD round-3 labels (CPU, Astra's audit adapted) and a symmetry-correct
 refit of the round-3 labels vs n_3's held-out 0.0986.
REGISTERED (2026-11-13, before any number): (S1) s306 symmetry-correct refit: pass (capture >= 50% and FP/TP <= 1 at each of -7/-6/-5) 25%; improvement in capture at
 fixed FP/TP <= 1 by >= 5x 50%. (S2) T-BAD r3 labels: D4 orbit contradiction present (>= 1 of 9 sampled flip orbits) 70%; symmetry-correct refit lowers held-out
 disagreement by > 10% relative (below 0.089) 40%. Budget <= 2.5 A40-h on inter (not the cip slots reserved for R1').
 S0 RESULT (CPU, sign_sym/s0/s0_audit_tbad.json): T-BAD r3 labels (|M1| amplitude, n_2): 8 of 9 sampled flip orbits contradictory across D4 (8/12 overall; lower bound
 15/96 on the enriched panel); controls pass (identity 5.6e-12, translation/spin-flip preserve labels). Prediction (>= 1 of 9, 70%) held: T-BAD trained under the same obstruction.
 sym option verified (sym='d4' reproduces the old net bit for bit, incl. 40 training steps; 'tflip' differs on rotation by up to 0.91). S1/S2 fits: inter queue ~10 days, so
 placed on one cip a40-24gb slice, requeueable: S1 17954436, S2 17954437 (afterany), 4 h ceilings, setsid watchers; gate sign_sym/code/sym_gate.py (worker follows).
## S1/S2 RESULT 2026-11-13 (cip 17954436 / 17954437; sign_sym/s{1,2}/gate.txt and fit/fit_8192.json, read by me): KILL FIRED on the symmetry hypothesis, diagnosis below, Astra cj-a4957bc0913f pending
 S1 (s306, strong labels), symmetry-correct (tflip) vs D4: capture 0.036 / 0.011 / 0.000 at -7/-6/-5 with FP/TP 12.9 / 50.5 / none. Oracle capture at FP <= TP: tflip 0 / 0 / 0,
 D4 0.0009 / 0.0027 / 0. Registered: pass 25% -> NO; >= 5x capture at FP/TP <= 1, 50% -> NO (tflip is worse at the oracle threshold).
 S2 (T-BAD r3 labels): held-out disagreement tflip 0.1176 vs D4 (n_3) 0.0986 (flips 0.191 vs 0.157, keeps 0.087 vs 0.074); train_err 0.018 vs 0.093. Registered drop
 below 0.0887 (40%) -> NO; it ROSE 19%. Held-out curves (20 checkpoints): tflip minimum 0.111 (step 36870) is above every D4 checkpoint (max 0.107), so early stopping does not rescue it.
 Diagnosis (equation): held_err = eps_approx + eps_est. Removing D4 cuts the fit floor 5x (train 0.093 -> 0.018) but raises eps_est by more at every step; D4 augmentation is worth
 ~8x data, more than the label contradictions it injects. The binding term at 1.2M states is estimation, not the symmetry obstruction. The obstruction is real (S0: 8/9 orbits
 contradictory) but not what limits the store. Untried cheapest variants (not run, await Astra): D4-equivariant backbone + small non-D4 head; augmentation by any label-preserving
 subgroup; more labels. Verdict on "the D4 obstruction causes the mask failure / T-BAD slowdown": refuted at this data size, pending Astra's break attempt.
## ASTRA on S1/S2 (cj-a4957bc0913f, /scratch/a/A.Otaifi/astra/sign_sym/ASTRA_sym.md, read) 2026-11-13: my diagnosis CORRECTED
 Wrong in my S1/S2 line: "D4 augmentation is worth ~8x data". Training draws ONE transformed image per sampled state in both arms (s8_net_sym.py:146); the arms differ in
 regularisation, objective and eval averaging (2 vs 16 images) together. train_err uses only the first 50k training states (r1_fit_sym.py:77), so 0.018 can be memorisation.
 S2 "on_flips" means y<0 vs Marshall, not Lanczos flips (y != n_rel). Every nonidentity D4 element has a label counterexample: no label-preserving point subgroup exists.
 What stands: the same-budget drop-in tflip remedy is closed (Astra ~95%); H (D4 obstruction contributes) is NOT closed. Astra's ranked tests, predictions on S2 error:
 (1) f_D + lambda (f_T - P f_T), one scalar, 0.1-0.3 GPU-h, predicts 0.098; (2) frozen D4 backbone + ridge head on (h - P h), 0.2-1 GPU-h, 0.097; (3) tflip wd 1e-2, 1-3 GPU-h, 0.108.
 None predicted to pass S1. REGISTERED before running (1) (my number): lambda* > 0 AND test error <= 0.0937 (5% below n_3) 20%; lambda* ~ 0 or gain < 2% 65%.
 Run (1) on CPU (no cip slot), validation chains pick lambda, separate test chains score it.
## S3 RESULT (Astra test 1, lambda blend) 2026-11-13 (CPU ws1 1.5 core-h; sign_sym/s3/{result.json,logits.npz,control.json}; test numbers recomputed by me from logits.npz)
 g = f_D + lambda (f_T - P f_T); lambda picked on validation chains ((origin//5) even, 147k states), scored on test chains (odd, 147k). lambda* = 0.1 (val 0.09815 -> 0.09736).
 TEST: 0.09909 -> 0.09890, delta -0.00018 (95% chain bootstrap [-0.00098, +0.00063]) = 0.2%, zero within errors. f_T alone 0.1196. By decade -7/-6/-5: 0.1083->0.1078, 0.0531->0.0534, 0.0200->0.0202.
 Controls: P f_T D4-invariant to 1.5e-5 (f_T itself moves by up to 28 under rotation); rms(f_T - P f_T) = 4.9 vs rms f_T 37.7.
 Registered: pass (lambda*>0 and test <= 0.0937) 20% -> NO; "gain < 2%" 65% -> HELD. Astra predicted 0.098 (measured 0.0989).
 READ: the symmetry-breaking part the tflip net learned carries no information that generalises: <= 0.1% absolute on held-out (bootstrap upper edge). The D4 obstruction is real on
 labels (S0) but measured irrelevant to the store's held-out error at this data size. Closing the symmetry branch for the stored sign; Astra (2) (frozen backbone + ridge head on
 orientation features, 0.2-1 GPU-h, predicted 0.097) goes to Queue, not run: even its predicted best (1.6%) cannot move an FN energy we can resolve.
## RHO PROBE RESULT 2026-11-13 (cip a40-24gb 17953667 pF 1e-5, 17953668 pF 1e-4; paired_fn/probe8_pF1e-{5,4}/{result.json,E_A.npy,E_B.npy}; rho recomputed by me,
 paired_fn/rho_probe_lead_read.json; worker's numbers agree). Run length 600 blocks = 60 tau (not 110: 28-30 s/block measured). Control A=B: max|delta| 0 over 40 blocks, both.
 | pF | rho long-run | halves | rho binned 16 / 32 | sep rate /tau | alpha | delta/site | sigma/site | A40-h |
 | 1e-5 | 0.978 | 0.984 / 0.969 | 0.977(11) / 0.983(9) | 3.31e-4 | 0.991 | 8.3e-6 | 1.4e-6 | 4.8 |
 | 1e-4 | 0.741 | 0.729 / 0.807 | 0.787(123) / 0.792(56) | 3.02e-3 | 0.918 | 7.11e-5 | 4.1e-6 | 2.9 |
 Sealed model evaluated at the measured T = 60 tau (same equations, read off the seal): rho 0.977 / 0.796, sep rate 3.1e-4 / 3.1e-3. HELD: separation flux proportional to pF
 within 7%; rho(1e-5) exact to 0.001; rho(1e-4) 0.74 long-run vs 0.80 (binned 0.79), inside the 0.50-0.85 band. Gate (stop if rho < 0.5 at T-STRONG's density, proxy 6e-5,
 pessimistic 2e-4): PASSES at <= 1e-4; at 2e-4 the model gives ~0.6 at 60 tau, so production chains stay short (T_c ~50 tau from shared starts).
 Not measured: kappa_work (standalone arms got 1 block: 200 s sa_sec spent on burn). Rough cost ratio from s/block: paired 14.6-24.7 vs standalone ~10.8 per arm.
 Single run per pF (no second chain): rho is a design number, not a physics result. The estimator is ready; the limit for T-STRONG is the mask, not the grader.
## Queue (not run; PI sets priority)
- Astra (2) on S1/S2: frozen D4 backbone + ridge head on (h - P h); 0.2-1 A40-h; predicted S2 0.097; parked after S3 (ASTRA_sym.md).
- WATCH (PI 2026-11-11, DISCUSSION P14/P15): keep the global Lanczos sign step up to 14x14 (dilution measured only beyond ~1e3 sites for good guides,
  TRIED_IDEAS D4). No patch/local rule (PI: sign is non-local; local rule lost at 8x8, D3; AR2, A44). Above ~16x16 revisit with more projection (e^{-tau H}), not patches.
- Evidence for T-JOINT (Pfaffian angle OBSERVATION 2026-11-05, PLAN_pfaffian.md; same-x check sg_check.py running): on the 8x8 pool the heavy-x tail
  (f_J(x) < -0.5) is 8 / 35 / 205 of 2e6 draws at decades -7/-8/-9 under the net's own sign sgn(M1), vs 3-10% of x under s_G. Mechanism: B's own
  nodes leave kept bonds around every x (SK stays large); s_G's nodes cut through regions where |B| has no node and strand x with few kept bonds,
  exactly the costly unblocking regime (T-BOND). A sign whose node follows the amplitude avoids it by construction.
- T-JOINT (PI: ask Astra, do not run; question 6 in astra/sign_eps2/QUESTION.md) (lead's design 2026-11-05, on the PI's question): one complex two-PP net storing s_G x |T_5| at 6x6 exact (refit from theta_4; modulus
  loss as R5 + bond phase loss with the T-BOND weight); grade exact FN with its own sign and walls vs separate B_5 + S_t (R5 aug 3.97e-6).
  ~1.5 H100-h + CPU. Untried (a joint REAL net is ruled out: own node fought the imposed sign, q 0.424, P1; complex node-free copy halved the tax).
  Lead's prior joint <= separate 35%; mine 40%.

## Dead ends
- S_-7 as a c = 0 NODE on |M1|: +8.0(4.1)e-6/site vs sgn(M1), kill fired (T-NODE RESULT, sign_node/prod, 4187008). Label use PARKED on cost (15.5k core-h relabel, sign_relabel_pilot; A49).
- Trained stored 8x8 sign (BCE / IW / PP-full / keep-old gates / soft-target Huber): fresh eps^2 0.69-0.70 vs sgn(M1) 0.40 (T-SOFT2, A48); induced
  kept-bond-sum change outweighs the gain (ASTRA_soft2.md). Practical stop for this recipe, not an impossibility theorem.
- Confidence-gated stored+exact hybrid for every round: C3/C2 4.25 (T-ROUND3), stored confident signs carry no usable information (T-GATE).
- Two-net disagreement gate (I1): 8x8 nets share their errors (13.3% wrong given agreement; T-CERT V1).
- T-BOND per-bond surrogate loss: rejected before running (eps^2 is a Laplacian form; Gate S false positive; ASTRA_eps2.md).
- Local shallow CNN sign: 3x3-patch correction moves w_T -0.7% (A44). Hybrid XL node + PP walls: 0.998e-6 (A45). Coverage (beta mix): A46.

## CHECK of the lead's storage-side claims 1-4 (2026-11-17 ~09:30, theorist mode, on paper; one table identity checked)
Notation (STORAGE_PROBLEM 'Loop notation'): psi = S A, K = sum_kept |H_xz| A(z), Vs = sum_viol |H_xy| A(y), D = H_xx, alpha < 0, E' := E_REF + 1/|alpha|
(= -26.21 at alpha -0.1754). Bond x-y with H_xy > 0 is violating iff S(y) = S(x).
- [exact] Lanczos label in K, Vs: psi'(x) = (1 + alpha(D - E_REF)) S A + alpha S (Vs - K) = alpha S [ (D - E') A(x) - (K - Vs) ].
  So the full label flips x  <=>  (D - E') A(x) > K - Vs  <=>  EL(x) > E'. D - E' >= 12.2 > 0 on 8x8.
- Claim 1 [exact, CONFIRMED]: sgn Q = S(x) sgn(K - Vs); C-free flips x <=> Vs > K.
  Claim 1, second half [CORRECTED]: the full label DOES flip the Vs > K rows (both terms carry -S there). It flips them plus the rows with
  0 < K - Vs < (D - E') A(x): rows whose stored amplitude exceeds the local value (K - Vs)/(D - E'). Hence C-free flips are a strict subset of full flips.
  Table check (table_r3_cf.npz, y_orig vs y vs nrel): cf flips 38,959, all inside the 181,330 full flips; full-not-cf 142,371. 0 exceptions.
  Reading: the full rule turns an amplitude error (A too large for its neighbours' net support) into a sign flip, by stepping the amplitude through zero.
  C-free flips only where no amplitude can satisfy the local equation (K < Vs). Neither rule flips anything at the FN fixed point:
  there K - Vs = (D - E) A > (D - E') A, because E' > E.
- Claim 2 [exact at the fixed point, CONFIRMED with Astra's caveat]: from (D + Vs_T/A_T - E) phi = K[phi], with guide = phi: (D - E) phi = K - Vs.
  D - E >= 17.9 > 0, so K >= Vs everywhere (equality only where phi = 0). Consequence: the FN fixed point is a fixed point of the C-free rule.
- Claim 3 [exact for phi = 0; reconnection CONDITIONAL]: K = 0 gives (D + V - E) phi = 0, so phi = 0. C-free flips x (Vs > 0 = K).
  After the flip, x's violating neighbours become kept only if they did not flip in the same round. Two mutually violating isolated rows flip
  together and stay violating: a period-2 cycle under a simultaneous (Jacobi) update. A sequential or damped update breaks it. How often this occurs: not counted.
- Claim 4 [algebra CONFIRMED; numbers are Astra's (ASTRA_cancel.md row 2104918: K/Vs 0.711, Vs/(D b) 28.8), not re-derived]: flipping S(x) swaps K and Vs.
  f_J ~ ln(K/Vs) -> ln(Vs/K), so the swing is 2|ln(K/Vs)| + O(D b/Vs <= 0.036) <= 0.7.
  Addition [exact, own]: this is the ONE-ROUND target. With neighbours fixed, the guide-updated map is b -> K' b/(D b + Vs') (K' = Vs_old, Vs' = K_old).
  Its fixed point is b* = (K' - Vs')/D, which sits ln[(Vs/(D b))(1 - K/Vs)] = 0..3 e-folds above the present b at the 5 rows.
  It contracts at rate Vs'/K' = K/Vs (0.71-0.98) per round. Balanced rows therefore reach their new amplitude slowly: ~1/(1 - K/Vs) = 3-67 rounds per e-fold at c = 1.
  Before the flip (Vs > K), the same map sends b -> 0 geometrically at rate K/Vs. That is the claim-2 inconsistency seen as a dynamics.

## STEP 5: why the net copies about half the good flips (PI 11-17: on paper, existing data only, Astra at a checkpoint). REGISTERED before any binning.
Label = C-free (the rule I recommend). Balance variable t(x) = ln(Vs/K) = ln[(Sx + E2)/(Sx - E2)], where E2 = EL2 - D = (Vs - K)/A and Sx = (Vs + K)/A
(Astra prepared.npz). The label flips iff t > 0. The single-flip energy gain is g(x) = 4 P(x) (Vs - K)/A, with P(x) = A^2/sum A^2.
- H1 [conj, 50%]: the net knows the balance only up to a noise of width sigma (it never sees A). The posterior P(flip | t + eps) crosses 1/2 at t* > 0
  because flips are rare (pi ~ 3-7% in -9..-5).
  Prediction: copy rises monotonically in t, below 0.3 for 0 < t < 0.1 and at least 0.8 for t > 1. One sigma, fitted to the band's count copy,
  predicts the band's keep error within a factor 2. Consequence: copy weighted by the gain g is well above the count copy, so the missed flips are low-gain.
  Killed if copy is flat in t (spread < 0.15 between t < 0.1 and t > 1), or if the fitted sigma misses the keep error by more than 2x.
- H2 [conj, 30%]: inheritance from the warm start. At fixed t, copy falls with n_2's |logit|. Killed if, inside each t bin, copy differs by < 0.1
  between the lower and upper halves of |l_2|.
- H3 [20%]: neither of these; candidates are D4 identification (the net is D4-invariant, the amplitude only translation-invariant; ASTRA_copy.md) and support gaps.
Data: table_r3_cf.npz, astra/sign_copy/prepared.npz (hs = the 60k panel), evalcache CF = 5dcca951..., n_3 = 5b8b6dc4...; band -9..-5.
STEP 5 RESULT (2026-11-17 ~17:30; CPU, existing files only, scripts and JSON in runs/j1j2/sign_bad/step5/; panel = the 60k held-out rows, band -9..-5, 1113 C-free flips)
- [measured] Every C-free flip is a near-tie: t = ln(Vs/K) has quantiles 0.019 / 0.049 / 0.115 / 0.197 / 0.309 (q10..q90), max < 1, so the registered
  "t > 1" bin is empty (a registration flaw: I did not know the range). Flip rate by Sx quartile: 0.9%, 0.9%, 2.0%, 8.2%. Median Sx: flips 107, keeps 56.
- [measured] Copy rises with t (CF net: 0.26 / 0.31 / 0.47 / 0.60 / 0.66 in bins 0-.05 / .05-.1 / .1-.2 / .2-.4 / .4-1; n_3: 0.39 / 0.42 / 0.54 / 0.70 / 0.80).
- H1 verdict: NOT KILLED for CF, PARTIAL for n_3.
  - One noise width sigma = 0.21 in t (fitted to the count copy 0.42) gives t* = 0.19.
  - It predicts the keep error at 0.53% (measured 0.91%, 1.7x) and the curve below t = 0.4 within 0.05. It over-predicts the 0.4-1 bin (0.92 vs 0.66, n = 50).
  - n_3: sigma 0.18; keep error 0.56% predicted vs 1.68% measured (3x, fails), because n_3 trained on reversal labels.
- H2 verdict: NOT KILLED (warm-start inheritance is real).
  - At fixed t, the CF net copies 0.36 / 0.45 / 0.58 / 0.73 when n_2 was unsure (|l_2| below the bin median), against 0.15 / 0.17 / 0.35 / 0.47 when n_2 was sure.
  - Logistic fit of copy per SD: t +0.38(7), |l_2| -0.99(11). For n_3 the effect is weaker: |l_2| -0.39(8).
- [exact] First-order energy of a sign change on a set F: dE_1 = -4 sum_{x in F} P(x) Sx(x) tanh(t(x)/2), using (Vs - K)/(Vs + K) = tanh(t/2).
  A row's gain or cost is linear in t near the tie, so the count copy is the wrong measure.
  Realised share of the available first-order gain, in-band, I_d-weighted, chain-bootstrap errors over 512 chains:

  | | CF | n_3 |
  |---|---|---|
  | realised share, measured | 0.24(8) | 0.09(9) |
  | H1 prediction (sigma above, not refitted) | 0.25 | 0.38 |
  | wrongly flipped keeps cost, share of the gain | 0.38 | 0.61 |

  The CF measurement agrees with H1 at 0.1 sigma; n_3 misses it by 3.2 sigma.
  The costly wrong keeps are themselves near-ties: 95% of the CF cost has t in (-0.5, 0).
- [exact + measured] Local FN balance. At the fixed point (D - E)A = K - Vs gives tanh(t_FP/2) = -(D - E)/Sx.
  - Keeps (n = 35,992) sit on it: median t -0.953 vs t_FP -0.987; dt = t - t_FP has IQR [-0.045, 0.074]; corr(t, t_FP) = 0.81.
  - Flips are outliers: dt median 0.61 (q10 0.19, q90 1.35).
  - Flip rate rises as |t_FP| shrinks: 0.8% at t_FP in (-1.5, -1), 12.9% in (-0.2, 0).
  - Reading: the stored state is locally near FN almost everywhere. A row flips where its local inconsistency dt exceeds |t_FP| ~ 2(D - E)/Sx, i.e. at near-node rows (large Sx).
  - After the flip t -> -t, again a near-tie, so the gain per flip is small by construction.
- Re-thresholding the cached CF logits, with the bias chosen on even chains and scored on odd chains, raises the realised share by +0.16(8) (1.9 sigma, not established).
  Under H1 the best threshold gives only 0.26: if real, the gain is extra to H1.
- Reading [own]: three terms limit the copy.
  - (a) The net resolves the neighbour balance only to sigma ~ 0.2 in log, while every flip is a near-tie with median 0.12.
  - (b) The warm start's confidence suppresses flips.
  - (c) The near-tie errors on keeps cost about as much energy as the near-tie flips gain.
  The first-order realised share, 0.24(8), is the number to move; the count copy is not.
- Open, on paper (no runs):
  - (1) What sets sigma: the sign net must know the neighbours' relative amplitudes to ~20% at near-node rows, which it never sees.
    [conj, 40%] Compute the sign at near-tie rows from the amplitude instead of storing it (the records' "store the smooth part, compute the near-node part");
    cost one extra neighbour level per evaluation, not yet derived.
  - (2) C-free attributes all of a row's inconsistency dt to the sign at x. The same dt could be removed by changing the neighbours' amplitudes; which one the FN equation prefers is not derived.
  - (3) dE_1 ignores flips of neighbouring rows in the same round (cross terms).
- [own, links step 5 to the lead's MONOTONE DESCENT (STORAGE_PROBLEM 'LOOP FIXED POINTS' (3))] The descent's sign link E_var[S_{k+2}A] <= E_var[S_{k+1}A]
  assumes the net stores the C-free flips exactly. With an imperfect copy, the link holds to first order (no flipped neighbours) iff the realised share > 0.
  CF's 0.24(8) is 3.0 sigma above 0; n_3's 0.09(9) is consistent with 0. So with a sign net like n_3 the descent chain is not guaranteed, and the realised
  share is the quantity the joint loop's sign link must keep positive. Not covered: cross terms from flipped neighbours (my open item 3, the lead's (2)).
ASTRA REVIEW of step 5 (cj-ecaccd367a13, /scratch/a/A.Otaifi/astra/step5_review/ASTRA_step5.md, review.py, analysis.json). My adjudication:
- (1) accepted: t = ln(Vs/K) and Sx are exact (bond recompute 9e-13; C-free flip <=> E2 > 0, 0 mismatches on 1,468,952 rows).
  STANDS: every flip is a near-tie; copy rises with t.
- (2) accepted, MY ERROR: the realised-share weights were wrong twice.
  - Pool rows are roots drawn with q proportional to A plus all their one-swap neighbours, so the density is rho ~ A(1 + sum absr), not uniform in a decade.
  - I_d weights the OLD-label flipped bond weight.
  - Corrected first-order shares: CF 0.30, n_3 0.085 (no error bar; the panel has only 4 roots per chain, quotable.py says NOT QUOTABLE).
  - Cross terms between flips in the same round can be large: a three-state control gives linear term 8.27 against an exact change of 1.87.
  - The 0.24(8) / 0.09(9) numbers and their "3 sigma above 0" are WITHDRAWN.
- (3) accepted, WITHDRAWN: "keeps sit on the local FN balance".
  - Sx[tanh(t/2) - tanh(t_FP/2)] = EL2 - E_REF is an identity. The comparison only restates the local-energy residual, with E_REF taken from VMC/Lanczos constants.
  - "flip iff dt > |t_FP|" is exactly t > 0, a tautology.
- (4) accepted: H1 is a calibration, not an explanation.
  - On odd chains, with sigma fitted on even chains, the tail is predicted at 0.92 and measured at 0.57.
  - With corrected weights the realised share is predicted at 0.44 and measured at 0.30. Keep error is off by 1.7x (CF) and 3x (n_3).
  - H1 verdict -> KILLED as the mechanism. It only describes the near-tie part of the copy curve.
- (5) accepted: n_3 was COLD-started, CF was warm-started from n_2.
  - The |l_2| association survives adjustment for decade and log Sx: CF -1.23, n_3 -0.53 per SD.
  - Since it appears in a cold-started net too, warm-start inertia is NOT identified. Representability, or shared label structure, could produce the same association.
  - H2 -> "association measured, mechanism not identified".
- (6) accepted: the bias-shift gain is WITHDRAWN. Re-selected with the corrected objective, CF's gain is -0.015.
- What step 5 now establishes:
  - C-free flips are near-ties (median t 0.115).
  - Copy rises with t, and falls with the old net's confidence at fixed t and decade.
  - The first-order shares are positive (0.30 / 0.085, unquoted).
  - What limits the copy is NOT yet a mechanism. Next on paper: a mechanism that predicts the copy at fixed t from the old net's margin, for a cold start.
- The link to the monotone descent above is CORRECTED: CF 0.30 is positive but has no error bar, and cross terms are not small in general. Whether the sign link of the descent holds with this copy is OPEN.

## TAKEOVER 2026-11-17 ~18:55 (PI away): ruling and terms
- PI's words: "theory mode rung 1 rung 2 (decision by overrule so you can decide) to get the copying to get better; paper first, then data checked locally is rung 2, then submit run only if possible; it really helps to think first not grind."
  My reading, recorded: the rung-3 'now test it' for the copy question is delegated to me while the PI is away, used only if rungs 1 and 2 both recommend the run and the kill line comes from rung 1.
- Question held: why the copy of good C-free flips stalls at ~0.4-0.5, and why at fixed balance t it falls with the old net's confidence, also for the cold-started n_3.
- Ceiling (my default): rung 3 at most one run at a time, 6 A40-h total, run by a worker. Not alone: deletions, cancelling others' jobs, the paper, messages beyond the lead.
- Each rung: derivation -> Astra review -> rung-2 number written before computing -> account.

## STEP 6 (takeover, rung 1 -> rung 2): what the old net's confidence measures. Written and REGISTERED before any number.
Notation: sigma(x) = old sign relative to Marshall (= nrel; R.marshall_pm(keys)*nrel = S). All bonds H_xz = +JB/2 > 0. absr_xz = A(z)/A(x).
J1 exchange: M_x M_z = -1; J2 exchange: M_x M_z = +1. Weights w_xz = HW_b absr_xz times (+1 for J1, -1 for J2).
- [exact] In the Marshall frame the C-free label is a zero-temperature majority update of sigma on the configuration graph:
  sigma'(x) = sgn( sum_z w_xz sigma(z) ), ferro on J1 links and antiferro on J2 links, weighted by neighbour amplitude.
  Proof: bond xz is kept iff S_x S_z = -1 (all H > 0) iff w_xz sigma_x sigma_z > 0. Hence sigma_x sum_z w sigma_z = (K - Vs)/A = -E2,
  and C-free flips iff E2 > 0.
- [exact] Split by which neighbours are already anti-Marshall:
  sum_z w_xz sigma(z) = Wt(x) - 2 Wm(x).
  - Wt = sum_z w_xz is the Marshall-pure balance: J1 minus J2 neighbour amplitude. It depends on the amplitude only.
  - Wm = sum over z with sigma(z) = -1 of w_xz is the defect term.
  - Every row's Wt comes from absr (r1/data chunks). Then Wm = (Wt + sigma(x) E2)/2 for every row, with no network.
- Two kinds of flip:
  - (A) nucleation: sgn Wt already equals the new sign, so the pure J1/J2 balance alone demands it.
  - (B) defect-driven: sgn Wt = old sigma(x), so the flip happens only because neighbours are already anti-Marshall. These are domain walls moving one exchange.
- M6 [conj, 45%].
  - The net's logit is smooth over exchange moves, so a domain that grows by one exchange is a shift of the logit's level set. That is a small change, which a cold start also learns.
  - A nucleation is an island inside a uniform region, set by a near-tie of the J1/J2 sum. A smooth net cannot place it.
  - |l_2| measures distance from the old net's level set, i.e. from existing anti-Marshall domains. So confident means nucleation-type, which means missed.
  - This needs no warm start, consistent with n_3.
  - Alternative [30%]: the reverse. Nucleation is an amplitude-only function and better learned, while walls need the old net's domain positions.
  - [25%]: no difference.
- Rung-2 predictions (panel hs, band -9..-5, C-free flips; CF and n_3 cached logits):
  - P6a: median |l_2| of (A) >= 1.5 x that of (B).
  - P6b: at matched t (step-5 bins, count-weighted), copy(B) - copy(A) >= +0.15 for both CF and n_3.
  - P6c: adding the class indicator and d = 2 Wm / Sx to the step-5 logistic model (t, |l_2|, decade, log Sx) shrinks |l_2|'s coefficient by >= 50% (CF from -1.23, n_3 from -0.53).
  - Kill M6: P6b < +0.05 or reversed, or P6c shrinks |l_2| by < 25%.
  - Control: the identity Wt - 2 Wm = -sigma E2 must hold to 1e-9 on the roots, with Wm recomputed from table neighbours. A broken Wt (J2 sign not flipped) must fail it.
STEP 6 RESULT (2026-11-17 ~19:15; CPU, existing files; runs/j1j2/sign_bad/step6/{step6.py,step6.json,step6.log})
- Controls pass.
  - The identity Wt - 2 Wm = -sigma E2 holds on the roots to 1.3e-13; the broken version (J2 not sign-flipped) gives 828.
  - Marshall convention: J1 exchange flips the Marshall sign on 100% of bonds, J2 keeps it on 100%.
- [measured, new; CORRECTED 19:25 from Astra's partial cj-cbcdba6ca909 analysis.json: 'every' was my overreach from quantiles; 5 of 1113 panel flips and 51 of 37,105 panel band rows have Wt < 0] The Marshall-pure balance Wt/Sx is positive on 99.5% of flips.
  - Flips: q10..q90 0.11..0.34. Keeps: 0.19..0.55.
  - The amplitude alone favours Marshall everywhere, so no nucleation flip exists.
  - Every anti-Marshall sign is held up by anti-Marshall neighbours: d = 2Wm/Sx is bimodal for keeps (median 0.03, q75 0.51).
  - My class split therefore reduced to flip DIRECTION:
    - A (341 of 342) = restoring flips, -1 -> +1: an anti-Marshall row whose anti-Marshall neighbours are too few.
    - B (767 of 771) = new violations, +1 -> -1: an anti-Marshall domain grows.
- [measured] Copy by direction at matched t:
  - CF: restoring 0.29, growing 0.48, matched difference +0.19.
  - n_3: 0.30 vs 0.62, +0.32.
  - In every t bin, growth is copied better.
- M6: KILLED as the explanation of the confidence effect.
  - P6a reversed: median |l_2| is restoring 0.17, growing 0.24.
  - P6c: adding the class and d makes the |l_2| coefficient LARGER, not smaller: CF -1.23 -> -1.38, n_3 -0.53 -> -0.69.
  - Diagnosis: the registration assumed Wt changes sign in the band (nucleation exists); it does not. I did not check that premise before registering.
  - The decomposition is exact and stands. The confidence effect is not "distance from an existing domain"; it holds within each direction.
- What stands:
  - (i) The C-free step is a zero-temperature majority update with J1-ferro and J2-antiferro links in the Marshall frame.
  - (ii) In -9..-5 Marshall violations are sustained by neighbouring violations (domains); the amplitude's own J1/J2 balance favours Marshall on 99.5% of flips (5 of 1113 exceptions).
  - (iii) The net copies domain growth at about 2x the rate it copies domain shrinkage.
  - (iv) The confidence effect is open.

## STEP 7 (takeover, rung 1, 2026-11-17 ~22:50): depth-1 confidence-gated C-free sign, cost on paper
Rule: S_k(z) = sgn l_k(z) if |l_k(z)| >= theta, else sgn sum_u w_zu sgn l_{k-1}(u) (exact C-free step from the STORED previous net, no recursion).
- Cost [exact given p]: per local energy at x, each gated neighbour z needs A and l_{k-1} at its ~128 neighbours, so C/C0 = 1 + 128 p_req
  (no cache; the gate itself is free, the logit is already computed). It differs from T-ROUND3's hybrid, whose excess was recursive
  hard-descendant expansion in decades -8..-6; depth 1 removes that term by construction. Price: errors of net_{k-1} at u stay (one-round lag).
- p(|l_CF| < 1) per Born decade (held-out 60k rows, evalcache 5dcca951; MREF = T-ROUND3's MED_used) [measured]:
  <=-9: 0.10-0.18 | -8: 0.072 | -7: 0.042 | -6: 0.021 | -5: 0.010 | -4: 0.0018 | -3: 0.0010 | >=-2: <=0.0004. Band -9..-5: 1571/37105 = 0.042 (= Astra's).
- Request-weighted with T-ROUND3's proxy masses (deep 0.0017, mid 0.032, bulk 0.967): p_req in [0.0028, 0.0126] (bulk at decade >=-4 vs all at -5)
  -> C/C0 in [1.36, 2.6] at theta = 1. Passes the <= 3 bar [cond: proxy request stream, CF in place of a round-k net, 128 = max fan-out].
- Energy [open]: Astra's oracle share 0.83 at theta = 1 (code read: first-order, band rows only, exact sign on gated rows, net elsewhere) is NOT an
  energy change. Two reasons it may not transfer: cross terms between adjacent flips (three-state control 8.27 linear vs 1.87 exact) and G(-5)
  (exact one-step sign at deep decades cost +6.4(3.5)e-6/site). C-free differs from G(-5)'s rule: with psi_FN ~ A it flips x iff its violated-bond
  weight exceeds its satisfied one (t > 0), i.e. it is the single-site FN-optimal sign given its neighbours [cond: psi_FN ~ A]; G(-5) used the variational
  one-step criterion. The exact set change at fixed A sums over boundary bonds of the flipped set only, so it is computable on existing tables.
  Delegated to Astra (cj-2a649470cd33, part D); not run here.
- Decision rule for rung 3 (written before Astra's answer): a run is earned only if the exact boundary-bond energy change of gating at theta = 1 is
  negative and >= 50% of its first-order value on the panel. Then: one FN-GFMC pair (CF alone vs gated, fixed amplitude), <= 6 A40-h, kill = gated
  energy not below CF alone by > 2 sigma.

STEP 7 CORRECTION + RUNG 2 (2026-11-17 ~23:05; Astra cj-2a649470cd33 = /scratch/a/A.Otaifi/astra/step6_review/ASTRA_step6.md, read; runs/j1j2/sign_bad/step7/fo_gate.{py,json})
- My cost line above was WRONG: it weighted requests by T-ROUND3's importance proxy (MBAR x R_B), but cost counts EVERY neighbour evaluation.
  Requests are deep whatever the walker: median request decade -6 for roots at decades -12..+1; p(|l_CF|<1) among a root's neighbours 0.031-0.068
  for every root decade. Reweighted from beta = 0.5 roots to beta = 1: p_req = 0.040 (16-84%: 0.035-0.046; ESS 2084 rows) [measured].
  With mean fan-out 142 (Astra): C/C0 ~ 6.7-6.9 at theta = 1. Astra's finding 16 stands; mine is withdrawn.
- First-order per-site gain over CF (fo_estimate.py estimator, decade weights w_d, bootstrap over origin chains; reproduces CF vs n_2 -9.56e-5;
  broken control = gate with inverted exact sign costs +1.57e-4 / +1.18e-4) [measured, first-order single-flip, VMC]:
  | arm | flat | |B|^2 | p_req | C/C0 (d = 142) |
  | gate 0.25 | -3.3(0.9)e-5 | -2.4(0.5)e-5 | 0.012 | 2.7 |
  | gate 0.5 | -4.9(1.0)e-5 | -3.8(0.7)e-5 | 0.021 | 3.9 |
  | gate 1.0 | -8.0(1.3)e-5 | -6.1(0.9)e-5 | 0.040 | 6.7 |
  | exact C-free everywhere (ceiling) | -1.14(17)e-4 | -8.9(1.2)e-5 | 1 | ~143 |
  No threshold passes both the cost bar (<= 3) and the gain bar (>= 4e-5/site): the cost-gain frontier crosses 3x at ~-3e-5. Astra's finite-panel
  exact VMC cross terms are 0.2% of the linear term, so first order is adequate for VMC here; FN vs VMC is not bounded (Astra finding 19, counterexample).
- VERDICT: depth-1 confidence gate CLOSED for the loop (fails the joint cost/gain screen at every theta; evidence above). Per-bond gating by A_z/A_x
  rejected on paper: the sign of z would depend on which walker asks, so psi_T is not single-valued.
- Stake of the copy problem per round [measured, first order]: CF gets -9.6e-5 vs n_2; perfect copy would add -1.1e-4 (flat) / -8.9e-5 (|B|^2) more.

## STEP-BACK 2026-11-17 ~23:35 (trigger: many failed copy fixes, step-back skill)
1. VERDICT: continue on the copy; the lever is the network's REPRESENTATION of the neighbour field, not its bias, a walker-time gate, labels or data size.
2. THOUGHT: my blind guess "FN realises little of the first-order gain, so copy does not matter" is refuted by existing data: g_3 = 5.1(13)e-5 FN
   (job 17900939) vs first-order 6.4e-5 for the same n_2 -> n_3 step: realised ~0.8. Stake of a perfect copy ~1.1e-4 first order, ~8e-5 FN per round.
   And the C-free label is robust to INDEPENDENT input noise (step7/label_condition.py, 10,240 complete root stars, 166 flips, labels reproduce 100%):
   | perturbation | flip labels changed | keeps changed |
   | ln-ratio noise s = 0.1 / 0.3 / 0.5 | 0.05 / 0.14 / 0.19 | 0.001 / 0.003 / 0.006 |
   | neighbour old-sign error q = 0.01 / 0.05 / 0.1 | 0.06 / 0.16 / 0.23 | 0.001 / 0.005 / 0.011 |
   CF misses ~0.5 of flips, far beyond any plausible independent input noise: the net does not compute a noisy field, it predicts from correlates
   (Astra finding 7, shared old-score coordinate, SUPPORTED; finding 9, field-noise width, DISFAVOURED). Fits the record "train BCE falls, held-out flat".
3. CHEAPEST NEXT TEST: whether per-state features the amplitude evaluation already supplies (RBM hidden pre-activations theta(z), cheap low-rank update
   from the walker) let a linear readout recover the field: logistic probe on [l_2, theta-features], train rows vs held-out panel, scored by the
   fo_gate estimator. ~1 CPU-h, worker. Prediction: beats CF by >= 1.5e-5/site [20%]; kill < 1e-5.
- STEP 7b offset scan (step7/offset_scan.{py,json}; cross-validated over origin-chain halves): best shifts go the OPPOSITE way to Astra's remedy
  (more persistence c = +0.2; restore-only c = -0.3); held-out gains 0.5-1.7e-5, the same as a uniform +0.2 shift. Kill fired (< ~1e-5, no
  direction-specific gain): the offset b is not a usable term; CF's operating point is near energy-optimal for its score; resolution limits.
- Gate cost re-anchored on a MEASURED timing: G(-5) paid 12.5x for ~14 gated neighbours per row (0.8 E_L each): theta 1 -> ~5.7 gated -> ~5.6x;
  theta 0.25 -> ~1.7 -> ~2.4x but gains only -3.3e-5/-2.4e-5. Gate closure stands.
- Passed over: synchronous-flip colouring (Astra 14; cross terms 0.2% of linear on the panel: not the limit); per-bond gating (psi_T not single-valued).
- STEP 7d RESULT (step7/theta_probe.{py,json}; 2-fold CV over origin chains on the 60k panel; scipy L2 logistic, decision offset fitted on the
  training half by the fo estimator): held-out dE(arm - CF) per site, flat / |B|^2:
  | arm | flat | B2 |
  | l_CF refit | +0.4e-5 | +0.4e-5 |
  | l_CF + l_2 + lB2 + decade | -0.7e-5 | -0.8e-5 |
  | + 96 image-aggregated RBM features (theta, lncosh theta) | +0.2e-5 | -0.5e-5 |
  | CONTROL: same with features row-shuffled | -1.0e-5 | -0.4e-5 |
  | l_2 + lB2 + RBM features, no CF | +3.1e-5 | +1.4e-5 |
  KILL FIRES (< 1e-5; no better than the shuffled control). Prediction (>= 1.5e-5, 20%) failed. Diagnosis: image-averaged aggregates of a 16-unit
  RBM carry no linear information about the neighbour field; the field is a sum over bonds of local terms, which averaging over images discards.
  Untried variant (open, not run): per-bond local inputs (the walker-free RBM swap factors per bond, 128 per state) to a bond-sum readout,
  i.e. an architecture that mirrors h = sum_b w_b sigma(z_b); cost and design = rung 1 first.
- STEP 7e RESULT (step7/locality.py; 10,240 root stars split by chain, 91 held-out flips; linear-in-window fits per bond class) [measured]:
  | window | ln r R^2 (resid sd) | tau acc (base 0.8245) | flips copied: local r + TRUE tau | both local |
  | 3x3 | 0.25 (1.30) | 0.816 | 0.32 | 0.00 |
  | 5x5 | 0.39 (1.17) | 0.816 | 0.38 | 0.00-0.01 |
  | 7x7 | 0.41 (1.15) | 0.817 | 0.40 | 0.00-0.07 |
  KILL FIRES (registered: >= 70% of flips with both local; got <= 7%). Prediction [40%] failed.
  Reading [cond: linear-in-window surrogates; a deep net is nonlinear]: the C-free field at z is the amplitude's own off-diagonal local energy at z.
  Its two inputs are nonlocal: the pair-product swap ratios A(z^b)/A(z) (7x7 linear explains 41%) and the old net's sign at z^b (a threshold of a
  GLOBAL score: no local linear signal at all). Even with the exact old signs, 7x7-local ratios copy only 0.40 of flips, i.e. CF's level.
  So the copy limit is set by having to emulate the amplitude network's swap ratios and the previous sign net's global score from spins.
  Untried variants (open): nonlinear local regressors of ln r (pairwise window products); tau from l_2(z) + a local change (needs n_2 forwards at
  1.45M neighbours, ~CPU-h). Either can only raise the 0.40 ceiling of the ratio part; neither touches the cost of a second shell.

## STEP 8: CHAINED SIGN COPY, PAPER CHECK (lead's relay of the PI, 2026-11-22: "let sign-lead work on his copying mechanism too")
Metric: q_k = (N_start - N(copy_k)) / (N_start - N(exact round k)), bar 0.75-0.80 per round, no fall over >= 3 rounds.
[exact, first order; cross terms 0.2% on the panel] q_k = 1 - R/G, where:
- G = sum over the exact flip set of 4 P(x) offd(x);
- R = sum over x with copy != exact of 4 P(x) |offd(x)|, the signed-margin regret.
So the loss that matches what the energy sees is a 0-1 loss with weight P|offd|. The bond-product form is not needed (cross terms 0.2%).
Measured: q_3(CF) = 9.56e-5 / 2.10e-4 = 0.46 (flat, fo_gate.json), one round only. Degradation over rounds has never been measured for the sign.
Transfer of the lead's lessons:
- (1) Polynomial floor: does not apply.
- (2) Energy-weighted loss: the weight P|offd|. Expected gain is small, because CF's gain-weighted share (0.46) is already above its count share (0.42).
- (3) The input. This is the lever. [exact] The C-free label is y_{k+1}(x) = sgn sum_b w_b(x) S_k(z_b). It does not depend on S_k(x).
  The target at x is therefore a threshold of the old sign on the first shell. A spin-only net must re-emulate S_k at about 142 points,
  which is the STEP 7e ceiling (0.40 even with exact old signs and local ratios).
  The sign analogue of the lead's l' input is the shadow field h'(x) = sum_b w_b(x) S'_k(z_b), with exact one-hop ratios w_b.
  For the walker this needs S' at the second shell: d^2 evaluations. So S' must be updatable in O(1) per two-swap (RBM/PP/Jastrow class), flat in k.
  Measured on independent errors (label_condition.py): a shadow with error rate 0.01/0.05/0.10 keeps 0.94/0.84/0.77 of the flip labels. The bar needs <= ~5-10%.
  The real risk: a shadow's errors sit on the last round's changes, which neighbour the next flips (domain growth). Independent noise is the optimistic case.
Rung 2 (existing 8x8 table, 10,240 complete root stars, CPU, < 1 min), REGISTERED before any number.
The question: first-order share q of y' = sgn h' when the shadow errors are correlated with the last round's changes.
Arms:
- LAG: S' = n_1 (one round stale), i.e. nrel1 at the neighbours.
- MARSHALL: S' = +1 (memory-free).
- CONTROLS: exact, which must give 1.00; inverted, which must give a negative share.
Rule:
- LAG q >= 0.75: correlated shadow errors are harmless. The design is copy input = sgn h' with a cheap RBM-class shadow; paper check of the shadow class next.
- LAG q <= 0.5: the shadow must track every round's changes; the shadow's own copy error is the term to beat, as on the lead's side.
Prediction: LAG 0.55 [40%], MARSHALL 0.2 [50%].
STEP 8 RUNG-2 RESULT (runs/j1j2/sign_bad/step8/{shadow_lag,shadow_noise}.{py,json}; 10,240 complete root stars, 166 flips; first order, decade weights, chain bootstrap):
Checks: labels reproduce 100%; offd = -u h0 exactly.
| shadow at the neighbours | error at active neighbours | flips kept | false-flip rate (keeps) | q (flat) |
| exact (control) | 0 | 1.000 | 0 | 1.000 |
| independent 0.5% / 1% / 2% / 5% | as stated | 0.97 / 0.96 / 0.91 / 0.84 | 0.06% / 0.14% / 0.22% / 0.56% | 0.97 / 0.90 / 0.71(21) / -0.9(25) |
| LAG: n_1 for n_2 (one round stale) | 11.7%; 37.6% at the neighbours of flip roots | 0.753 | 6.7% | -10.6(55) |
| MARSHALL (memory-free) | 27.0% | 0.289 | 21.4% | -249(94) |
| inverted (broken control) | - | 0 | 100% | -1.1e4 |
LAG cost split in units of the round's gain G: missed flips 0.34, false flips 11.2.
Verdict: KILL branch (LAG q <= 0.5). Prediction LAG 0.55 failed: I priced the missed flips and not the keeps.
Mechanism [exact bookkeeping, measured sizes]:
- Flips are 1.6% of rows and keeps 98.4%. A false flip costs about 2x a missed flip per row (0.0167 vs 0.0083 G), and keeps are 60x more numerous.
- So q is set by the false-flip rate on keeps: q >= 0.75 needs it below ~0.2%, which needs a shadow error of <= ~1-2% at the first shell.
- A stale shadow puts 38% error exactly where the next flips are.
Consequence for THE DESIGN (PLAN.md step 3):
- The walker's guide is the exact one-level sgn psi'_k. The stored copy C_{k+1} never acts as a guide; it acts as the next round's first-shell shadow.
- So the copy's cost is not its own flip share (CF 0.46). It is the next round's q under a shadow with the copy's error pattern.
- The independent-error table says this needs C_{k+1} to disagree with S_{k+1} on <= 1-2% of first-shell rows.
STEP 8b (rung 2, REGISTERED before any number): q_4 of the design with the CF copy as the shadow.
- Round-4 field at the roots uses CF's sign at the neighbours, against the exact S_3 = y (valid at all keys: 2.66% flip rate, as table-wide).
- Same estimator, offd_4 = -y h_4. Only roots NOT in CF's training set count (fit_8192 used 8192 roots).
- Prediction: CF disagrees with S_3 on ~2-3% of first-shell rows, concentrated at recent changes; q_4 < 0 [65%].
- Rule: q_4 >= 0.75 means CF-class copies suffice in the design. q_4 < 0.5 means the copy must be trained and judged on its first-shell disagreement weighted by the next round's |offd_4|.
  That is a two-round label; paper check first.
STEP 8b RESULT (step8/q4_cf_shadow.{py,json}; CF logits step8/cf_logits_all.npy, worker, panel check 1.5e-5 vs evalcache; held-out roots = rchain%5==0, r1_fit.py:18-19, mask verified)
| roots | n roots | round-4 flips | CF wrong at neighbours | flips kept | false-flip rate | q_4 flat | q_4 B2 |
| held-out | 2048 | 12 | 2.53% | 0.17 | 0.15% | -0.34(129) | -0.29(124) |
| CF training stars | 8192 | 74 | (memorised) | 0.76 | 0.16% | 0.94(4) | 0.94(5) |
Also: CF disagrees with S_3 on 1.93% of all keys, and on 8.45% at the neighbours of round-4 flip roots.
Reading:
- The held-out q_4 is NOT resolved (12 flips, sd 1.3). The point estimate is below the bar, as predicted (q_4 < 0, 65%). That prediction is not confirmed.
- The false-flip rate is the same on and off the training stars (0.15-0.16%) and within the <= 0.2% need.
- Train and held-out differ in the flips: 0.76 vs 0.17. CF is wrong exactly around the next round's flips (8.45% vs 1.93% on average).
- In the design the copy's limit is therefore its generalisation near changes, not its keeps, its loss weight or a shadow input.
- On its training stars the copy already meets the shadow requirement (q_4 0.94).
Next on paper: why a copy misses the next round's flip neighbourhood off its training stars. The open candidate is the same correlate-learning as STEP 5/7.
Resolving q_4 needs more held-out roots with full stars: new samples, which is rung 3 territory. Not proposed.
STEP 8c RESULT (step8/q4_split.py; same roots and estimator): the whole shadow loss sits on the previous round's FLIP rows.
- [measured, 86 of 86] Every round-4 flip disappears if its neighbours keep S_2, i.e. if round 3's flips are undone. Each round's flips are seeded by the last round's flips (domain growth).
- Round-3 flip rows are 2.7% of rows, and 11-14% of the neighbours of round-4 flip roots.
  CF is wrong on 65% of them (held-out) and 33% (train). On round-3 keep rows it is wrong on 0.6-5%.
- Oracle (cheats on cost): round-3 flip rows exact, CF everywhere else.
  Held-out: q_4 0.88, flips kept 0.75 (12 flips, no error bar). Train: q_4 0.98, flips kept 0.95 (74 flips).
  So repairing the flip rows alone lifts q_4 from -0.3 to ~0.9. Keep-row errors at 5% around the flips cost little.
TERM [exact bookkeeping, measured sizes]: q_{k+1} is set by the copy's recall on round k's flip set F_k = {S_{k+1} != S_k}, at the rows that neighbour round k+1's near-ties.
 Every copy fix so far aimed at keeps, offsets, inputs or a walker gate. The term is recall on F_k, about 2.7% of rows.
 Records with the same ~0.5 recall on rare flips: A10 (stacked factor nets miss 43-44%), CF (0.52 table-wide), n_3.
NEXT ON PAPER (now): the copy's training weight that the next round's energy sees.
 omega(z) = sum_{x ~ z} P(x)|offd_{k+1}(x)| 1[flipping S(z) changes sgn h(x)]: two-round decisiveness, computable from the table.
 Rung 2 before any training: does CF's held-out error concentrate on high-omega rows? If yes, a copy trained with omega (rung 3, PI's call) is the test.
STEP 8d-8f RESULTS (step8/{omega,recall_curve,offset_shadow}.py; q_4 from random masks on all 10,240 roots, 86 round-4 flips)
- 8d: single-neighbour decisiveness is the wrong cut (0.33 decisive neighbours per root). Fixing only those leaves held-out q_4 at -0.33.
  Round-4 flips are collective: several round-3 flips around one root.
- 8e: next-round share vs the copy's recall on round-3 flips, with keeps exact:
  | recall | 0.3 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
  | q_4 | 0.49 | 0.72 | 0.79 | 0.94 | 0.94 | 0.98 |
- 8f: CF's threshold under the shadow metric. Held-out rows give the recall and keep error; q_4 comes from the masks (6 reps; heavy tails from keep errors):
  | offset c | -1 | 0 | +0.5 | +1 | +1.5 | +2 |
  | recall on round-3 flips | 0.14 | 0.40 | 0.56 | 0.71 | 0.82 | 0.89 |
  | keep error | 0.16% | 0.91% | 1.7% | 2.9% | 4.4% | 6.2% |
  | q_4 | 0.26 | 0.37(23) | -1.2(16) | -1.0(10) | -3.7(27) | -12(15) |
  No threshold reaches the bar. Each +0.15 of recall costs about +1% keep error, and keep errors above ~0.5-1% are lethal.
TARGET [measured]: the copy's score must reach recall >= 0.6 on the round's flips at keep error <= ~0.5% off its training data.
 CF is at (0.40, 0.9%) and (0.56, 1.7%), about 3x short in false-positive rate at fixed recall. The lever is discrimination, not threshold or loss weight.
Physics handle [measured, 86/86]: a flip at z is seeded by the previous round's flips among z's neighbours. A spin-only copy cannot see where those were.
 Cheapest information at constant cost: the previous copy's own logit l_k(z), one extra forward at the same configuration. STEP 7d found no gain under the GUIDE metric.
 Untested under the shadow/ROC metric. Rung 2: a worker evaluates n_2's logits on all keys (~35 CPU-min), then the ROC of a [l_CF, l_2] readout on held-out rows.
 PASS: recall 0.6 at keep error <= 0.5%. KILL: the ROC is no better than CF's within 0.1 recall at 1% keep error.
STEP 8g PAPER (while n_2's logits compute; side-chat review 11-23 read: l_2 test rated ~25%, walls named as the next paper step)
- [measured, round 4 only] F_k is contained in N(F_{k-1}). Round k's flips sit on the walls of S_k: configurations whose neighbours include last round's flips.
  So the copy must locate the walls of S_k.
- [exact, cond: the copy C_k is Lipschitz per exchange, |l_k(z) - l_k(z_b)| <= L] At a wall, l_k changes sign along some exchange b, so |l_k(z)| <= L there.
  A small |l_k| is therefore NECESSARY for a wall (high recall possible), not sufficient (the false-positive rate is open).
  That is why l_k at the same configuration is the natural constant-cost input, even though it gained nothing under the guide metric (7d).
  The shadow metric asks a different question: recall at low keep error.
- The decisive measurements when the logits land:
  - |l_2| at S_2-wall roots vs bulk roots (root stars);
  - the ROC of the [l_CF, l_2] readout (roc_l2.py).
  Prediction [conj]: walls sit at |l_2| below the bulk median with recall >= 0.9, but the false-positive rate stays >= 1% at recall 0.6. PASS [25%, agreeing with the review].
- Queue [conj, 30%, review 11-23]: an annealed round map, soft vote tanh(beta h) with beta raised over rounds and the walker sign kept hard.
  Textbook escape from frozen zero-temperature walls. Decide on paper on a small Ising toy first, after STEP 8g.
STEP 8g RESULT (step8/roc_l2.{py,json}; n_2 logits step8/n2_logits_all.npy, sign agreement with nrel 1.0 on all 1,468,952 keys; held-out stars 292,024 rows, 8,056 round-3 flips, 2-fold CV by chain)
| score | recall at keep error 0.25% / 0.5% / 1% / 2% |
| CF alone | 0.196 / 0.296 / 0.426 / 0.600 |
| l_2 alone | 0.076 / 0.145 / 0.268 / 0.441 |
| CF + l_2 readout | 0.196 / 0.295 / 0.423 / 0.603 |
KILL: l_2 adds nothing. The review's ~25% and my 25% were right.
Wall prediction CONFIRMED (table-wide):
- Every round-3 flip has |l_2| below the keep median (6.68; flips' median 0.18).
- 0.90 of flips sit below the keep 10% quantile (|l_2| < 0.66).
- So |l_k| finds the wall POOL: 90% recall at 10% of keeps. Inside the pool, only the field's sign separates flips (~20% of the pool) from keeps, and CF already holds what l_2 knows (warm start).
Reading: the missing information is the field's sign inside the wall pool, i.e. the amplitude ratios and S_k at the neighbours. It is not in any same-configuration score.
Next on paper: the annealed map (review, queued), or an exact field restricted to the pool. A pool-restricted exact field costs 0.1 d evaluations per second-shell row: price it on paper first.

## STEP 8h (2026-11-23, paper only): pool-restricted exact field priced -> CLOSED by an existing record
Cost per local energy = d (1 + p d) neighbour evaluations, with p the pool share of first-shell rows. p ~0.10 (|l_2| keep 10% quantile, 8g)
gives ~14 gated neighbours per E_L, each needing its own E_L: the same class as G(-5) (10.5% of neighbours gated, measured 12.5x per block,
G(-5) TIMING above). It is also not one-level: the exact field at a pool row needs S_k on the second shell, so chaining over rounds compounds
(p d)^k unless C_k is exact there. Same dead end as STEP 7 'exact sign where unsure' (cost needs <= 0.25 gated share of cost budget). Not constant walker cost: closed.
Next on paper: the annealed round map (review item 4) on a 1D/2D Ising toy: does a soft vote tanh(beta_k h) with beta_k rising over rounds
keep per-round recall of wall flips that a hard copy loses? Derive the toy's per-round q first.

## STEP 9 (2026-11-23): annealed/soft shadow. Paper check DONE (STORAGE_PROBLEM.md 'SOFT (ANNEALED) SHADOW'), rung 2 done: NOT the fix
Identity [exact]: hard shadow = soft + coherent bias (sgn m - m), same variance. Toy: soft adds +0.07..0.12 in q. Real CF: dq train -0.005(46),
held-out unresolved (12 flips); CF's misses are confident, so there is little bias to remove. Kept as a free add-on. Next: step back (goal rule).

## STEP-BACK 5 (2026-11-23; trigger: goal rule after STEP 9; second copy-rule family to miss: hard offsets/readouts 8b-8g, soft shadow 9)
1. Verdict: SWITCH the question from "which copy rule" to "is the flip decision at wall rows learnable from spin inputs at all".
   Every rule tried (offset, l_2 readout, gating, soft shadow) acts on the rounding of the copy's output; none changes its information.
2. Thought: flips sit where h = sum_b w_b S_k(z_b) nearly cancels (|l_2| < keep 10% quantile for 90% of flips, 8g): the high-frequency part of
   the target, which smooth nets learn last (spectral bias, Rahaman et al. arXiv:1806.08734, from memory). Records agree: local ratios + exact old
   signs copy 0.40 of flips (7e); 2k -> 8k roots moved held-out error 7% (line 579); CF's misses are confident (9). Westerhout et al.
   arXiv:1907.08186 (abstract only): sign generalisation fails in frustrated phases. My guess: the attainable recall from local features is
   ~0.4-0.5, below the 0.6 the bar needs [conj, 65%].
3. Cheapest next step: Astra, blind (CLAUDE.md point 8, my confidence < 70%): is the bar reachable at constant cost, and by what route.
   Then on paper: does a non-degrading q ~0.5 per round still make further Lanczos rounds pay (the goal's real test; the 75-80% bar's basis).
Passed over: more training data (line 579: 7% per 4x), pool-restricted exact field (8h: 12x cost), annealing schedule (9: no role).
MY GUESS ON Q4 (written before Astra cj-acff665c36ee returns, to keep the two apart) [conj, 55%]:
 A missed flip is not lost at once: its field barely changes, so round k+2's label offers it again. The cumulative kept share after n rounds is
 Q_n = 1 - prod_k (1 - q_k^row) per row. If misses were random per round, q = 0.5 would give Q_3 = 0.875: slower, not lossy, and the bar per round
 would be too strict. But CF's misses are confident (STEP 9), i.e. systematic: the same rows are missed every round, so Q_n -> q and the loss is
 permanent. Deciding quantity: the overlap of the miss sets of consecutive copies, rho_miss = P(miss at k+1 | missed at k). rho_miss ~ 1: bar
 right; rho_miss ~ q: bar 0.5 suffices. Measurable only with a second trained copy (a test, needs the PI's 'now test it'); 8x8 records
 (T-CERT: two nets' errors shared, agree on 94%) point to rho_miss near 1.

## ASTRA on STEP-BACK 5 (cj-acff665c36ee, /scratch/a/A.Otaifi/astra/sign_copy_learnability/ASTRA_learnability.md, read in full; 2026-11-23)
CORRECTIONS to me (verified by me where marked):
- STEP 9's 'CF misses are confident' is WRONG [verified: 18,573 missed round-3 flips, median |tanh(l/2)| 0.399, 4.4% above 0.9]. 70% of panel
  regret sits at |l_CF| < 1. The soft shadow's null result has no diagnosis yet.
- STEP-BACK 5's information claim is wrong: h_k is a deterministic function of all spins, and CF's receptive field (6 x 3x3 wrap convs) spans the
  torus. What failed is the tested class/readouts, not the information. 7e's 0.40 is a linear surrogate's number. Withdrawn; 8g's 'not in any
  same-configuration score' withdrawn too.
- My q4 guess (rho_miss ~ 1 -> bar right) is invalid: q is an energy share, not a per-row probability. On held-out, 16 of 18 missed root flips
  are offered again by T(CF), carrying 89% of the missed regret (audit_existing.json:roots.heldout).
- Panel numbers (step7 fo_gate measure, leak-free 60k): q_3(CF) 0.457; missed-flip and false-flip regret each ~0.27 G; both must fall.
NEW (Astra): (1) [90%] judge descent along the deployed copy's own trajectory: cumulative gain sum_k q_k G_k; a non-degrading q ~0.5 still pays,
  slower (eq 11-12). This changes the goal's bar: the PI's call. (2) [35%] for q >= 0.75: distill the bounded normalized field
  v = h/Lambda, Lambda = sum_b |w_b|, into one spin-input net, deploy sgn v-hat. Certificate [exact, re-derived by me: a sign error needs
  |v| <= |v-hat - v|]: uniform error eps gives q >= 1 - B(eps)/G; panel: eps 0.02 -> 0.896, 0.03 -> 0.804, 0.035 -> 0.75, 0.05 -> 0.52.
  (3) [25%] margin-filtered map; (4) [15%] a true annealed recurrence; (5) [<10%] offsets/readouts/soft CF.

## STEP 10 (2026-11-23): normalized-field copy, rung 1 DONE (STORAGE_PROBLEM.md 'NORMALIZED-FIELD COPY'), rung 2 DONE (CF monotone-map rms 0.090)
Run being staged by a worker (runs/j1j2/sign_bad/tfield/; same CF class/data/init/steps, MSE on v = h/Lambda; ~0.75 A40-slice h). Lead reads the
launcher before submission. Branches: q >= 0.75 on the leak-free panel -> chaining on paper; q <= 0.457 -> record, back to Astra's route 1;
between -> learning-curve diagnosis. Prediction: rms 0.05-0.07, q 0.45-0.72 [65%]; q >= 0.75 [25%].
Open for the PI: Astra route 1 (judge cumulative gain on the copy's own trajectory; a non-degrading q ~0.5 may suffice) would change the goal's bar.

## STEP 10 RESULT (2026-11-24; A40 job 18149700, runs/j1j2/sign_bad/tfield/run/result.json, numbers re-read by me; single seed, no error bar)
KILL FIRES: field copy panel q = 0.273 (< CF 0.457). Controls pass (CF 0.456747, exact v 1.0, inverted -6438, copy=n_2 0). kappa 0.0226, head mse 272 -> 0.066.
rms(v-hat - v) 0.075 all / 0.118 flips / 0.074 keeps (pred 0.05-0.07: missed high). Sign error 54% on flips, 1.3% on keeps.
DIAGNOSIS (rung 2, tfield/diag/diag_err.py -> diag_err.json, CPU):
- The rms -> q map holds: Gaussian error on exact v gives q 0.91 / 0.78 / 0.36 at rms 0.03 / 0.045 / 0.075 (certificate said 0.75 at 0.035 uniform).
  The miss is the size of the error, plus its structure (net 0.27 vs Gaussian 0.36 at the same rms).
- The structured part: on flips the error points back to the old sign, mean e * n_2 = +0.081 against mean |v| = 0.071 (keeps: -0.016).
  The regression learned "keep the old sign" on flip rows, the same failure as the CF classifier (STEP 6-9). Warm vs cold start was already shown not to
  matter (line 734, 2000), so the n_2 init is not the cause.
- Regret split: missed flips 0.29 G, false flips on keeps 0.44 G.
- Not a short run: train rms 0.080 = held 0.075 (no overfit), held rms ~ steps^-0.064 over the second half, 0.045 needs ~2900x the steps.
VERDICT: the normalized-field copy is closed at constant cost. Mechanism shared with CF: a smooth spin-input net puts flip rows (|v| ~0.07, one exchange
from keep rows with |v| ~0.46) on the old sign's side. This is the second failure on one mechanism (CLAUDE.md point 3) -> step-back below.

## STEP-BACK 6 (2026-11-24; trigger: second failure on one mechanism, classifier CF and field regression)
1. Verdict: the 75-80%-per-round bar at constant cost has no route left above ~25% (Astra: route 2 35% -> failed; route 3 margin filter 25%; 4-5 < 15%).
   Recommend switching the bar to Astra's route 1 (cumulative gain along the copy's own trajectory), which is the PI's call.
2. Thought: every spin-input net tried fails the same way at the wall, where the target jumps by ~0.5 over one exchange and the net interpolates. The
   bar asks for a resolution (rms 0.045) that the learning curve puts 3 orders of magnitude of steps away; depth bought 7% (T-CAP8).
3. Cheapest next step: on paper, route 1 with measured numbers (q_3 0.457 non-degrading? g_3 5.1(13)e-5 vs first order 6.4e-5): does round 4 pay?
   Cost: theory only. Needs the PI's yes on the bar first.
STEP 11 (2026-11-24): what is left toward the stated 75% bar.
- Astra route 3 (margin filter) fails rung 1 against the bar by its own oracle number: a perfect copy of flips with |v| > 0.06 keeps 0.726 G
  (audit_existing.json normalized_margin_certificate). Not tested.
- Routes 4-5 (< 15%) rest on the annealed/soft family closed in STEP 9.
- No live idea above 25% -> Astra consulted blind on the diagnosed term (old-sign pull at the wall) and on constant-cost routes that change it:
  job cj-373b1cade8ed, output runs/j1j2/sign_bad/astra_wall/ASTRA_wall.md. Branches: a route >= 30% with an existing-data refutation check ->
  rung-1 paper check of it; none -> the bar is unreachable at constant cost by any supported route, and the goal waits on the PI's bar decision.
ASTRA on STEP 11 (cj-373b1cade8ed, runs/j1j2/sign_bad/astra_wall/ASTRA_wall.md, read in full; key numbers re-computed by me from saved outputs):
- No constant-cost route >= 30%. Oracle choosing per row between CF and the field copy: q 0.567 [verified]; their shared errors alone exceed the
  regret budget. Perfect repair of all CF missed flips with false flips untouched: 0.732 [verified]; of all false flips: 0.725. Both regrets must fall.
- Old-sign pull = the flip correction lost in the fit (v = b - 2bF, b = old-sign baseline); a residual fit against an old-sign baseline is
  the same projection (no change in q, exact for linear least squares). A margin-weighted loss is correct but has no witness that its affordable
  minimum reaches R <= G/4.
VERDICT (lead): the 75%-per-round bar at constant cost has no supported route (my confidence 80%; not an impossibility theorem). Goal blocked on the
PI: keep the bar (then the angle closes negative) or switch to route 1, cumulative gain along the deployed copy (needs non-degradation, unmeasured).
ROUTE 1 ESTIMATE FOR THE PI'S DECISION (2026-11-24, existing data only; astra_wall/replayed_audit.json roots.all, training-included roots, rough):
 exact first-order gain still available after deploying CF: 4.4e-5 (round 3 on the same roots: 1.22e-4; ratio 0.36).
 Round 4 at a non-degrading q ~0.46: ~2.0e-5 first order, ~1.6e-5 FN at the measured FN/first-order ~0.8. Unpaired FN sigma(g) ~1.3e-5 -> ~1.2 sigma;
 the paired estimator is needed to see it. Gap to sgn(M1) after round 3: 4.5(1.0)e-5. Not checked: q_4 on the copy's own trajectory (non-degradation).
LEAD'S PROPOSAL 2026-11-24 (field from a fixed-reach shadow as an input channel, from the magnitude copy's NNy): not constant cost here. h(z_b) needs
 w_c(z_b) (amplitude ratios) at the second shell, ~d^2 ~ 2e4 per E_L vs d = 142 (8h: 12.5x measured at 10.5% gated). With s_sh = C_k the input IS the
 label (q = 1 by construction), so a rung-2 check says nothing. Asked the lead whether NNy avoids second-shell amplitudes.
LEAD 2026-11-24, reply: agrees the shadow-step route costs ~d (~100x) per walker step for both copies ("flat" = independent of the round, not cheap).
 Its round k+2 analogue already exists here (step8/q4_cf_shadow.json): exact round 4 vs step from CF's copy of exact round 3. Train roots q 0.94 (sd 0.04,
 74 flips; leaked); held-out roots q -0.34 (sd 1.29, 12 flips; uninformative). Third option for the PI: accept ~100x walker cost for a shadow-step copy.

## GOAL (PI 2026-11-24, replaces the 75% bar): total-gain route. Best total FN gain along the CF-class copy's own rounds, constant cost, non-degrading.
Done: (a) >= 3 rounds after round 3, each FN gain > 2 sigma (paired), panel q_k >= 0.40 and never down by > 0.05 per round; or (b) a round's predicted
gain below FN resolution -> report cumulative gain and gap to sgn(M1) as the ceiling.

## STEP 12 (2026-11-24): round 4 on the CF trajectory, RUNG 1 (paper)
State: two trajectories exist from n_2. Threshold-label loop: n_3 (q_3 ~0.31 = 6.4/20.9 first order; FN g_3 5.1(13)e-5), n_4 graded g_4 -0.7(1.9)e-5
 (grade4, pairs decoupled, sigma 3.7x target). C-free loop: CF (q_3 0.457, first order -9.6e-5 vs n_2, FN never graded). The goal's class is CF -> round 4 = CF_4.
Prediction (written before any round-4 CF number):
 G_4 (exact first-order gain left after deploying CF), panel scale: roots give G_4/G_3 = 4.39e-5/1.224e-4 = 0.36 (astra_wall/replayed_audit.json
 roots.all) -> G_4 ~ 0.36 x 2.09e-4 = 7.5e-5 [cond: roots ratio transfers to the panel].
 q_4 = 0.40-0.50 (same class, recipe, label rule; non-degrading is the hypothesis) -> first-order g_4 = 3.0-3.8e-5 -> FN g_4 ~2.4-3.0e-5 at FN/first ~0.8
 (one calibration point: n_3 round 3). Confidence g_4 > 1.5e-5: 60%.
Resolution: grade4's estimator gave sigma 1.9e-5 at 6.9 A40-h (pairs decouple after ~200 blocks, chain-dependent). Coupled windows: sd(Delta) ~1.5e-4/block
 -> ~900 coupled blocks for sigma 5e-6. Needs the branched short-pair design (accepted 11-16, NOT implemented in paired_fn/). Estimated ~3-4 A40-h per grade.
Rule (b) check: predicted g_4 ~2.7e-5 vs achievable 2 sigma ~1-1.6e-5 -> NOT below resolution -> run round 4.
Rung 2 (existing data): G_4 on roots done (above); q_4 needs CF_4, which does not exist -> rung 3.
Rung 3 plan: (i) labels: r4_labels.py with CF as the sign net on the round-1 table, C-free rule y = sgn Q (as make_table_cf.py) -> CF_4 fit from CF (r3 recipe)
 -> panel q_4 on held-out states (labels from CF, grade code of eval_panel_v.py); (ii) branched short-pair grade CF_4 vs CF, and CF vs n_2 (round 3 baseline g_3^CF).
 Kill/branch: q_4 < 0.40 -> degrading, record, step back; q_4 >= 0.40 -> FN grade; FN g_4 < 2 sigma with sigma <= 8e-6 -> ceiling at round 3 (rule b).
RUNNING (2026-11-24): r4cf labels 18154335 (RUNNING 10:12, cip a40-16gb) -> fit 18154336 (afterok); run dir runs/j1j2/sign_bad/r4cf; worker owns watchers.
 Launchers read by me (r4_labels.py unmodified, NET2 = CF 5dcca951, NET1 = n_2; C-free table from EL2). Next: pre-fit panel G_4 vs 7.5e-5; then q_4 per STEP 12 branches.
 Parallel worker: branched short-pair FN grader build (runs/j1j2/sign_bad/branched/), needed for the FN grade of round 4.
BRANCHED GRADER (2026-11-24; code ansatz/code/paired_fn/branched_{fn,prod}.py, commits b71a6b3, 7b29857; runs/j1j2/sign_bad/branched/RESULT.md):
 CPU toy controls pass (A=A Delta exactly 0; broken Neel flip +0.04805(16) vs exact +0.04852, 1% low). 8x8 probe 18154391 (M 64, n_3 vs n_4): one pair only,
 Delta -2.37e-5/site (within-pair sigma ~2e-5; verified from pair_0.npz), same_post 0.98; crash at final write (fixed). Projected sigma 5e-6: 5.1 A40-h at M 64,
 ~1.8 A40-h at M 256 IF variance ~1/M (untested).
 Probe 2 approved (<= 3 A40-h): positive control on 8x8, A = n_2, B = n_3, M 256, K = 6. Expected Delta = -5.1(13)e-5 (unpaired round-3 FN); pass within 2 sigma.
STEP 12 rung 3 (i) PRE-FIT RESULT (2026-11-24; job 18154335 COMPLETED 2h42; r4cf/stage1/prefit_G4.json, table /scratch/.../r4cf/table_r4_cf.npz sha 0cc4a3ca):
 G_4 (panel, target y4 vs base CF) = 1.299e-4 vs predicted 7.5e-5 -> MISS x1.73. Panel flips 1436/60000 (2.39%); table flips 2.04%.
 Verified by me: table keys == table_r3_cf keys; table nrel == sgn(CF logits) on 100% of states (base is CF); y4 == y3 on 98.7%.
 Controls (worker, R4_CONTROLS): n_2 in place of CF reproduces table_r3 y exactly (0/1.47M); broken flipz agrees 12%; direct 20-state EL recompute 1.3e-11.
 Named term: the [cond] failed: G_4/G_3 = 0.36 on roots, 0.62 on the leak-free panel (1.299e-4/2.09e-4). The roots and the panel weight different
 states, so the ratio does not transfer. Consequence: more gain is left than predicted. Updated (written before the fit ends): q_4 0.40-0.50 ->
 first-order g_4 5.2-6.5e-5 -> FN g_4 ~4.2-5.2e-5 at FN/first 0.8. Confidence FN g_4 > 2.5e-5: 65%.
 Fit 18154336 RUNNING (started 12:55). Probe 2 (18154806) at pair 2/6, ~13 min/pair; pair 0 Delta -1.5(3.8)e-5/site, rho 0.74, same_post 0.92.
STEP 12 rung 3 (i) FIT RESULT (2026-11-24; fit 18154336 COMPLETED 245800/245800 steps; r4cf/grade_cf4.json, net CF_4 sha fcf2dc2b; q re-derived by me 0.1038):
 q_4 = 0.104 (pred 0.40-0.50) -> MISS; branch "q_4 < 0.40 -> degrading". G 1.299e-4, R 1.164e-4, gain 1.35e-5; regret/G missed 0.643, false 0.254.
 Diagnosis before verdict (all CPU, existing files; scripts scratchpad r4split.py, trainkept.py):
 - Refuted: flip fraction shrinking (panel 2.77% r3 -> 2.39% r4, too small); hard re-offered rows (CF's round-3 misses carry 66% of G_4, kept 0.44 weighted,
   better than new flips at 0.20).
 - Not generalisation: train-set flips kept 0.557 (r3) -> 0.342 (r4); held-out 0.405 -> 0.210. The fit no longer moves flips on its own training set.
 - CONFIRMED term: the warm-start net's margin on the flip rows. Median |logit_init| on flips 0.18 (n_2, r3) -> 0.70 (CF, r4); on keeps 6.7 -> 15.5.
   Round-3 kept rate vs |logit_init| bin falls 0.61 -> 0.0 (bins 0-0.05 ... 2.5-5). Applied to round-4's |logit_init| distribution it predicts held kept
   0.219; measured 0.210. Each warm-started round sharpens the logits, so the next round's flips start further from zero and are not moved.
 Reading: implementation of the recipe (warm start + fixed steps), not the class. Variant must change the init margin (logit scale), not the steps.
STEP 13 (2026-11-24 13:58): variant = soften the warm-start margin. Init CF_s = CF with its output logit scaled by s (last layer weights and bias x s);
 everything else as r4cf (same table, 245800 steps, arm P). Changes exactly the named term of STEP 12.
 Paper: a sign flip on a row needs the logit to cross zero; the round-3 kept rate falls 0.61 -> 0 as |logit_init| goes 0 -> 2.5, and the same curve
 predicts round 4 (0.219 vs 0.210 measured), so kept(s) follows from the round-3 curve at s|l_CF|. The cost: keeps lose margin too, and the round-3
 false-flip curve rises 0.0007 -> 0.31 as |logit_init| goes 1 -> 0.
 Existing data (round-3 curves applied to s|l_CF| on round-4 held-out LF states):
   s 1.00: kept 0.219, false 0.0016 (measured 0.210 / 0.0043: the false-flip transfer reads 2.7x low)
   s 0.50: 0.323 / 0.0034;  s 0.35: 0.373 / 0.0052;  s 0.26: 0.415 / 0.0073;  s 0.20: 0.448 / 0.0099
 Prediction: false regret/G per unit false rate is ~59 in round 4 (0.254/0.0043; round 3 ~30, since G_4 is 0.62 G_3). Flips are freed only together
 with false flips, so q_4(s) peaks near 0.2-0.35. P(q_4 >= 0.40 at s 0.35 or 0.26) = 20%. If both are below 0.40: the CF copy degrades at round 4 for a
 structural reason (its false-flip regret floor, ~3e-5 absolute, does not shrink while G_k does) -> step back; rule (b) reading: ceiling at round 3.
 Run: two fits s = 0.35 and 0.26 on a40-16gb (~50 min each, parallel) + panel grade. ~2 A40-h. Astra asked in parallel (no conclusion given).
ASTRA on STEP 12/13 (2026-11-24, cj-d59bdf8d0fe9; /scratch/a/A.Otaifi/astra/sign_copy_r4/ASTRA_r4.md, audit_r4.json): reproduces q_3 0.456747, q_4 0.103800.
 q = rho - phi (weighted recall minus false cost). R stayed ~flat (1.137e-4 -> 1.164e-4) while G fell 38%: missed regret +45%, false -41%.
 84% of G_4 sits on CF's round-3 errors (66% missed flips, 18% false flips). Not vanishing BCE gradient (sigma(m) median 0.55 -> 0.67).
 Oracle constant logit offset: q_4 0.148 only. Head-only regret-weighted refit: q_4 0.104 (rejected).
 Independent candidate = mine (head temperature reset); forecasts holding false cost 0.254: s 0.35 -> 0.30, 0.26 -> 0.34, 0.15 -> 0.44 (conjectural).
 No structural floor proved: CF itself is in the class with R = G, so inf R <= G_k; a fixed positive floor cannot coexist with G_k -> 0.
 Caveat (new to me): panel gain is carried by ~55 effective rows (r3 56.7, r4 54.5), so a panel q has finite-sample scatter not yet quoted.
 Decision: add arm s 0.15 (third fit, ~1 A40-h) to the running s 0.35 / 0.26. My forecast stays lower than Astra's (false flips rise with s; my
 round-3 false curve). Branch unchanged: best arm q_4 >= 0.40 -> FN grade CF_4(s) vs CF; all < 0.40 -> step back.
BRANCHED GRADER PROBE 2 RESULT (2026-11-24; job 18154806 COMPLETED, a40-24gb, 3.75 A40-h vs 3 approved: per-block cost 15.2 s at M 256, sized at 11;
 branched/RESULT2.md, probe2/result.json; code commit 4723323): positive control PASSES.
 A = n_2, B = n_3, M 256, K 6: pair Deltas/site (e-5) -1.51 -3.54 -5.91 -4.98 -4.14 -1.00 (verified by me from result.json); mean -3.51(79)e-5,
 sd_pair 1.93e-5; z +1.04 vs the unpaired -5.1(13)e-5. A=A control Delta 0 on all 6 snapshots. Lag-1 corr of pair Deltas 0.15.
 Pairs decouple within 100 blocks (same_post 0.5-0.9 in the last quarter); M 256 vs 64 shows no 1/M gain (decoupling sets the variance).
 Resolution: sigma 8e-6 -> ~6 pairs = 3.4 A40-h; 5e-6 -> ~15 pairs = 8.6 A40-h. ~11x cheaper than grade4 at equal sigma (for this net pair).
 Not checked: broken control on the 8x8 pair, other pair lengths, n_3/n_4-like decoupling at M 256.
 Use: the FN grade of any round-4 arm with q_4 >= 0.40 runs as K = 6-8 pairs at M 256 (~3.5-4.5 A40-h); 2 sigma ~1.6e-5.
STEP 13 RESULT (2026-11-24 18:40; jobs 18159332 s035, 18159333 s026 COMPLETED 245800 steps, after 1:10 TIMEOUTs 18158393/4 on slow shared slices;
 graded by me, scratchpad grade_s035/s026.json, grade_r4cf.py): softened init changes nothing.
   s 1.00: q 0.104, flips kept 0.204 (w 0.357), false rate 0.0038 | s 0.35: q 0.107, 0.203 (w 0.360), 0.0039 | s 0.26: q 0.120, 0.201 (w 0.359), 0.0038
 Predictions missed (mine 0.2-0.35, Astra 0.30/0.34). Why: by step 12290 (5% of training) BCE is 0.079 in all arms (s 1: 0.078); the head scale is
 relearned in the first few thousand steps, so the init margin is not a lasting term. The round-3 curve (kept vs |logit_init|) was confidence
 confounded with row difficulty, as Astra warned. s 0.15 (18161665) still running; prediction q 0.10-0.13 (85%).
STEP-BACK 7 (2026-11-24; trigger: STEP 12 branch q_4 < 0.40 and the one named-term variant failed):
 1. Verdict: rule (b). The C-free copy loop sits at the fit's fixed point after round 3; round 4 is predicted below FN resolution. Report the ceiling.
 2. The thought: the fit is a known map. y4 = y3 on 98.6% of rows, and the fit from CF on nearly the same table returns nearly the same function, so the
    rows it missed in round 3 stay missed. Hence G_{k+1} ~ R_k (measured: G_4 1.30e-4 vs R_3 1.14e-4; 84% of G_4 on CF's round-3 errors, Astra) and
    q_{k+1} ~ (share of genuinely new flips) x (their kept rate) = 0.34 x 0.20 ~ 0.07 + small. The loop's total gain is G_3 - R_3 plus a vanishing tail.
    Same form as self-training's confirmation bias (pseudo-labels converge to the model's own errors; Arazo et al. arXiv:1908.02983, from memory, not re-read;
    arxiv MCP down today). Escaping it needs a fit with lower error on the same table, which the closed 75%-bar goal already measured as unreachable at
    constant cost (field copy 0.273, rms ~ steps^-0.064).
 3. Cheapest next test: FN grade of CF vs n_2 (branched, K 6-8, M 256, ~4-4.5 A40-h) for the cumulative gain the (b) report needs.
 Round 4 predicted FN gain at the measured q_4: 0.8 x 1.35e-5 = 1.1e-5 < 2 sigma = 1.6e-5 (sigma 8e-6, 3.4 A40-h) -> rule (b) fires
 (at sigma 5e-6, 8.6 A40-h, 2 sigma = 1.0e-5: borderline, not worth it for a gain inside the gap noise).
 Own view (off the critical path, 70%): the sign copy is no longer the bottleneck. n_2 sat 9.6e-5 above sgn(M1), CF's first-order stake is -9.6e-5, so
 CF alone should land within ~2e-5 of sgn(M1); further rounds chase a residual smaller than the FN-vs-exact difference the loop cares about.
STEP 14 (ceiling report): FN grade A = n_2, B = CF on 8x8, branched grader as probe 2 (K 8, M 256). DONE job 18168074 (branched/cf_vs_n2), result below.
 Prediction (written before the run): Delta(CF - n_2) = -7.7e-5/site (0.8 x first-order -9.6e-5; range -5 to -9e-5), 70% it is resolved below -3e-5.
 Then: gap left to sgn(M1) ~ 9.6e-5 - 7.7e-5 = 1.9e-5 (n_2 gap 9.6e-5 from line 1599 sequence). Report: cumulative Marshall -> n_1 -> n_2 -> CF and the gap.
 Branches: Delta resolved < 0 -> ceiling report with it; Delta not resolved -> the C-free round 3 itself does not resolve, report ceiling at n_2
 (gap 9.6e-5) and say the copy gain is below FN resolution.
 s 0.15 (18161665, 245800 steps): q 0.0998 (r4cf_soft/s015/grade.json, read by me), inside the 0.10-0.13 prediction. All three arms: flips kept 0.20 (w 0.36),
 missed regret/G 0.64, held-out on_flips 0.044 identical to s 1. Soft-init route closed. Cost 10.1 A40-h incl. 3.5 lost to 1:10 timeouts on slow slices.
STEP 14 RESULT (2026-11-25; job 18168074 COMPLETED K 8/8, 3.69 A40-h; runs/j1j2/sign_bad/branched/cf_vs_n2/result.json, verified by me):
 Delta(CF - n_2)/site = -2.91(1.19)e-5 (scatter of 8 pairs; -2.45 sigma; single A population, pairs 24 tau2 apart, lag-1 corr 0.10).
 Pair Deltas (e-5): -6.76 -6.20 -2.25 -0.62 -1.53 -0.80 +1.95 -7.11; rms within-pair sigma 3.44e-5 = sd_pair 3.36e-5 (consistent). A=A control 0 on all 8.
 My prediction FAILED: -7.7e-5 predicted, measured 4.0 sigma smaller. CF realizes 0.30(12) of its first-order stake (-9.6e-5); n_3 realized 0.55
 (paired -3.51(79)e-5 vs -6.4e-5). CF - n_3 (both paired vs n_2) = +0.6(1.4)e-5: CF and n_3 are equal in energy, against the first-order -3.2(1.0)e-5
 (2.4 sigma tension). Hypothesis, untested: the first-order estimate overweights CF's few concentrated flips (~55 effective rows on the panel).
CEILING REPORT, goal rule (b) (2026-11-25): the constant-cost copy loop stops after round 3.
 | round | net | gain/site | gap to sgn(M1) -0.498754 |
 | 0 | Marshall | - | 3.232e-3 |
 | 1 | n_1 | 2.636(29)e-3 | 5.96e-4 |
 | 2 | n_2 | 5.0(1)e-4 | 9.6(9)e-5 |
 | 3 | CF | 2.9(1.2)e-5 (paired) | 6.7(1.5)e-5 |
 Cumulative gain Marshall -> CF 3.165e-3/site = 97.9% of the Marshall gap. Gap left 6.7(1.5)e-5/site.
 Round 4 (CF copy of itself): q_4 0.104 on the leak-free panel (fails 0.40; soft inits 0.10-0.12); predicted FN gain 0.30-0.8 x 1.35e-5 = 0.4-1.1e-5 < 2 sigma 1.6e-5.
 Cause: fixed point of the fit (STEP-BACK 7): G_{k+1} ~ R_k, the rows missed in round 3 stay missed.
 My earlier view (CF within ~2e-5 of sgn(M1)) was wrong: 6.7e-5 is left, the same as n_3's paired gap 6.1e-5. The remaining gap needs a copy with lower
 error on the same table, which no constant-cost route reached (field copy, soft init, 75%-bar handoff 2026-11-24). Closing the angle is the PI's call.
ADVISOR (Fable, blind-ish review, 2026-11-25): close the chained loop (80%), but the ceiling is the label rule + CNN class, not the sign structure; honest
 statement "n_2 + ~3e-5" (round 3 is -2.45 sigma, one A population; CF = n_3). Points: (1) G_4 ~ R_3 is an identity once y4 = y3, so what converged is the
 label rule (policy iteration), not "the fit"; (2) panel q/G overrates FN gain (G_3 2.09e-4 > 2x n_2's whole gap), realization 0.30/0.55; hypothesis: weight
 flips by FN walker distribution, not |M1|^2 panel. Ranked tests: G with base sgn(M1) on the panel (CPU; my objection: assumes sgn(M1) is FN-optimal,
 unshown); FN-walker-weighted G and kept share from the cf_vs_n2 A population; share of G_3 on flips with a flipped neighbour (Jacobi overshoot).
PI 2026-11-25: "yes go ahead" on a full-net energy-weighted round-4 refit (~4 A40-h). HELD before staging: my pitch ("untried") was wrong. T-GROW arm O
 (2026-11-17, round 3, full net from n_2, bond-weighted BCE bw^(1/2)) gave M_I cut -1.8(1.6)%, and Ob bought flips by breaking keeps; train/held-out
 error meet at ~0.10 from step 12k (label-set floor). Same lever, near-identical conditions (labels K[n_2] vs y4, weight bw vs p|h|): I give q_4 >= 0.40 ~10%.
 Also: (a) needs 3 resolved rounds >= 1.6e-5 each (>= 4.8e-5) with 6.7e-5 left to sgn(M1): reachable only if the loop can go below sgn(M1).
 Recommended to the PI: do not run; (b) stands. Launch only on the PI's re-confirmation.
STEP 15 (PI 2026-11-25 "run", after my hold and recommendation not to): round-4 full-network refit with regret-weighted BCE. Run dir runs/j1j2/sign_bad/r4cf_w.
 PAPER CHECK (me, 2026-11-25): R_4 = sum_x c_x 1[C(x) != y4(x)], c_x = 4 p_x |h4_x| / 64 (grader, flat-within-decade p). Per row BCE >= log 2 * 1[wrong]
  (exact, logistic loss), so sum_x c_x BCE_x >= log 2 * R_4: weighted BCE with weights c_x is a convex upper bound on R_4; uniform BCE bounds the
  unweighted error instead (the q-blind objective of every round so far). Deciding term: whether the net can move the c-heavy rows (~55 effective rows
  on the panel) without breaking keeps. Prior results: T-GROW arm O (round 3, bw^(1/2), full net) M_I cut -1.8(1.6)%; Ob class-balanced broke keeps;
  Astra head-only regret-weighted q_4 0.104 vs uniform 0.112 (ASTRA_r4.md l.101); train/held-out error meet ~0.10 from step 12k. Conditions differ
  (weight c vs bw; full net vs head) but the lever is the same. Known case: the weight module must reproduce the grader's R and G on the panel rows to
  1e-12 for a given prediction; broken version (weights shuffled across rows) must miss. ESS rule: if flipped-row ESS of c < 5e3 use c^(1/2) (registered).
  Status: DONE.
 DATA CHECK: existing data (Astra head-only, arm O) predict failure; run on the PI's explicit instruction. DONE.
 Next rung: pass q_4 >= 0.40 on the leak-free panel with keeps-kept >= 0.98 -> branched FN grade vs CF (K 8, ~3.7 A40-h). Kill q_4 < 0.25 -> close the
  loop at round 3 (rule b stands). Between: report, no FN grade. Prediction q_4 0.10-0.20 (80%); >= 0.40 (10%). Cost ~3.5 A40-h (fit 3:30 wall on a slice).
STEP-BACK 8 (PI 2026-11-25 "step back, nevertheless"; STEP 15 staging, go withheld until the PI answers):
 1. Verdict: SWITCH THE METRIC before more fits. q and G are first-order gains weighted by Born |B|^2 of the guiding amplitude (w_d from tempered roots,
    ESS 347/10240; twhy/result.json w_source), but FN energy responds where the FN walkers are. Realization 0.30 (CF) vs 0.55 (n_3) and the CF = n_3 tie
    against a 3.2e-5 first-order lead say the proxy is miscalibrated; every bar this angle used (75%, 0.40) is a bar on that proxy.
 2. The thought: the loop is fitted approximate policy iteration. Its error bound is projection error x a concentrability factor between the fit/grade
    distribution and the distribution the policy is evaluated under (Munos 2003; DAgger, Ross et al. arXiv:1011.0686; both from memory, arxiv MCP down,
    not re-read). Fable's point (b) is the same. Arm O and STEP 15 reweight within the Born panel, so they do not change this evidence.
 3. Cheapest test: walker-weighted first-order gain (decade weights from FN walkers under n_2, not Born). Known cases it must reproduce: CF - n_2
    -2.91(1.19)e-5 and n_3 - n_2 -3.51(79)e-5 (Born gives -9.6 / -6.4). Kill: ratio CF/n_3 still >= 1.3. Prediction: ratio 0.7-1.0 (55%).
    Cost: CPU if walker amplitudes can be logged from an existing FN code path; else one short FN run logging walker lB2 under n_2 (~1 A40-h).
 Own view (75%, on path): two weeks of this angle optimised an uncalibrated proxy. (a) at 8x8 also needs the loop to go below sgn(M1) (6.7e-5 left vs
 3 x 1.6e-5); 10x10, where gaps are larger, is where chained resolved rounds are possible at all (off path, PI's call).
STEP 15 STAGED (worker, 2026-11-25; r4cf_w/gate.json, gate2.json): grader identity exact (R for CF_4 1.1637272e-4 = grade_cf4.json), shuffled c misses x200-370.
 Flipped-row ESS of c 820 -> c^(1/2) (ESS 6679). Under c^(1/2) flips carry 0.14% of the weight (1.95% of rows): the weighting favours large-|h| keeps,
 against the premise. GPU smoke of the write path not run. NOT submitted; go withheld pending the PI (STEP-BACK 8).
LEAD DECISION 2026-11-25 (PI: "you are lead and decide"): STEP 15 NOT RUN (staged in r4cf_w, kept); run STEP 16 (metric calibration) instead.
DATA CHECK for STEP 16 (me, CPU, scratchpad fo_dec.py = tcf/fo_estimate.py split by decade; reproduces n_3 -6.408e-5, CF -9.558e-5 vs n_2):
 | dec | w_d | n_3 dE | CF dE | flips n_3 / CF (panel) |
 | -9..-11 | ~0 | +1.7e-6 | +0.2e-6 | 1073 / 451 |
 | -8 | 0.0002 | +0.9e-6 | -0.6e-6 | 333 / 232 |
 | -7 | 0.0010 | -0.1e-6 | -3.2e-6 | 254 / 169 |
 | -6 | 0.0038 | -2.8e-6 | -8.7e-6 | 159 / 117 |
 | -5 | 0.0125 | -1.30e-5 | -1.99e-5 | 85 / 67 |
 | -4 | 0.0358 | -1.42e-5 | -2.32e-5 | 17 / 17 |
 | -3 | 0.0817 | -3.68e-5 | -4.03e-5 | 5 / 6 |
 Reading: ~half of each first-order total sits on 5-6 panel flips in decade -3; CF's 3.2e-5 lead over n_3 sits in -7..-4 (and n_3's harmful deep
 flips). So the first-order number is a few-row estimate, and the CF/n_3 ranking comes from the deep decades.
STEP 16 PAPER CHECK (me): E_FN(s) is the ground energy of H_FN(s) (sign-violating off-diagonals moved to the diagonal). Hellmann-Feynman (exact, non-
 degenerate ground state phi): dE_FN = <phi|dH_FN|phi>, bond weight phi(x)phi(y)|H_xy|. The panel first order uses B(x)B(y) (guiding amplitude) instead.
 Approximation (conjectured, decade level): phi/B ~ c_d within a decade, c_d ~ (mixed walker density / Born density) in decade d (walkers sample
  B*phi), bond weight w_d c_d^2. Near nodes phi is suppressed relative to B, so deep decades (where CF's lead sits) should be down-weighted: predicts CF realizes less than n_3.
 Confidence in the derivation 60% (decade-level c_d and neighbour decade mismatch are the weak steps). Prior: twhy w_d = Born from tempered roots
 (ESS 347); no walker decade histogram exists in the records (searched PLAN_sign 'walker weight').
 Known cases: must reproduce CF - n_2 -2.91(1.19)e-5 and n_3 - n_2 -3.51(79)e-5 (paired FN) within 2 sigma; broken version = Born weights (misses by 4 sigma).
 Next rung: pass = both reproduced within 2 sigma and CF/n_3 ratio < 1.15 -> the walker-weighted metric replaces q for any further round. Kill = ratio >= 1.3
 or a miss > 2 sigma -> decade-level is not the term; next is configuration-level phi/B (forward walking). Prediction: walker density in -7..-5 below Born
 by >= 2x (60%); ratio 0.7-1.0 (55%). Cost ~0.5 A40-h (n_2 A population, dump walker log|B|^2 per block) + CPU.
TAKEOVER 2026-11-25 19:40 -> check-in 2026-11-26 08:00. Defaults (PI may override): ceiling 10 A40-h; no deletions, no cancelling others' jobs, no
 messages beyond the FN-loop lead, no GitHub push. Plan: STEP 16 (walker histogram, worker) -> CPU walker-weighted first order vs the two paired FN gains.
 Pass -> score STEP 15 and other round-4 candidates with it on CPU; fit + FN-grade the best only if its predicted gain >= 2 sigma (1.6e-5), <= 8 A40-h.
 Kill -> paper design of configuration-level phi/B (forward walking), no GPU.
STEP 16 RESULT (2026-11-26; job 18208066, 0.44 A40-h; runs/j1j2/sign_bad/whist/hist.json, gates i-iv pass, A chain identical to cf_vs_n2 on 250 blocks):
 walker/Born per decade c_d: -7 0.72(17), -6 1.02(17), -5 0.96(7), -4 0.98(7), -3 0.99(7), -2 0.92(6), -1 1.02(7), 0 0.83(7). Walker-weighted first order
 (scratchpad fo_walk.py): n_3 -6.36e-5, CF -9.37e-5, ratio 1.47 (c_d^2: 1.47; Born 1.49). KILL FIRES: decade-level phi/B is not the term; my prediction
 (walkers >= 2x below Born in -7..-5) FAILED.
 DIAGNOSIS: the first-order panel totals have bootstrap sd over 512 origin chains of 2.95e-5 (n_3) and 2.80e-5 (CF), never quoted before.
 Against paired FN: n_3 -6.4(3.0) vs -3.51(79) = 0.9 sigma; CF -9.6(2.8) vs -2.91(1.19) = 2.2 sigma. MY ERROR: STEP 14 called the prediction "4 sigma
 off" and STEP-BACK 8 "miscalibrated" without the estimator's own error. Corrected: the panel metric is mainly NOISY (~55 effective rows, half the
 total on 5-6 flips in decade -3), with a 2.2 sigma low CF realization left unexplained.
 Round 4 on the same footing (grade_r4_boot.py, scratchpad): first-order kept gain of CF_4 = 1.35(1.52)e-5, 90% interval [-1.0, 3.9]e-5. So rule (b)'s
 "predicted below resolution" rests on a proxy with error larger than the resolution. Proxy is not the task: measure round 4 directly.
STEP 17 (takeover, registered 2026-11-26; job 18211780 RUNNING since 02:56, end ~08:25; run dir branched/cf4_vs_cf, code ebf0802 on branch j1j2-cf4grade): branched paired FN, A = CF, B = CF_4 (r4cf/fit/net_8192.pkl sha fcf2dc2b), K 12, M 256, as cf_vs_n2 otherwise.
 sigma ~ 3.36e-5/sqrt 12 = 0.97e-5. Prediction: Delta(CF_4 - CF) = -0.4 to -1.1e-5 (0.3-0.8 x 1.35e-5), 80% |Delta| < 2 sigma. Cost ~5.4 A40-h.
 Pass (gain resolved, Delta < -1.9e-5): round 4 gains, (b) reading wrong -> STEP 15-class refits graded on FN directly. Kill (|Delta| < 2 sigma): rule (b)
 confirmed by measurement, ceiling report stands with the bound Delta > -X (95%). Delta > +1.9e-5: round 4 degrades.

## STEP 17 RESULT (2026-11-26 08:00; job 18211780 COMPLETED, runs/j1j2/sign_bad/branched/cf4_vs_cf/result.json, re-read and recomputed by me): KILL branch, rule (b) confirmed by measurement
- Delta(CF_4 - CF) = -6.4(6.2)e-6 per site, -1.0 sigma (K 12 pairs, error = pair scatter/sqrt 12; sd_pair 2.14e-5, below the 3.36e-5 assumed; lag-1 corr of pairs -0.006). Median -4.8e-6; dropping the lowest pair (k 3, -5.9e-5, within-sigma 3.1e-5, 1.9 sigma of its own) gives -1.6(4.2)e-6.
- Controls: no CONTROL FAILED; BRANCHED_DONE; A=A control on every snapshot. Pairs are branches of one A population, not independent chains (as STEP 14), so no quotable.py verdict.
- Prediction (-0.4 to -1.1e-5, 80% |Delta| < 2 sigma) held. 95% one-sided bound (t, 11 dof): Delta > -1.75e-5.
- CEILING (goal clause b, now measured, not only predicted): along the CF-class copy's own rounds the loop reaches gap 6.7(1.5)e-5/site to sgn(M1) at round 3 (97.9% of the Marshall gap 3.232e-3 closed); round 4 adds -0.6(0.6)e-5, so the gap after round 4 is 6.1(1.6)e-5, and round 4 cannot close more than 1.75e-5 (95%).
- Correction carried into the handoff: the panel first-order gain is noisy (sd ~2.9e-5 per net), not shown to be biased; my STEP 14 "4 sigma" and STEP-BACK 8 "miscalibrated" were wrong. STEP 15 (r4cf_w) stays unrun: its target is the same fixed point.
- Goal status: DONE by clause (b). Closing the angle is the PI's call; I recommend close at 6.1(1.6)e-5/site unless a copy with lower error on the same table is funded (none found at constant cost).

## ADVISOR 2 (Fable, 2026-11-26; runs/j1j2/sign_bad/advisor_ceiling/ADVICE.md, read; PI: "you are being lazy, ask a fable advisor")
- Ceiling real for chained 1.0x refits (85%): the fit cannot lower R on fixed labels (R_3 1.137e-4, R_4 1.164e-4), so G_{k+1} ~ R_k is an identity.
- NOT a ceiling at constant-factor cost: STEP 7 closed the depth-1 gate because requests are deep (median request decade -6). It never used the
  decade as a gate variable. Regret sits on the bulk side (decades -6..-3 carry 82% of R); uncertain neighbours, which set the cost, sit deep.
- Numbers re-run by me (adv_gate4.py gain, adv_preq.py cost; adv_gate.py p_req column is broken, 1 root found, ignore it) [measured, first order, panel, bootstrap over origin chains]:
  | theta, floor D | gain over CF | share of G_4 | panel flips (Neff) | p_req | C/C0 = 1+0.82*142*p_req |
  | 1, none (STEP 7) | 8.83(1.57)e-5 | 0.68 | 910 (51) | 0.0396 | 5.5 |
  | 1, -5 | 5.51(1.52)e-5 | 0.42 | 42 (21) | 0.0012 | 1.14 |
  | 2, -5 | 8.22(1.99)e-5 | 0.63 | 60 (23) | 0.0025 | 1.29 |
  | 2, -6 | 10.63(2.07)e-5 | 0.82 | 167 (37) | 0.0085 | 1.97 |
  STEP 7 row reproduces (p_req 0.040 there). The cost is derived from the G(-5) timing, not timed.

## STEP 18 (2026-11-26): decade-floored depth-1 gate on CF, theta 2, D -5. Lead decision (reversible, ~7 A40-h): run its FN grade.
Rule: S(z) = Marshall * sgn( sum_u W_zu CF(u) ) if |l_CF(z)| < 2 and decade(z) >= -5, else CF(z). It depends on z only, so psi_T stays single-valued.
  This is the C-free label of table_r4_cf (y) on gated rows; depth 1, no recursion.
PAPER CHECK (lead, 2026-11-26): derivation = STEP 7 rule plus a decade floor. The first-order energy change is the sum of -4 p |h| / 64 over gated flips (exact
  for single flips; STEP 7 cross terms 0.2% of linear). Cost C/C0 = 1 + c * 142 * p_req, with c = 0.82 E_L per gated neighbour from the G(-5) timing [derived].
  Known case: the no-floor row reproduces STEP 7 (8.8 vs 8.0e-5 flat on the r3 vs r4 table; p_req 0.0396 vs 0.040). Broken version: the STEP 7 inverted-sign
  gate costs +1.57e-4. Escapes the dead ends: STEP 7 failed on cost, and the floor removes the deep requests; G(-5) (+6.4(3.5)e-6) gated the deep end, this
  gates the bulk side; it is not a fit, so the generalization floor (ADVISOR 2) does not apply. Not covered: FN realization of first-order gains
  (0.30(12) CF, ~0.55 n_3, unexplained); gain rests on 23 effective panel rows. DONE.
DATA CHECK: table above, re-run by me. DONE.
Goal fit: total = CF + one terminal gate (not chained); its cost is 1.29x derived, not 1.0x. Flagged to the PI as outside the literal goal.
Kill test: branched paired FN, A = CF, B = gate(2, -5), K 12, M 256, as cf4_vs_cf; timing probe first.
  Pass: Delta <= -1.5e-5 AND timed C/C0 <= 1.5. Kill: Delta > -1.2e-5 OR timed C/C0 > 2. Between: report; no resubmit without the lead.
  Prediction: Delta = -2.5 to -4.5e-5 (realization 0.30-0.55 of 8.2e-5); P(pass) 50%.
  Pass -> try (2, -6) (10.6e-5 first order, 1.97x) and report the cost-gain frontier to the PI. Kill -> close the angle at 6.1(1.6)e-5/site.

STEP 18 PROBE RESULT (2026-11-26 09:25; job 18213822, runs/j1j2/sign_bad/branched/cfgate_vs_cf/probe/{gate.json,probe_cf.json,probe_cfgate.json}, read by me; code 32b7ee1 on j1j2-cfgate):
- Correctness: gate 1 is 0 mismatches on 60k panel rows (222 gated, 60 of them flips); broken versions fail (inverted 222, no floor 1194); theta 0 equals CF bit for bit.
- COST KILL FIRED as registered: C/C0 = 33.94(49)/14.26(14) = 2.38 > 2 (M 256, 25 timed blocks after 15 warm, cold caches).
- Diagnosis, C/C0 = 1 + c n_g with n_g = gated neighbours per E_L: c = 0.91 measured (0.82 derived, fine); n_g = 25926/17128 = 1.51 measured vs 142*0.0025 = 0.36 derived.
  The term that missed is the request-stream share p_req: 0.0105 on the live FN stream vs 0.0025 from table roots reweighted beta 0.5 -> 1. Gated neighbours flip 28% (7276/25926).
  Untested causes: (i) the table-root reweighting misrepresents the walker's neighbour stream; (ii) a cold chain (40 blocks from X0_B0_0; emix -0.49884, already at the equilibrium value).
- Next (cheap, changes the cost term): a counting probe on the warm cf stream (100 burn blocks), n_g for the whole (theta, D) grid at once from logits cf already computes. ~0.2 A40-h.
  An arm is worth an FN grade if measured C/C0 <= 1.5 and first-order gain >= 4e-5 (ADVISOR 2 table). If none qualifies, the gate route closes at constant-factor cost <= 1.5,
  and the remaining option is the PI accepting ~2.4x for (2, -5).

STEP 18 COUNT RESULT (2026-11-26; job 18214912, branched/cfgate_vs_cf/count/counts.json; code 3b0da93): the cold chain is not the cause. On the warm cf chain (100 burn + 50 counted blocks)
  n_g(2,-5) = 1.435, flat over 10-block groups (1.33-1.56). The derived p_req was 4x low. Frontier, combining measured cost C/C0 = 1 + 0.91 n_g with the ADVISOR 2 first-order gains:
  | theta, D | first-order gain | C/C0 measured |
  | 0.5, -6 | 3.92(0.87)e-5 | 1.47 |  | 0.5, -5 | 2.63(0.83)e-5 | 1.32 |  | 1, -4 | 2.52(1.23)e-5 | 1.34 |
  | 1, -5 | 5.51(1.52)e-5 | 1.64 |  | 2, -4 | 4.53(1.67)e-5 | 1.71 |  | 2, -5 | 8.22(1.99)e-5 | 2.31 |  | 2, -6 | 10.6(2.1)e-5 | 2.87 |
  Slope ~8e-5 first-order gain per unit of extra cost. No cell meets both <= 1.5 and >= 4e-5; the best <= 1.5 cell is (0.5, -6) at 3.9e-5.
LEAD DECISION STEP 18b: the open question is now whether gating realizes in FN at all, because the PI's cost choice (<= 1.5x vs ~2.3x) is worth nothing if it does not.
  Grade the largest-signal arm (2, -5) for realization r = Delta_FN / 8.22e-5, not as a deliverable. Pass Delta <= -1.5e-5 (r >= 0.18); kill Delta > -1.2e-5.
  Prediction -2.5 to -4.5e-5 (r 0.30-0.55), P(pass) 55%. Pass -> the PI chooses the cost and the <= 1.5x arm (0.5, -6) is predicted as r * 3.9e-5. Kill -> the gate route closes
  STEP 18b job 18215513 submitted 2026-11-26T10:11:45+01:00 (launcher wt_cfgate branched_cfgate_vs_cf_a40s24.sbatch, exclude h01g07n2, 24 h, maxsec 82000; run dir runs/j1j2/sign_bad/branched/cfgate_vs_cf)
STEP 18b RESULT (2026-11-27, job 18215513, runs/j1j2/sign_bad/branched/cfgate_vs_cf/result.json, read by me): PASS. Delta(cfgate(2,-5) - cf) = -2.57(0.41)e-5/site, K 12, all 12 pairs negative
 (-1.2 .. -5.5e-5), pair spacing 18 tau_A, lag-1 -0.31, controls A-vs-A 0.0. quotable.py series on the 12 pair series: chains agree chi2/dof 0.42, scatter err 2.65e-4 total = 4.1e-6/site;
 flagged NOT QUOTABLE only for length (100 blocks per pair, no binning plateau); error taken from the 12-pair scatter. r = 0.31(0.05) of the first-order 8.22e-5. Cost: n_g in production 1.48
 (nb_gated/x) -> C/C0 2.35. sigma: 6.1(1.6) -> 3.5(1.7)e-5 if Delta subtracts directly (same cf baseline): 1.7x cut of the 3x goal. (2,-6) predicted r*10.6 = 3.3e-5 at 2.87x.
  STEP 18c (2,-6) job 18231023 submitted 2026-11-26T18:42:47+01:00 (launcher branched_cfgate6_vs_cf_a40s24.sbatch, seed 7103, D -6, exclude h01g07n2, 24 h, maxsec 82000; run dir runs/j1j2/sign_bad/branched/cfgate6_vs_cf)
  STEP 18 H100 check 2026-11-26: Paderborn job 4451345 (express, gpu1008 H100, code da97001 = 268e05f + CFG_* path overrides, input shas match cip): gate_cfgate.py GATE PASS (gate 1 0 mismatches/60000 rows, 222 gated, 60 flips; broken h-inverted 222, floor-removed 1194 mismatches; theta 0 == CF; same numbers as the A40 gate, runs/.../cfgate_vs_cf_h100/gate_timing/gate.json).
  H100 rate: cf A-chain 72.8 s/block at block 10 (M 256, env as gated_prod_h100.sbatch, XLA autotune_level=0) = 12x SLOWER than the cip A40 slice (6.1); job TIMEOUT at 25 min in the cf probe, cfgate and mini-branched not measured. No H100 production (express left ~0.3 H100-h; normal QoS Nov 30). Cause of the slowness not diagnosed.
  inter test-only (2026-11-26 ~19:15): h100nvl (usm-cl-nv01) Dec 4 03:21, h200nvl (kng-cl-nv03) Dec 4 01:04 vs cip 18215513 Nov 27 03:11 / 18231023 05:00: no _nvl replica submitted.
  STEP 18b RESULT 2026-11-27 (job 18215513, cip-cl-h01g05n1, 6.93 h wall = 6.93 A40-h, MaxRSS 2.15 GB; runs/j1j2/sign_bad/branched/cfgate_vs_cf/): K_done 12/12, no CONTROL FAILED, 12/12 A=A controls passed. Delta(cfgate(2,-5) - CF) = -2.566e-5 +- 0.414e-5 per site (scatter of pair Deltas / sqrt 12, sd_pair 1.435e-5; pairs are branches of one A chain, not quotable.py chains). r = 2.566/8.22 = 0.31 (prediction 0.30-0.55). Branch: PASS (Delta <= -1.5e-5). Measured s/block on h01g05n1: A 6.11, pair 15.46 (cf4_vs_cf pair 10.63; assumed upper bound was 20.6). 18231023 (2,-6) still pending.
  STEP 18c RESULT 2026-11-27 (job 18231023, cip-cl-h01g05n1, 17.96 h = 17.96 A40-h, MaxRSS 2.10 GB; runs/j1j2/sign_bad/branched/cfgate6_vs_cf/, seed 7103): K_done 12/12, no CONTROL FAILED. Delta(cfgate(2,-6) - CF) = -2.352e-5 +- 0.787e-5 per site (scatter/sqrt 12, sd_pair 2.72e-5; branches of one A chain). r = 2.352/10.63 = 0.22. Branch: BETWEEN (-3.0e-5 < Delta, Delta <= -1.2e-5): report, no resubmit. Difference to the (2,-5) arm: -2.352 - (-2.566) = +0.21e-5 +- 0.89e-5 (different A chains, seeds 7103/7102): D -6 shows no gain over D -5 within error at 3x the cost of D -5's gate calls. Measured on a node 1.9x slower than the 18b run (A 11.62, pair 41.32 s/block vs 6.11 / 15.46); gated neighbour share of requests 0.0143.
  and the angle closes at 6.1(1.6)e-5/site.

REPORTING LINE (PI decision 2026-11-26, relayed by the amplitude lead): the sign lead reports to "FN-lead: j1j2 lead physicist" (local_4c22bf95-3fd4-4a6c-9ec5-12bb52e46d62), who owns PLAN.md. The former FN-loop lead (local_15c8f868) is now the amplitude lead.

## FN-LEAD QUESTIONS 2026-11-26 (resting-energy account docs/theory/2026-11-26_resting_energy.md; bar is now sigma, the terminal sign copy tax, target ~sigma/3)
(a) CF on its OWN training rows (runs/j1j2/sign_bad/sigma_audit/train_vs_held.{py,json}; table_r3_cf labels, CF logits; estimator as audit_existing grade) [measured]:
  train 1.17M rows: G 1.755e-4, R 6.31e-5, q 0.640, row error 0.018; leak-free 294k rows: q 0.568; panel: q 0.457.
  Train flip miss per decade -12..-6: 0.44 0.43 0.45 0.46 0.47 0.45 0.44 (held-out 0.50-0.67). CF misses ~45% of the flips it was TRAINED on: it underfits, it is not only a generalisation gap.
  Earlier capacity/loss changes at fixed labels (T-GROW, r3 labels): wider W +0.1(1.6)%, grown head G +0.9(1.8)%, bw weight O -1.8(1.6)%, class-balanced Ob breaks keeps;
  train err 0.087-0.106 = held-out 0.098-0.104, train BCE falls while held-out flat. T-CAP8 64x10 vs 64x6: FN 2.2(14)e-5, 1.6 sigma. 12 trained sign classes killed (A48). None gave the net M1's ratios.
(b) The exact one-step sign was never FN-graded everywhere (~143x cost). Nearest: first-order exact C-free over CF -1.14(17)e-4 (flat) / -8.9(1.2)e-5 (|B|^2); G(-5) (s306, deep, variational rule)
  +6.4(3.5)e-6; T-NODE exact sign at d <= -7 on |M1| +8.0(4.1)e-6. STEP 18b (gate on 63% of the first-order stake) is the closest measurement, queued.
(c) Nothing in the records shows a sign error growing over rounds at good amplitude: gaps 5.96e-4, 9.6e-5, 6.7e-5, then round 4 -0.6(0.6)e-5; q falling 0.457 -> 0.104 is G_4 ~ R_3, the rest point.
  Caveat for (1): two exact deep sign steps (G(-5), T-NODE) RAISED the FN energy by ~2 sigma; an exact step is not guaranteed to lower E_FN.
DIAGNOSIS (equation): y(x) = sgn sum_b rho_b(x) Jt_b s(z_b), rho_b = |M1(z_b)/M1(x)| (RBM+PP one-hop ratios). A spins-only CNN must rebuild rho_b; the amplitude side measured that
  exact failure (spins-only ViT retention 0.056 vs ratio-input ratnet 0.73-0.89; STORAGE_PROBLEM ARM H / ratnet). Missing input, not capacity: explains flat train error under width, depth, weights.
PLAN (paper check first, STORAGE_PROBLEM 'RATIO-INPUT SIGN COPY'): s(x) = sgn g(spins, ln rho_b(x), bond type), ratnet-style per-bond MLP + log-domain pooling, trained on the C-free labels.
  Bar for sigma/3: panel R <= 3.8e-5 (q >= 0.82; CF R 1.137e-4 <-> sigma 6.1e-5). Unknowns: (1) cost of rho_b at a requested state (Sherman-Morrison PP + RBM theta updates after the M1(z)
  call FN already pays; expected <= 2x, unmeasured); (2) s(z_b) still emulated from spins, so the ceiling sits below the exact label.
FN-LEAD TAKEOVER TERMS 2026-11-26: budget free (Paderborn + cluster); I decide sizing/placement/resubmission; report only when sigma moves in FN, a kill fires (with diagnosis) or the account breaks.
 Not alone: deleting data, cancelling others' jobs, the paper. kappa term refuted by FN-lead; 'sigma enters once' stands.
PI IDEA (via FN-lead): fit on rows drawn from FN walkers, exact labels. My answer: no change expected in R on costly rows. Walker/Born ~1 per decade (STEP 16) leaves the decade mix as is, and CF
 already misses 45% of the flips on rows it was trained on (sigma_audit), so redrawing rows does not reach the missing-input term. Energy-weighted rows: T-GROW O -1.8(1.6)%; ADVISOR 2 route 2 20%.

## STEP 19 (2026-11-26): is the underfit "gradient uninformative" (FN-lead finding, arXiv:1703.07950 via docs/theory/2026-11-26_literature_sign_copy.md, scout-read)? Rung-2 discriminator.
Label: y = sgn sum_b t_b, t_b = c_b rho_b s_old(z_b) (exact per row). Records checked: B23 (per-bond BondNet INPUTS, 6x6, fails), T-BOND (per-bond surrogate of eps^2, rejected on paper),
 STEP 10 (total field regression, q 0.27). No record fits the per-bond PARTS t_b as targets. Line 2137 (untried): walker-free RBM swap factors per bond as inputs (the RBM part of rho is cheap at z).
Test: linear (ridge) readout of CF's last per-site features at the bond's two sites -> t_b / Lambda (Lambda = sum_b |W_b|) on ACTIVE (antiparallel) bonds, per bond type, fit on train roots,
 R^2 on held-out roots; also each factor separately: |rho_b| part and the sign factor s_old(z_b) u(x). Controls: the same readout from raw local spins (baseline); shuffled targets (R^2 ~ 0).
Prediction (written before any number): held-out R^2 of t_b/Lambda ~0.3 (50% in 0.15-0.45); sign factor lowest (~0.1); CF features beat raw spins by < 0.1.
Reading: R^2 < 0.2 -> parts absent, supports the mechanism -> per-bond-loss fit (STEP 20). R^2 > 0.6 -> parts present, failure is in the summation near threshold -> margin/summation fix,
 not per-bond losses. Between -> per-bond-loss fit still, smaller expected effect.
STEP 19 RESULT (2026-11-26; runs/j1j2/sign_bad/sigma_audit/step19/result.json, read by me; CPU; logit check exact; shuffled controls 0.000):
 held-out-root R^2, J1 / J2:  t_b/Lambda: CF features 0.30 / 0.29, local spins 0.02 / 0.00, FLIP rows -0.08 / 0.17;  |W_b|/Lambda: 0.37 / 0.38 (flip 0.13 / 0.32);
 sign factor nrel(z_b) nrel(x): 0.17 / 0.12 (flip -0.26 / -0.11). 166 flip roots, flip-row R^2 noisy, one split, no error bars.
 Prediction (~0.3 overall, sign factor lowest) held. Reading by the registered lines: overall 'between' (0.3); on the rows that cost energy the parts are ABSENT (R^2 <= 0.17, sign factor
 negative). Supports the mechanism where it matters -> STEP 20, per-bond-loss fit.
## STEP 20 (2026-11-26): per-bond intermediate targets (remedy 1 of the literature note). Paper check: STORAGE_PROBLEM 'PER-BOND TARGETS FOR THE SIGN COPY'.
STEP 20 RESULT (job 18231549, a40-16gb, 1.85 A40-h; runs/j1j2/sign_bad/sigma_audit/step20/result.json read by me; 20k steps, seed 7, one seed): KILL FIRED (P within 0.05 of B),
 but not as designed: B (plain BCE) also reaches train flip miss 0.000 (CF/init 0.238 on 130 train flip roots). Held-out (36 flip roots, +-0.08): flip miss B 0.47, P 0.50, P10 0.50, X 0.53,
 CF 0.50; keeps 0.99 all. Held parts R^2 J1/J2 all rows P 0.66/0.35, P10 0.75/0.59; flip rows P 0.01/0.30, P10 0.09/0.38.
 DIAGNOSIS: the train-root underfit is not an optimisation barrier (arXiv:1703.07950 premise refuted here: BCE alone memorises the composite). The failure is generalisation on flip
 rows: even with the parts as targets, held flip-row parts are not predicted (R^2 <= 0.1 on J1) and held flip miss stays at chance. Per-bond losses closed; remaining levers are the
 input (ratio-input, cost gated on two-swap timing 18230995) or many more flip rows (130 train flip roots here). Not run: second seed (held set too small to resolve < 0.16 anyway).

## STEP 21 (2026-11-26, FN-lead's 6x6 target): store T[s2,chi_6] with psi0^2 wrong weight w < 1.23e-6 (s2's); cycle law N_3 ~ 0.31e-6 + 0.52 w (resting_energy.md (10)).
Data check (scratchpad w66.py; psi0 table stall6, s2 compress6/refresh_17409419, T signdepth; global gauge fixed per sign) [measured]:
 w(s2) 1.227e-6, w(T) 1.159e-7; flips s2 -> T: 500,173 orbits, G+ (T fixes s2) 1.129e-6 on 365,313 orbits, G- (T breaks) 1.8e-8 on 134,860.
 G+ effective n 42 orbits (top 100 carry 50%, top 1000 81%), all in |psi0|^2 decades -14..-10 (per orbit-state); s2 is a computed table, not a network.
 So a stored network copy must reproduce the whole sign to error weight < 1.11e-6 vs T (FN-lead's '~90%').
Prior results at 6x6 (same orbit tables): XL CNN trained on s_G (near-exact, w 8.4e-7): teacher error w_T 1.07e-6 / 1.12e-6 (two seeds, S2a, all errors in the tail);
 1-PP phase 1.72-2.57e-6; two-PP mix 1.41e-6 (errors are seed-specific: seeds share 0.61e-6 of their wrong weight, PLAN_sign l.1008); local-CNN correction -0.7%.
 The XL CNN sits AT the bar. Lever with evidence: seed mixing (errors seed-specific). Prediction: XL fine-tuned on T, one seed: w 1.0-1.3e-6 (50% below 1.23e-6);
 two-seed logit average: w 0.8-1.1e-6 (60% below).
Plan: XL CNN (S2a recipe, sign_s2 code) warm-started from each S2a seed, fine-tuned on T with the S2a sampling (teacher guide samples), plus the 2-seed logit average.
 Grade exactly on all 15.8M orbits: w vs psi0, w_T vs T, missed flips / false flips split (psi0^2 weight and counts). Deliver the best table to the amp lead, w to FN-lead.
 Per-bond-loss arm added only if STEP 20 supports it. Cost <= 4 A40-h (Paderborn express exhausted, normal QoS starts 11-30).

## STEP 22 (2026-11-26, FN-lead request inside STEP 21): 6x6 learning curve of a configuration-only step copy. Is the flip learnable given enough flip rows?
Why: STEP 20's 130 train flip roots cannot separate "not learnable" from "too few rows"; at 6x6 all 500,173 flips of T vs s2 are exact, so the curve is free.
Task: XL CNN (STEP 21 recipe, sl_train.py) predicts F(x) = [T(x) != s2(x)] from spins only; deployed copy = s2 * (1 - 2 F_hat).
 Held-out (fixed, never trained): 4% of flip orbits stratified by p-decade (~20k) + decade-matched keeps x20. Train: n flip orbits (n = 100, 300, 1000, 10k, 100k, all-but-held)
 + decade-matched keeps x20 from the rest. Same steps per arm. Broken control at every n: F shuffled among the training rows (must stay at chance on held).
Report per n: held flip miss (count and p-weighted), held false-flip rate (count, p-weighted), q_held = 1 - R/G on held (p-weighted, 8x8 definition), w and w_T of the deployed copy on all
 15.8M orbits (grade.py; includes memorised train rows), and w_gen = w(s2) - q_held (w(s2) - w(T)) (generalisation-only estimate).
Branches (FN-lead): (a) held miss falls with n and w_gen < 1.23e-6 at some n -> 8x8 remedy = targeted flip-row sampler sized from the crossing n. (b) flat at chance to all rows ->
 configuration-only sign copy of a step closed with this curve; gate/ratio-input is the only route (18b/18c + two-swap timing decide).
Prediction (mine, before data): held count flip miss falls below 0.35 by n = 100k, 55%; q_held > 0.3 at all-but-held, 35%. FN-lead: (b) 60%.
Job 18232344 (array 0-5%3, cip a40-16gb, 40k steps, gate PASS: oracle w = w(T), F_hat=0 w = w(s2), inverted q_held -22); run /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/flipcurve, code runs/j1j2/consol_6x6/flipcurve.
 Held flip p-mass eff n 1.7 orbits: q_held, w_gen noisy; read count miss and AUC.
TWO-SWAP TIMING RESULT (2026-11-27, job 18230995, runs/j1j2/sign_bad/sigma_audit/twoswap_timing/timing.json; gate rel err 1.1e-9, broken 2.1e3): t2/t1 = 57-71 per walker state
 (bs 32-128, A40 slice, 'old' path; 20.9k pairs per walker). Registered bar t2/t1 <= 5.5 -> ungated ratio-input sign copy CLOSED (>= 10x over the bar; 'pack'/'dedup' paths untimed but
 cannot recover 10x: t2 ~ 145 one-swap evaluations by construction). Gated ratio-input is what cfgate already does exactly (exact label at gated neighbours), so it adds nothing.
 Remaining sigma levers: gate frontier (18c (2,-6)), cheaper per-gated-neighbour cost (0.91 per n_g), and STEP 22 (whether a configuration-only copy learns flips with more rows).

## STEP 23 (2026-11-27, FN-lead step back): gate with sgn(M1) fallback, exact one-step sign on gated rows from the adapted amplitude, FN-graded vs sgn(M1). Paper check: STORAGE_PROBLEM
 'GATE WITH sgn(M1) FALLBACK'. Records: T-NODE +8.0(4.1)e-6 and G(-5) +6.4(3.5)e-6 both took the step from |M1| with amplitude-decade gates; the adapted-amplitude step is untried.
 Arms (branched pairs, A = sgn(M1) guide, |M1| amplitude, 18b grader, gate (2,-5) rows): B_R1, B_M1, B_R1-broken. Pass B_R1 <= -1.0e-5; kill B_R1 >= 0 within error. Worker staging.

### STEP 21 RESULT (2026-11-27, sign lead): PASS
The XL-CNN copies of T[s2,χ_6] were trained from scratch on T labels (S2a recipe, 80k steps) and graded exactly on all 15,804,956 orbits.
Jobs 18231692 and 18231693, about 3.8 A40-h.

| arm | w | w_T | missed p | false p | md5 |
|---|---|---|---|---|---|
| seed0 | 6.61e-7 | 5.99e-7 | 1.07e-7 | 4.93e-7 | 361f2943… |
| seed1 | 7.00e-7 | 6.63e-7 | 1.06e-7 | 5.57e-7 | 226a0b1c… |
| avg2 (logit average) | 5.74e-7 | 5.11e-7 | 8.8e-8 | 4.23e-7 | 1a4e9433… |

- The target was w < 1.23e-6, so this passes at about 2.1x below s2. My prediction was 0.8-1.1e-6 for the average, so the result is better than predicted.
- I re-graded avg2 myself with grade.py (T md5 c1187fc6…).
- The table was delivered to the amp lead and w to FN_lead.
- Most of the copy error is false flips, on rows where T and s2 agree.
- Correction (from the amp lead): the stored avg2.npy has the global sign opposite to T and s2, not "T's gauge". w is gauge-fixed, so no energy changes. The amp lead runs a gauge-fixed copy, S_avg2.npy, as arm S.
- Files: /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/signcopy/{seed0,seed1,avg2}.npy, runs/j1j2/consol_6x6/signcopy/result.json.

### STEP 23 staged (2026-11-27): GATE PASS, go given
- Probe: runs/j1j2/sign_bad/branched/step23/probe (job 18236977, gate.json GATE PASS).
- R1: theta_tail sha256 cbeecc75…; its ratios match full evaluation to 6.8e-12.
- Flips on gated states (warm chain, 2463 states): B_M1 1.8%, B_R1 6.0%.
- Cost: 5.0-5.7x an A block, about 11-12 h per arm.
- Launcher: branch j1j2-m1gate db544af, branched_m1gate_a40s24.sbatch. All arms use seed 7102 (paired).
- Next per verdict:
  - B_R1 <= -1.0e-5: pass. Report to FN_lead, then size the move to the deployed loop.
  - B_R1 >= 0 within error: kill. Diagnose with the flip precision on gated rows against the first-order sign, then report to FN_lead.
  - Between: report the Deltas, and paired B_R1 − B_M1, to FN_lead.

### STEP 22 RESULT (2026-11-27, sign lead): mixed. Flips in the decades that carry weight are learnable; deployment fails off the training law.
Job 18232344 (12 arms). Files: /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/flipcurve/curve.md and result.json; threshold sweep in runs/j1j2/consol_6x6/flipcurve/thr_sweep.py.
- Held flip miss by decade, real arms:
  - -13: 16/62 at n=1k, 6/62 at 100k, 2/62 at all-but-held.
  - -12: 0/11 for n >= 10k.
  - Shuffled arms miss 62/62 and 11/11.
- The count miss is flat at 0.95-0.97, so my prediction (< 0.35 by 100k, 55%) failed. Deep decades below -20 dominate the count.
- Threshold sweep (nall and n100k): at tau=2, held false p is 0 and q_held 0.88, but the held flip mass has effective n 1.7. Not quotable.
- Deployed w on all orbits is 0.02-0.4 at every tau. The training had no rows in decades -9 to -4 and keeps capped at 20 per flip, so the net flips heavy configurations it never saw.
- Reading: the barrier is the training law, which needs keeps over the whole p-range. That is a sampler fix, closer to branch (a).
- Superseded as a target: per the cycle result (STORAGE_PROBLEM 'WHY HALVING w'), the next copy should be judged by x or the wall loss, not by w.

### STEP 24 (FN-lead 2026-11-27): walker-law keeps plus flip rows (the PI's idea, sharpened), 6x6
- Paper check: STORAGE_PROBLEM 'WALKER-LAW KEEPS PLUS FLIP ROWS'.
- Pass: deployed w < 1.227e-6 at a threshold fixed on the training rows.
- If it passes: the 8x8 version, with walker/Born keeps plus at least 10k flip roots from a targeted walk (psi^2 times a soft indicator of 1+alpha(E_L-E) <= 0), graded with the branched FN grader against CF and sgn(M1).
- If it fails: report the per-decade false/missed split to FN_lead with a diagnosis.
- The loss weight from the amplitude lead's xpsi0 comes later; do not wait for it.

## OBJECTIVE (PI via FN-lead, 2026-11-27; replaces per-step reporting)
- Goal: an 8x8 sign (stored, gated, or both) whose FN energy is below sgn(M1)'s, at a stated cost.
- The sign lead owns sub-goals, diagnoses, kills, sizing, the metric and the test order.
- The loss-weight/metric question is settled directly with the amp lead (xpsi0).
- Report to FN-lead only in three cases: (1) the objective is met, with the number and path; (2) the whole route is closed, with an equation-level diagnosis; (3) one physics-direction question the records cannot answer.
- The Born-keeps law (STEP 24, then 8x8) and STEP 23 stand as suggestions within this objective.

## Queue (sign)
- Collapse gate, no trained net (FN-lead input; Kairon & Clark arXiv:2609.16308, read by FN-lead, not by me): g(x) = [ln A_R1(x)/A_M1(x) < -c], i.e. where the FN refit suppressed the amplitude marks a wrong sign.
  - Waits on the amp lead's 6x6 check: energy-weighted AUC > 0.9 pass, < 0.7 kill.
  - If it passes, add a collapse-gated arm at 8x8. R1 at all walker neighbours costs about one amp call each, so price it against the CF gate (about 0.91 t0 per gated row).
  - At 8x8 there is no exact sign, so STEP 23's stored R1/M1 can be compared only with first-order labels, not with the truth.
- Chained copies lose accuracy (Wang, He, Lu arXiv:2502.01264, read by FN-lead): CE on |psi|^2 samples reaches 91% after one Lanczos step and 86% after two, because the targets shrink to small differences plus noise.

## STEP 25 (2026-11-27, sign lead): the f_J collapse gate carried to 8x8. Registered, waits on cycle3_gate Gchi
- Input: amp lead's collapse RESULT (STORAGE_PROBLEM 'FN COLLAPSE MARKS THE WRONG SIGNS', collapse/result.json md5 8bf06323): f_J[G_6] flags s2-wrong rows, AUC 0.99993 (psi0^2), 1x cut precision = recall 0.893. Queue condition (AUC > 0.9) met.
- Equation [exact, round_map.fJ_and_VsK]: f_J(x) = ln SK(x) - ln(D(x) + VA(x)), SK = sum_kept |H_xy| A_y/A_x, VA = same over violated bonds, D = H_xx - E'.
  - R1 (one-step exact sign, STEP 23) flips iff VA > SK. The gate flips iff SK < e^{-c}(D + VA). For D > c VA the gate's flips contain R1's.
  - The extra rows (VA < SK < D + VA) agree with their neighbours' signs, but their kept flux cannot hold A_x: wrong domains being drained. R1 sees walls; the gate also sees domain interiors. [derived]
- Risk at 8x8 [derived]: f_J = 0 at the FN fixed point. On a stored amplitude, f_J = sign signal + ((I-P) eps)_x, where eps is the copy error of ln A. c = 0.0088 (set with psi0) sits far below that noise, so c must be set above the right-row f_J spread of the stored amplitude.
- Cost: the STEP 23 arm with one more scalar per gated row (SK and VA are already computed), about 11-12 A40-h per arm.
- Decided by cycle3_gate (amp lead), Gchi vs G6: precision at the matched cut, and chi_6's right-row f_J spread.
  - Gchi N_3 <= 0.80: stage arm B_fJ on the STEP 23 code, with c = 3x the spread, paired to B_M1 (seed 7102). Pass and kill lines as for B_R1.
  - Gchi N_3 >= 0.90: route closed at 6x6, so no 8x8 arm.

### Metric settled (2026-11-27, with the amp lead; xpsi0 job 18239675, runs/j1j2/consol_6x6/xpsi0/result.json)
- x = E_FN[S|psi0|] - E0 (1e-6/site): T 0.152, avg2 0.772, seed0 0.883, seed1 0.938, s2 1.494, C 2.915.
- The static sign cost follows D1 = sum of e*_x over the rows where the copy differs from T: (x - x_T)/D1 is 0.83 for avg2/seed0/seed1, 0.88 for s2, 0.72 for C. So the copy loss is weighted by e*_x, not by psi0^2 and not by bond weight.
- My wall-cost prediction (x(avg2) 1.1-1.6) is killed at 0.772: the copy's errors are not scattered (D3/w 1470 vs 1600). Diagnosis in STORAGE_PROBLEM.
- Open, owned by the amp lead (cycle4_extend): avg2's x predicts N_3 0.64 but the cycle measured 0.901. Their working cause is the round map's speed, not the sign.
- Effect on STEP 24 at 8x8: grade with D1/e* (FN energy), not w. e* needs psi0 at 6x6 only; at 8x8 the grade is the branched FN energy itself.
### STEP 25 input (2026-11-27, cycle3_gate arm results, re-read: armG6/result_arm.json job 18240752, armGchi/result_arm.json job 18240753)
| arm | w of gate sign | N_0 | N_1 | N_2 | N_3 (1e-6) | alpha |
|---|---|---|---|---|---|---|
| G6 (exact s2 chain) | 2.63e-7 | 1.274 | 0.901 | 0.673 | 0.534 | -0.07 to -0.035 |
| Gchi (stored loop) | 2.20e-6 | 2.281 | 2.009 | 1.851 | 1.736 | 0 from round 1 |
- G6 lands inside the amp lead's band (0.45-0.65) and below the 0.665 margin. Gchi fires the registered kill (>= 0.90): its gate sign is 1.8x worse than s2 in w. This is the risk registered in STEP 25: the psi0-set c = 0.0088 sits inside the copy's f_J noise.
- My branch "Gchi >= 0.90, no 8x8 arm" waits on the diagnosis (the amp lead's (a) spread and (b) R1 overlap) before it becomes a kill. The cheap variant is c above chi_6's right-row f_J spread, rerun from the existing chi_6 tables at CPU cost.
### STEP 25 CLOSED (2026-11-27; cycle3_gate/result.json md5 75d0899d, build/result_build.json, re-read)
- Diagnosis: f_J on s2-right rows, unweighted std, is 0.0158 on chi_6's round against 0.0038 on G6. The cut c = 0.0088 sits between the two, so on the stored loop the gate flips noise: Gchi P/R 0.347/0.894, 1.43M flips, N_3 1.736.
- Dominated by R1: R1 flips 0.943 of its rows inside the gate. On chi_6's round from stored pieces only, R1 flips 359,588 rows at P/R 0.991/0.927 (psi0^2) and 0.903/0.602 (D3). Raising c can only trim the gate toward R1, so no c-variant is run.
- The 8x8 rule is R1, which is STEP 23's B_R1 arm (running). The amp lead's 6x6 loop with R1 (registered N_3 0.38-0.52) gives the 6x6 counterpart.
### R1 in the 6x6 loop (2026-11-27, amp lead's cycle5_r1; armR1/result_arm.json md5 55732b2f, re-read)
- Sign: s2 flipped where VA > SK, computed from chi_6 alone. w 0.0998e-6, P/R 0.991/0.927, fixed across rounds.
- N per round (1e-6/site): 0.946, 0.594, 0.448, 0.368. That is N_3 0.368, against exact T 0.373 and s2 0.958, so the 0.665 margin is met.
- So at 6x6 the one-step sign from the round's adapted amplitude reaches the exact sign's energy, and no network copy is needed.
- With M1's own amplitude the same rule gives nothing at 8x8: STEP 23 B_M1 has Delta +0.59(0.84)e-6. The amplitude has to be the adapted one, which is R1, so B_R1 decides.
- Open cost at 8x8: the 6x6 rule is ungated, and ungated R1 costs C/C0 ~ 30 (cost derivation, 11-26). The gate's coverage of R1's flip weight is the next number once B_R1 lands.

### STEP 23 RESULT (2026-11-27): KILL FIRES. Step-back fires: third variant of one mechanism
| arm | job | Delta vs sgn(M1) (1e-6/site) | flips on gated nb |
|---|---|---|---|
| B_R1 | 18237615 | +1.06(0.55) | 5.7% |
| B_M1 | 18237616 | +0.59(0.84) | 1.7% |
| B_R1_broken | 18237617 | +22.3(12.5) | 5.7% (random) |
- All arms: K 12, 12/12 A=A controls, A_series bit-identical. B_R1 - B_M1 = +0.47(1.14). Only 1.02% of neighbour states are gated.
- Per run dir runs/j1j2/sign_bad/branched/step23/*/result.json, re-read by me; the worker's table agrees.
- Mechanism count (point 3): T-NODE +8.0(4.1), G(-5) +6.4(3.5), and now B_R1/B_M1. All three put the exact one-step sign on decade-gated rows (decade(x) = floor((2 ln|psi(x)| - MREF)/ln 10) <= -5) over sgn(M1) or s306, and all three give no gain.
- Diagnosis [derived]: the gain is sum over flipped rows of (fixed - broken) e*-mass (D1 law, 6x6 ratio 0.83).
  - R1's flips are not random: the broken arm with the same count loses 2.2e-5. So on gated rows, fixed mass ~ broken mass, and sgn(M1) carries little error energy there.
  - 18b's -2.57e-5 in the same gate came from CF's own errors, which do sit in low decades. sgn(M1)'s errors evidently do not.
  - The 6x6 success (cycle5_r1, N_3 0.368 = exact) was ungated.
  - [conj, 65%] The deciding term is the gate's location, not R1's quality: sgn(M1)'s error energy lives at decades above -5.
- Next (rung 2, existing data, no FN):
  - 6x6, decade split: s2's wrong e*-mass, and R1's fixed and broken e*-mass, per decade of psi0^2 relative to its psi0^2-weighted median, i.e. the 8x8 MREF convention.
  - Prediction: >= 80% of R1's net gain sits at decades > -5. If instead >= 50% sits at <= -5, the conjecture dies and the 8x8 failure is R1's amplitude quality (amp-lead side).
### STEP 18c RESULT (2026-11-27, job 18231023, runs/j1j2/sign_bad/branched/cfgate6_vs_cf/result.json, re-read): BETWEEN
- Delta(cfgate(2,-6) - CF) = -2.35(0.79)e-5/site, K 12, sd_pair 2.7e-5. One pair is at +33.5e-6, the other eleven are negative. Gated share of neighbour states: 1.42%, against 1.02% at (2,-5).
- This matches 18b (2,-5) at -2.57(0.41)e-5: the difference is +0.2(0.9)e-5. A gate one decade deeper buys nothing measurable, at a larger n_g.
- The cfgate family stays ~3.5e-5 above sgn(M1). The gate-frontier lever is closed: (2,-5) is the best tested gate.
### STEP 24 RESULT (2026-11-27, job 18238142, /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/flipcurve24/curve24.md, re-read): KILL
| arm | tau* | held miss (p) | held false (p) | AUC | w deployed |
|---|---|---|---|---|---|
| n10000_real | -1 | 0.985 | 0.103 | 0.318 | 1.41e-3 |
| n100000_real | 6 | 0.999 | 0.0105 | 0.333 | 1.52e-5 |
| shuffled controls | -2 | 1.0 | 0 | 0.37-0.50 | = s2 |
- The pass line w < w(s2) = 1.2265e-6 is missed by 12x to 1100x. My prediction (pass at 100k, 65%) is wrong.
- Diagnosis: the real arms have AUC 0.32-0.33, BELOW 0.5, so the net ranks held flips under held keeps. False flips sit in p-decades -16..-11, the same decades as the missed flips.
  - [conj, 70%] Generalization from neighbours across the flip wall: a held flip's nearest training rows are keeps one exchange away, and a held keep's are flips.
  - This is the same term as the tfield handoff (2026-11-24, point 2: the copy keeps b and loses -2bF on flips one exchange away). The training law (Born keeps) does not touch that term.
- Closed with it: configuration-only sign copies under any row law (CF, tfield, STEP 22, STEP 24). TRIED_IDEAS row to add.
### STEP-BACK (2026-11-27, after STEP 23/24 kills, decade_split, rounds_split)
1. Verdict: switch. The one-step sign is a function of the amplitude. At 6x6 it reaches the exact sign from the stored loop's chi_6 (N_3 0.368), and one exact adapted round already keeps 74% of that gain.
   At 8x8 the gain is 0 with the R1 refit. So the 8x8 sign gap sits in what the 8x8 amplitude carries, not in a sign rule or a sign copy.
2. The thought that changed it: rounds_split. k=1 keeps 0.74 of the gain and k=0 keeps 0.24, so the sign information is in the adapted amplitude's ratios.
   Separately, every configuration-only copy is dead (CF, tfield, STEP 22, 24: AUC < 0.5 across the flip wall).
3. Next: merge the sign into the amp lead's stored loop at 8x8, applying the R1 rule (VA > SK) to each round's stored amplitude, with no sign copy. Cost = the loop's own cost plus the R1 evaluation on requested rows.
   This is a direction decision, so I put one question to FN_lead.
### FN_lead DECISION (2026-11-27): fold the sign into the stored loop
- The sign inside the loop: R1 on each round's stored amplitude, with no sign copy. The separate sign-copy route is closed.
- No 8x8 loop spend before the amp lead's 6x6 arm C reports N_1 (copied amplitude each round, R1 on the copy).
- My objective: say which of (a) copy, (b) self-consistency, (c) lever holds at 8x8 from existing data, then own the R1 evaluation inside the 8x8 loop.
- Running:
  - diag_ac (8x8, (a)+(c), worker), in runs/j1j2/sign_bad/branched/step23/diag_ac;
  - selfcons_b (6x6, (b), worker), in runs/j1j2/consol_6x6/selfcons_b.
- Pass and kill lines: STORAGE_PROBLEM 'WHY THE 8x8 ONE-STEP SIGN GAINED NOTHING'.
