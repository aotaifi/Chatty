# Copy loss law q_pred = 1 - eps^2 against the stored 6x6 rounds (existing data only, 2026-12-07)

Step: FN-lead brief 2026-12-07, existing files only (no jobs, no training). Nothing committed. Code (read-only, in git tree, uncommitted): ansatz/code/copy_loss_law_{records,dnorm,doc}.py. SP = STORAGE_PROBLEM.md, RE = docs/theory/2026-11-26_resting_energy.md. All run paths are under /scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ unless stated.

## Verdict (registered lines applied literally)

- Usable rounds: 20 (12 amplitude-network rounds with Born-weighted held-out loss, 7 cubic-fit rounds with D-norm cross-validated error, 1 ratnet round). Not usable: C9 (5 rounds), S58 arm R rounds 4 and 5 (reasons in the section below).
- KILL line (Spearman rank correlation of q_pred vs q_k < 0.5): rank correlation 0.839 on all 20 usable rounds, so KILL does NOT fire. Sub-sets: amplitude networks 0.797 (n=12), cubic fits 0.964 (n=7).
- PASS line (|q_pred - q_k| <= 0.15 on at least 3 of 4 rounds with q_k > 0.3): 14 usable rounds have q_k > 0.3 (the line names 4); 11 of 14 are within 0.15 (79%, above the 75% that 3 of 4 means). Misses: r0_shared, s2_r0, B_r4. Read as a count (>= 3) it is trivially met; read as a fraction (>= 75%) it is met. VERDICT: PASS on the fraction reading and on the count reading, KILL not fired.
- Not independent: the three S51 learners and arm B round 2 are four fits of one round (same step); arm B and arm R round 3 share one step; c6k round 0 and round-1 fits are shared by the m=1 arms. The 20 rows come from 11 distinct (start, target) steps.
- Weights matter for the absolute line, not for the ranking (sensitivity, same data): for the 12 amplitude-network rounds, q_pred from the D-norm ratio (on-file eps2_direct, all rows not held out, times D_UU/D(s), D(s) formed by me) has Spearman 0.818 with q_k, but only 0 of 6 rounds with q_k > 0.3 within 0.15 (c6k 'all' rounds: q_pred 0.40-0.53 against 0.74-0.96, an underestimate of 0.2-0.5). So the PASS line holds under the Born-weighted held-out error and fails under the D-norm all-rows error for the same networks; the KILL line is not fired under either. The verdict above uses each round's own held-out quantity with its own weights, as briefed.

## What each quantity is

- q_k: kept share of the exact round's gain, q_k = (N(chi_k) - N(chi_{k+1})) / (N(chi_k) - N(T_{k+1})), N = FN grade (sign S_R1 for the c6 chains, s2 for S51/S58), chi_{k+1} the copy, T_{k+1} the exact round from chi_k. Same in every chain here. N values from round_map.json (N_start of the next map = N(copy), N_out = N(T)) and from the records; the records print q_k for S114 (0.731/0.958/0.778 ...), S51 (0.320/0.591/0.747), S58 (0.77/0.51/0.04), C9 (c = loss ratio, not q); the other q_k are derived by me from the stored N values with this formula and marked.
- Amplitude-network rounds (C2/c6k): on file is `final_val_loss` in nn.json and the fit.log line "FINAL weighted loss ... val": mean squared error of ln|chi_{k+1}| - ln|T_{k+1}| over a random 10% holdout of the representatives (rng 2), weights w = n * p_out^2 (n orbit size, p_out the Born amplitude of the exact round T_{k+1}, sum w = 1). It is a squared log-amplitude error, not an rms. I recomputed it from the stored tables and it reproduces the file to 1e-15 relative for all 12 fits (known case). The step on file: none (nn.json holds only D_UU, the D-norm of U = ln T - ln B for the base B, which is not the step after round 0). Step rms formed by me from the stored tables: s = ln T_{k+1} - ln chi_k, same holdout, same weights, uncentred (centred gives the same to 3 digits). eps_k^2 = V_err / V_step.
- Cubic fits (S51, S58): on file is eps2_cv in fit.json, the cross-validated D-norm error of the fit, eps2_cv = D(f - U)/D(U) with D(v) = sum over blocked bonds w (v_x - v_y)^2, w = n 0.5 HW p_x p_y (dnorm_lib.py), U = ln T - ln B the cumulative target from the base B (A_0), NOT the step. Step D-norm formed by me from the stored tables with dnorm_lib's own bond set: D(s), s = ln T - ln chi_k; check: my D(U) reproduces the fit's D_UU on file to 1e-15 for every row. eps_k^2 = eps2_cv * D_UU / D(s).
- ratnet round 1: on file is the held-out loss L_ho of lin_s1 (cx_t1s.json fit.curve): 1.1428e-2 at step 0, 1.885e-4 at step 55000 (a sampled bond-ratio loss on a 4096-row held-out batch; same weights both times). ratnet_lib.py:15 initialises the output layer to 0 (r = 0 at step 0), so L_ho(0) is the loss of the unfitted copy = the step in that loss; eps^2 = L_ho(55000)/L_ho(0) (one held-out evaluation; the last three evaluations 1.97e-4, 2.12e-4, 1.88e-4 scatter by 5%). Assumes the loss is quadratic in the error (not checked).

## Table 1: amplitude-network rounds (weights: n p_out^2, held-out 10%; err rms = sqrt(val loss on file))

| chain | round | q_k | held-out err rms (on file: val loss) | step rms (formed from tables) | eps^2 | q_pred | abs diff | D-norm sensitivity: eps^2 / q_pred (eps2_direct, all rows) | source |
|---|---|---|---|---|---|---|---|---|---|
| C2 fit (shared by c6k all/m1 s0,s1 and C2 s1) | 0 | 0.731 | 1.132e-03 (1.2825e-06) | 1.533e-02 | 0.0055 | 0.995 | 0.263 | 0.031 / 0.969 | cycle6f_store/map0 (T_1, p_out), c6_c2/C2/fit/{nn.json,tables/t_R.npy}; SP l.2394 (C2 RESULT), l.2415; S114 q_0 in SP l.2736 |
| C2 seed 2 (cycle6c2s2_store) | 0 | 0.713 | 1.174e-03 (1.3788e-06) | 1.533e-02 | 0.0059 | 0.994 | 0.281 | 0.032 / 0.968 | cycle6c2s2_store/fit0/fit/nn.json; SP l.2503 (seed 2) |
| C2 seed 1 (cycle6c2_store) | 1 | -0.250 | 1.609e-03 (2.5887e-06) | 1.310e-03 | 1.5093 | -0.509 | 0.259 | 1.362 / -0.362 | cycle6c2_store/{fit1/fit/nn.json,map1}; SP l.2415 (ARM C2, RESULT); RE l.311 |
| C2 seed 1 | 2 | -0.233 | 1.609e-03 (2.5881e-06) | 1.514e-03 | 1.1295 | -0.129 | 0.103 | 0.840 / 0.160 | cycle6c2_store/{fit2/fit/nn.json,map2}; SP l.2415 |
| C2 seed 2 | 1 | -0.280 | 1.646e-03 (2.7084e-06) | 1.343e-03 | 1.5016 | -0.502 | 0.222 | 1.319 / -0.319 | cycle6c2s2_store/{fit1/fit/nn.json,map1}; SP l.2503 |
| C2 seed 2 | 2 | -0.118 | 1.591e-03 (2.5309e-06) | 1.534e-03 | 1.0753 | -0.075 | 0.043 | 0.704 / 0.296 | cycle6c2s2_store/{fit2/fit/nn.json,map2}; SP l.2503 |
| c6k all s0 (= m=1 s0 round 1) | 1 | 0.958 | 5.419e-04 (2.9362e-07) | 1.310e-03 | 0.1712 | 0.829 | 0.129 | 0.473 / 0.527 | c6_carry/CARRY/fit/nn.json (= c6k_all_s0/fit1, c6k_m1_s0/fit1), cycle6c2_store/map1; SP l.2736; RE l.472 |
| c6k all s0 | 2 | 0.778 | 4.507e-04 (2.0309e-07) | 1.035e-03 | 0.1895 | 0.810 | 0.032 | 0.571 / 0.429 | c6k_all_s0/{fit2/fit/nn.json,map2}; SP l.2736 |
| c6k all s1 (= m=1 s1 round 1) | 1 | 0.904 | 5.997e-04 (3.5967e-07) | 1.310e-03 | 0.2097 | 0.790 | 0.114 | 0.493 / 0.507 | c6k_all_s1/fit1/fit/nn.json (= c6k_m1_s1/fit1), cycle6c2_store/map1; SP l.2736 |
| c6k all s1 | 2 | 0.737 | 4.548e-04 (2.0686e-07) | 1.034e-03 | 0.1936 | 0.806 | 0.070 | 0.601 / 0.399 | c6k_all_s1/{fit2/fit/nn.json,map2}; SP l.2736 |
| c6k m=1 s0 | 2 | -0.776 | 1.428e-03 (2.0400e-06) | 1.035e-03 | 1.9039 | -0.904 | 0.128 | 2.337 / -1.337 | c6k_m1_s0/fit2/fit/nn.json, c6k_all_s0/map2; SP l.2736 |
| c6k m=1 s1 | 2 | -0.723 | 1.461e-03 (2.1359e-06) | 1.034e-03 | 1.9993 | -0.999 | 0.276 | 2.370 / -1.370 | c6k_m1_s1/fit2/fit/nn.json, c6k_all_s1/map2; SP l.2736 |

## Table 2: cubic-fit and ratnet rounds (weights: D-norm bond weights / the learner's own loss)

| round | q_k | held-out error on file | step norm (formed) | eps^2 | q_pred | abs diff | source |
|---|---|---|---|---|---|---|---|
| S51 cubic L1 (round 2, chi_1 = ratnet lin_s1) | 0.320 | eps2_cv 0.2726 (D-norm, cross-validated, vs cumulative U; D_UU 2.7845e-03) | D(s) 9.8304e-04 | 0.7723 | 0.228 | 0.092 | SP l.1039; round2/moments/{fit,grade}.json; chi_1 ratnet/lin_s1/la_table.npy, T_2 round2/teacher/lA_next.npy, p rangelimit_6x6/rounds23/p_2.npy |
| S51 cubic L2 | 0.591 | eps2_cv 0.1806 (D-norm, cross-validated, vs cumulative U; D_UU 2.7845e-03) | D(s) 9.8304e-04 | 0.5116 | 0.488 | 0.103 | same |
| S51 cubic L2+ (exact r_1*) | 0.747 | eps2_cv 0.1266 (D-norm, cross-validated, vs cumulative U; D_UU 2.7845e-03) | D(s) 9.8304e-04 | 0.3587 | 0.641 | 0.106 | same |
| S58 arm B, round 2 (ref2hop/B/r2fit) | 0.889 | eps2_cv 0.0036 (D-norm, cross-validated, vs cumulative U; D_UU 2.7845e-03) | D(s) 9.8304e-04 | 0.0103 | 0.990 | 0.101 | SP l.1173; ref2hop/B/r2fit/{fit,grade}.json; grade log q2 = 0.8886 |
| S58 arm B, round 3 (B/r3fit) | 0.467 | eps2_cv 0.0387 (D-norm, cross-validated, vs cumulative U; D_UU 3.3791e-03) | D(s) 2.8342e-04 | 0.4609 | 0.539 | 0.072 | SP l.1173; ref2hop/B/r3fit, B/map3 |
| S58 arm R, round 3 (R/r3fit) | 0.770 | eps2_cv 0.0153 (D-norm, cross-validated, vs cumulative U; D_UU 3.3791e-03) | D(s) 2.8342e-04 | 0.1825 | 0.818 | 0.048 | SP l.1173/1179; ref2hop/R/r3fit/{fit,grade}.json (step from B/map3, B/r2fit) |
| S58 arm B, round 4 (B4/r4fit) | 0.313 | eps2_cv 0.0383 (D-norm, cross-validated, vs cumulative U; D_UU 3.5958e-03) | D(s) 1.4433e-04 | 0.9531 | 0.047 | 0.266 | SP l.1173; ref2hop/B4/r4fit, B4/map4 |
| S58 ratnet lin_s1, round 1 | 0.896 (retention_N, grade.log) | L_ho 1.885e-4 (bond-ratio loss, held-out batch) | L_ho(0) 1.1428e-2 | 0.0165 | 0.984 | 0.088 | ratnet/lin_s1/cx_t1s.json fit.curve; SP l.1039 context (lin_s1 0.894/0.8956) |

Controls (broken versions, left out of the correlation): S51 shuffled L2+ eps2_cv 1.0010, q_2 -4.01 (grade.json); S51 shuffled L1 eps2_cv 1.0005 (no grade); S58 Rs round 3 (l' shuffled) eps2_cv 0.0386, N 2.4318e-6 = arm B, q = 0.467 (same step as arm B round 3, so eps^2 0.4609, q_pred 0.539).

## Rounds with an exact grade where eps_k^2 cannot be formed, and why (not filled in)

- S58 arm R round 4 (q 0.51) and round 5 (q 0.04): eps2_cv is on file (0.014610 and 0.024309, D_UU 0.003611 and 0.003940, ref2hop/R/r4fit/fit.json, R5/r5fit/fit.json) but both are relative to the cumulative U, and the step needs chi_3^R, chi_4^R and T_4^R, T_5^R: R/r3fit/tables, R/r4fit/tables, R/map4/lA_next.npy, R5/map5/lA_next.npy were deleted on 2026-12-01 (README_DELETED_20261201b.txt in each). These are the two rounds where the law is most at risk (q falls to 0.04); the SP record itself (l.1183 DIAGNOSIS) says the D-norm residual stayed 4.7e-5/4.9e-5/8.7e-5 while the grade collapsed.
- C9 (O2b, compress6, 5 rounds, q_k = 1 - tax/gain from cx_o2b.json: 0.614, 0.353, 0.222, 0.0025, 0.123; E_FN 2.369e-5 -> 1.412e-5 -> 1.088e-5 -> 9.262e-6 -> 9.247e-6 -> 8.423e-6; runs/compress6/runs/o2b_17431886/cx_o2b.json, progress.txt, delta_today.md l.46-48). On file per round: rms_heldout by probability decade of the error ln a_copy - ln phi* (count-weighted within each decade, e.g. -11: 0.0486, 0.0545, 0.0533, 0.0587, 0.0548) and bond_error_total (0.0522, 0.0560, 0.0549, 0.0600, 0.0566; Born-like bond weights, all rows, not held out). No step rms is on file, and the step tables (round_k/target_la.npy, la_table.npy) are deleted (README_DELETED_20261201b.txt). The nearest thing, rms_T0, is the error again with |phi*|^2 weights, not the step. eps_k^2 not formed.
- S109 and S114 rounds 3 (chi_3 -> chi_4): not run (no fit exists; map3 only).

## Reading, with what it does and does not show

- Rounds with q_k < 0 (the copy makes the chain worse): 6 rounds, eps^2 from 1.08 to 2.00, q_pred < 0 in 6 of them, q_pred - q_k from -0.28 to +0.10. The rank correlation is partly carried by this two-cluster structure (eps^2 ~ 1-2 against eps^2 ~ 0.2-0.5). Within the q_k > 0.3 rounds alone it is shown next.
- One fit per distinct step (first listed, n=11): Spearman 0.936.
- Spearman within q_k > 0.3 only (n=14): 0.538.
- Systematic misses: round 0 of the C2 fit (q_0 0.731, 0.713; eps^2 0.0055, 0.0059, q_pred 0.995): the step there is the whole first round from the base (step rms 1.5e-2 against 1.0e-3 to 1.5e-3 for every later round), dominated by a smooth part the net copies well while the FN loss is not; and S58 arm B round 4 (q 0.313, q_pred 0.047). q_pred exceeds q_k in 10 of 20 rounds, as the RE l.890 bound says it may (it is an upper bound only for errors no rougher than the step).
- Weights: the NN rounds were fitted and held out under n p_out^2, so that is the matched pair (Table 1, left); the D-norm column uses on-file all-row D-norm errors and is a sensitivity only. I did not choose between them after seeing the result; the verdict uses the briefed rule (held-out, same weights) and says what the other weighting does.
