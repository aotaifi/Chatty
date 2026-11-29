# R1'' fit: Paderborn gpu_h100, default QoS (no --qos), run dir /project/theorie/a/A.Otaifi/runs/j1j2/r1pp_fit/pdb (local, small files) / /scratch/hpc-prf-ppdmrg/hpcalot/chatty_compress6/runs/r1pp_fit_pdb (remote)
Registered: PLAN_pfaffian.md "R1'' REGISTRATION" (lead 2026-11-16 10:35, before any R1'' data).  Launcher ansatz/code/launch_r1pp_pdb.sh (--dry prints the spec diff); sbatch ansatz/code/r1pp_pdb.sbatch; code ansatz/code/trustr/ (staged as codeR1PP).
Question: does R1' plus ONE change, a per-configuration trust region |ln B_theta(z) - ln B_theta0(z)| <= 0.5 on the batch rows x and their K = 2 blocked partners y at every GN step (soft hinge in the GN solve on u = J delta in [e^(-tau-m)-1, e^(tau-m)-1] (tr_logbound, PLAN "HINGE OVERSHOOT DIAGNOSIS"), up to 2 halvings on the actual batch |m| (tr_backtrack 2),
  mu = 1e3 x mean diag of the GN matrix, one re-solve; a candidate with any batch |m| > 0.55 is rejected as 'tr_violate', lam x 4), store more of the target on held-out rows than R1' (full held-out bond f 0.092(24) trimmed;
  -0.09(12) untrimmed on the same rows as this gate)?  Same pool (pool_comb, sha 2141b1e3), warm start (ii) theta_warm_s307 (sha 0b262f6e), spec, seeds, 1500 steps, tail average as R1'.
Spec diff vs R1' (asserted by r1pp_spec.py): tr_tau 0.5, tr_logbound true, tr_backtrack 2, code_sha256 pool_fit.py (trustr); nothing else.
Files: round_1/pool_fit.json (curve, hist with tr_* fields per step, tr: lnB0 sha/sec, probe every 10 steps: max/q999/q99/n>0.55/max by decade on 20000 fixed pool configurations), round_1/progress.txt ([tr] lines every 10 steps),
  round_1/theta_step{150..1350}.npy, round_1/theta_tail.npy (the round's theta: tail average 600..1350 + final), cx_r1.json (done flag + tr summary), run_metadata.txt, watcher_verdict.txt.
  round_1/tr_lnB0.npz (ln|B_theta0| of all 6.37e6 pool configurations, 51 MB) stays on Paderborn scratch (the watcher pulls files < 3 MB only).
STEP 1, automatic (watcher): python3 /project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/r1prime_fit_gate.py /project/theorie/a/A.Otaifi/runs/j1j2/r1pp_fit/pdb
  (done, 1500 steps, L_ho curve, theta_tail sha; its labels say R1p).  Also read cx_r1.json 'tr': steps_penalty_active, steps_tr_violate, max_batch_cand_m, probe_final.
STEP 2, THE REGISTERED GATE (lead's go to launch; CPU, theorie 'small', 16 x 1 core, ~4 core-h, outputs on /scratch/a/A.Otaifi/r1pp_diag_ho):
  sbatch /project/theorie/a/A.Otaifi/runs/j1j2/r1pp_fit/diag_ho/full_ho_r1pp.sbatch     (full held-out evaluation of theta_tail, diag_ho/full_ho.py with the trustr code path)
  python3 /project/theorie/a/A.Otaifi/runs/j1j2/r1pp_fit/diag_ho/r1pp_ho_gate.py --merge   (model-arm check, merge, row check vs R1''s warm evaluation, shard deletion, bond-only and total f, stratified row bootstrap 1000)
  KILL (registered): full held-out bond f < 0.12 -> stop, no grade; diagnose whether the constraint binds the shallow-row directions (tangent overlap of deep and shallow rows).
  Prediction: f_bond ~0.23 (0.267 TR x 0.86), bootstrap sigma ~0.03-0.04.  sigma not below ~0.06 = the heavy tail survives the constraint (a finding).
  Self-test of the gate on R1''s own end theta: f_bond -0.089 +- 0.117, f_total 0.009 +- 0.090 -> KILL (f_total equals R1''s boot_comb_end.json 0.00887).
Branches (the lead decides): gate PASS -> report; the grade (runs/j1j2/r1pp_grade, launch_r1pp_grade.py, LEAD_OK) is the lead's go.  KILL -> report with the per-decade bond f and the tr log; no grade.
  FAILED / TIMEOUT / STALLED / DISAPPEARED or done=false (fit_sec 25000 reached) -> report with the curve; no resubmission without the lead.
Sizing (measured): R1' 7.6 s/step (pdb 4255548, median 7.60).  R1'' adds per step one forward of the 24624 batch configurations, the penalty re-solve (lax.cond: only when violators are predicted) and the probe
  (20000 configurations every 10 steps).  CPU measurement at full size (/scratch/a/A.Otaifi/r1pp_tests/t8_onestep.json, 5 threads, loaded ws1): forward 12.7 ms/config, Jacobian 40.9 ms/config, solve_dir 276 s,
  solve_dir_tr 475 s (with re-solve) -> the additions are +24% of a CPU step; on the H100 9.4 s/step, x1.5 margin 14.1 s/step -> 1500 steps 21200 s < fit_sec 25000; precompute 6.37e6 forwards ~270 s (bound 655 s).
  Projected 4.0 h against --time 08:00:00 (<= half); 6.0 h with the margin.  Memory: --mem 64G host as R1'; GPU +~12 GB for the penalty matrices (R1' ran in 95 GB, fraction 0.92).
DO NOT LAUNCH AS STAGED WITHOUT THE LEAD (worker finding 2026-11-16 12:51): the hinge holds the LINEAR prediction (6x6 test: predicted max |m| after the re-solve 0.48-0.50) but not the actual move.
  8x8 step 1 (t8_onestep.json): unconstrained actual max |m| 1.94 (linear prediction 0.86); constrained actual max 1.00, 6 batch configurations > 0.55 (linear 0.66) -> this step would be rejected.
  6x6 production logic (reject on violation): 5/5 steps rejected, lam at its cap 1.0, held-out unchanged (stall).  The fallback tr_backtrack (n halvings, off by default) is implemented; the probe
  (R1PP_PROBE=1, optionally R1PP_BACKTRACK / R1PP_MU_FAC) measures it on the H100.  Raising mu does not address this: the excess is the non-linearity of ln|B| on predicted-safe rows.
NOT CHECKED: the H100 rate of the trustr step (estimated); off-batch rows (probe set) on the 8x8 model.
