# R1'' SHORT GPU PROBE (NOT the R1'' fit): 60 steps of the trustr fit, tr_tau 0.5, tr_logbound True, tr_backtrack 2, Paderborn gpu_h100, default QoS
Run dir (local) /project/theorie/a/A.Otaifi/runs/j1j2/r1pp_fit/probe ; remote /scratch/hpc-prf-ppdmrg/hpcalot/chatty_compress6/runs/r1pp_probe_pdb ; launcher: R1PP_PROBE=1 ansatz/code/launch_r1pp_pdb.sh [--dry|--test|--submit] (LEAD_OK in the probe dir).
Pre-approval: lead board 2026-11-16 13:00, on two CPU conditions: (1) row-wise kill test of m = ln|1 + Jd| (every 8x8 step-1 row with |m| > 0.3 within 0.05), (2) the full-size 8x8 step with tr_logbound has max actual |m| <= 0.6.
Question (PLAN_pfaffian.md "HINGE OVERSHOOT DIAGNOSIS"): with the bound on u = J delta in [e^(-tau-m) - 1, e^(tau-m) - 1] (soft hinge, mu = 1e3 x mean diag of the GN matrix), backtracking (up to 2 halvings) and the
  reject rule on the actual batch |m| <= 0.55: does the constrained fit (a) keep the actual |m| <= 0.6 on the batch and on the 20k off-batch probe set, and (b) still take steps (no stall) and lower the copy loss as R1' did over its first 60 steps?
  It also measures the H100 s/step with backtracking and the ln|B_theta0| precompute time, which replace the fit's estimated sizing.
Spec: the R1'' spec (tr_tau 0.5, tr_logbound true, tr_backtrack 2) + max_steps 60, save_theta_at [], tail_avg_steps [] (r1pp_spec.py --probe).  Same pool, start, seeds as R1'.
Projected wall: precompute ~270 s (bound 655 s) + compile ~120 s + 60 x (9.4 s + up to 2 backtracking forwards of ~1.1 s each, so <= 11.6 s) + probe-set and held-out evaluations ~60 s = ~1150 s (0.32 h); --time 01:00:00 (3.1x).
Files: round_1/pool_fit.json (hist with tr_* per step incl. tr_bt, tr_cand0_max_m; curve; tr.probe every 10 steps), round_1/progress.txt ([tr] lines every 10 steps), cx_r1.json, run_metadata.txt.
Gate command (json only): python3 /project/theorie/a/A.Otaifi/runs/j1j2/r1pp_fit/r1pp_probe_readout.py /project/theorie/a/A.Otaifi/runs/j1j2/r1pp_fit/probe
  It prints the per-step batch max/q999 of the actual |m|, the probe-set max/q999/q99 at steps 0, 10..60 and the slope of q999 over steps 30..60, the accepted-step fraction, the copy-loss curves against
  R1''s first 60 steps, the median s/step over steps 10..60 with the backtracked share, and 1500 x rate against fit_sec/1.2 = 20833 s and --time/1.2 = 24000 s.
  VERDICT: STALL (accepted fraction < 0.3, or 0 over the last 30 steps: a constrained fit that stalls is a failure) / BOUND EXCEEDED (accepted-step batch max |m| > 0.6 or probe-set max > 0.6 at step 60) / OK.
Branches (the lead decides; the worker reports the readout to the coordinator and does NOT submit the fit): OK -> the lead decides on the R1'' fit (LEAD_OK in r1pp_fit/pdb).
  STALL or BOUND EXCEEDED -> report with the numbers.  FAILED / TIMEOUT / STALLED / DISAPPEARED -> report, no resubmission.
