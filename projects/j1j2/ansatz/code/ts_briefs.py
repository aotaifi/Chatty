#!/usr/bin/env python3
"""ts_briefs.py: write RUNS/ARM/ANALYSIS_BRIEF.md for the seven re-staged arms (old one kept as ANALYSIS_BRIEF_1130.md)."""
import os, shutil, re
RUNS = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1'; C = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code'; TS = RUNS + '/ts'
Q = {
 'E1': 'E1 = exact c1-only round under the frozen sign sgn(M1): psi = sgn(M1)|B_0| |1 + alpha (E_L[g] - E)|, g = sgn(M1)|B_0|. 8x8 energy against K (-0.4989382(83), K_theorie/r2) and P0 (-0.4987522(140), P0_theorie/r2, 400 post-burn blocks x 4). Gain G = E(P0) - E(E1); prediction 1.3e-4/site (0.9-1.8e-4, 60%).',
 'S1': 'S1 = stored copy of E1 (s1_8x8_lib.S1Copy, theta = S1/fit_lin_s1/theta_last.npy md5 fc373d91), guide sgn(M1)|B_0| exp(r). 8x8 energy against K and P0 (same references as E1); kept share q = (E(P0) - E(S1))/(E(P0) - E(E1)), prediction 0.93 (0.88-0.98); needs E1 in hand.',
 'EJ4': 'EJ4 = guide sgn(M1)|B_0| exp(4 f_J[B_0]) (c 4.0, f0 1.22, EP -31.920416, mode fix, node -69). 8x8 energy against K and P0; gain G_EJ4 = E(P0) - E(EJ4), prediction 0.6-1.2e-4/site (FN-lead), 0.6-1.0e-4 (amp lead). G <= 6e-5: B_1 kept >= 0.8; G >= 2e-4: kept <= 0.25 and S1_PP decides.',
 'EJ13': 'EJ13 = the same with c = 1.3 (cap 1.586). 8x8 energy against K and P0; gain G_EJ13 = E(P0) - E(EJ13); no prediction registered.',
 'B1': 'B1 = fitted two-PP copy theta_tail.npy (sha256 cbeecc75) graded BARE (c = 0) under sgn(M1), grade_pp.py. 8x8 energy against K and P0; q_B1 = (E_P0 - E_B1)/(E_P0 - E_EJ4). Not a two-swap arm (one lemma call per row: BareM1Sign has no endpoints).',
 'Eb13': 'Eb13 = guide sgn(M1)|B_0| |1 + alpha(E_L[B_0] - E)| exp(1.3 f_J[B_0]) (both factors on the base). 8x8 energy against K and P0 and E(Eb13) - E(E1); prediction -(2-4)e-5 (FN-lead 50%), -(1-3)e-5 (amp lead 50%); KILL: within 1e-5 of E1.',
 'Eb4': 'Eb4 = the same with c = 4. 8x8 energy against K and P0; E(Eb4) - E(E1) and E(Eb4) - E(EJ4); prediction -(2-4)e-5 (FN-lead 50%), -(1-3)e-5 (amp lead 50%); KILL: within 1e-5 of E1.'}
KC = {'E1': 'EB0 two-swap vs E1 and E1 two-swap vs one-swap', 'S1': 's1_check_s1 (head zeroed == P0; hand-set exact weights == E1; broken versions differ)', 'EJ4': 'EJ0 two-swap vs P0, EJ4 two-swap vs one-swap, broken bc_swap differs',
      'EJ13': 'EJ0 two-swap vs P0, EJ13 two-swap vs one-swap', 'B1': 'grade_pp vs grade_bare bit-identity and pad-32 vs unpadded', 'Eb13': 'EB0 two-swap vs E1, EB13 two-swap vs one-swap', 'Eb4': 'EB0 two-swap vs E1, EB4 two-swap vs one-swap'}
for arm, text in Q.items():
    d = f'{RUNS}/{arm}'; b = f'{d}/ANALYSIS_BRIEF.md'
    if os.path.exists(b) and not os.path.exists(f'{d}/ANALYSIS_BRIEF_1130.md'): shutil.copy(b, f'{d}/ANALYSIS_BRIEF_1130.md')
    ser = ' '.join(f'{d}/out/{arm}_{k}/E_mix.npy' for k in range(4))
    kj = f'{TS}/known/ts_known.json' if arm not in ('S1',) else f'{TS}/known/s1_check_s1.json'
    gk = (f'python3 {C}/ts_known_gate.py {arm} {kj}' if arm != 'S1' else
          'python3 -c "import json; r=json.load(open(\'' + kj + '\')); a=r[\'a\'][\'rows\']; b=r[\'b\'][\'rows\']; assert a[\'max_abs_rate\']<=1e-10 and a[\'max_rel_dFN\']<=1e-11 and b[\'max_rel_rate\']<=1e-9 and b[\'max_rel_dFN\']<=1e-9 and r[\'a\'][\'broken_trained_theta_vs_P0\'][\'rows\'][\'max_abs_rate\']>1e-3 and r[\'b\'][\'broken_alpha_flipped_hand_weights\'][\'rows\'][\'max_abs_rate\']>1e-3; print(\'KNOWN CASE S1 a,b,c OK\')"')
    twos = 'grade_pp.py via run_stop.py pp (one-swap rows, --pad_rows 32)' if arm == 'B1' else f'grade_hl.py --mode {"S1 --theta inputs/theta_last.npy" if arm=="S1" else {"Eb13":"EB13","Eb4":"EB4"}.get(arm,arm)} --ratios twoswap --eval_path dedup --tswc 32 --audit 2 --audit_tol 1e-11 --precision f64 via run_stop.py hl'
    open(b, 'w').write(f'''# ANALYSIS_BRIEF {arm} (re-staged 2026-12-01 on the two-swap code, in-run stop; replaces the 11-30 brief, kept as ANALYSIS_BRIEF_1130.md); STAGED, NOT SUBMITTED
Paper check: STORAGE_PROBLEM.md 8x8 ROUND 1, DESIGN + STAGE 1 GO; PLAN.md TWO-SWAP, FINAL + INDEPENDENT GUARD CHECK DONE
Data check: K_theorie/r2 (K pass) and P0_theorie/r2; speed/fn_twoswap timing + known_case_A; ts/known (this staging) DONE
Question: {text} Stage 1 only: 4 independent chains, one per card, in-run stop at 1e-5 per site.
GATE: python3 /project/theorie/a/A.Otaifi/tools/quotable.py series {ser} --name "E_mix/site {arm} (8x8 stage 1, two-swap)"
GATE: test $(grep -c " rc=0 " {d}/out/grade_done.txt) -eq 4
GATE: {gk}
GATE: python3 {C}/s1_analyze.py {arm} {d}
WALLTIME: 02:00:00
BINARY: /project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python efeccac4e714
STORAGE: 0.02 GB, 70 files (on /project/theorie/a/A.Otaifi/runs/j1j2: ~1.3 MB per chain at 240 blocks incl. gpu_util.csv, 4 chains + .d dirs + slurm out; K r2 measured 0.4 MB per 85-block chain; /scratch is at 96.6% so nothing goes there)
Code: snapshot {TS}/code (sha256 in {TS}/sha256.txt; = main at the commit named in the report + run_stop.py, ts_known_cases.py); walker {twos}; f64, JAX_DEFAULT_MATMUL_PRECISION=highest, NVIDIA_TF32_OVERRIDE=0, no f32.
Chains: 4 x (burn 20 + up to 220 post-burn) blocks, M 256, dtau 0.1, seeds see chains_{arm}.txt (disjoint from every earlier seed, all < 1000), starts X0_{arm}_k (x0_build logs: no configuration shared with any other start). One chain per card; Paderborn H100 job array (launch/grade_ts_pdb.sbatch ARM, --array=0-3, --qos=express_hpcalot --time=02:00:00), fallback theorie A40 (launch/grade_ts_a40.sbatch ARM k, --time=06:45:00).
Stop: stop_rule.FNStop via run_stop.py (speed/fn_twoswap/B/stop_check.py is the same rule): bar 1e-5 per site on err = max(chain scatter of the 4 chain means, combined blocking error), floor 65 post-burn blocks, checked every 5 blocks, 2 consecutive checks, no first/second-half drift above 3 sigma; decided on the common prefix of the 4 chains; ceiling 240 blocks total. STOP_REASON line (bar reached | ceiling | maxsec | abort) in each chain's progress.txt, log and out/{arm}_k/stop.json.
Sizing (maxsec must exceed ceiling x s/block with margin; the 11-30 K maxsec 5700 cut chains at 38 of 115 blocks): H100 maxsec 4800 s vs 240 x 10 s = 2400 s (one-swap record figure; two-swap on H100 not assumed faster) = 2.0x; walltime 7200 s = maxsec + 2400 s for init/compile. A40 maxsec 21600 s vs 240 x 70 s = 16800 s (two-swap {'K 67.6 s/block; mode factors 1.00-1.03 from known_case_A'} ) = 1.29x; walltime 24300 s. Measured H100 two-swap block times: ts/probe (job 4535154), see report.
Known case on the new code: {KC[arm]}; gate line above, json in {TS}/known.
Error: chain scatter of the 4 chain means (3 dof, t_3 = 3.18); quotable.py series is the quoted verdict if QUOTABLE (post-burn blocks >= 32 per chain), else NOT QUOTABLE and the number goes out labelled as chain scatter only. The gaps G, q read P0 and E1 under {RUNS}/P0/out and {RUNS}/E1/out via s1_analyze: P0 data are in P0_theorie/r2/out (not under P0/out), so the lead states which P0 to use.
NEXT (any gate verdict, STOP_REASON bar reached or ceiling): report to the amplitude lead; launch nothing else. A ceiling stop means err > 1e-5 at 240 blocks: report err and the blocks it would need, do not extend.
NEXT (NaN/abort, maxsec truncation, STALLED, FAILED, TIMEOUT, el_max heavy tail): a finding for the lead, no resubmission.
''')
print('briefs written')
