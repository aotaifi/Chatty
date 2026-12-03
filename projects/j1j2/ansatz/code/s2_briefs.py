#!/usr/bin/env python3
"""s2_briefs.py: writes ANALYSIS_BRIEF.md of the round-2 run dir (root) and of probe/consts/targets/fit/PSI1/PSI2 (job briefs: GATE lines, WALLTIME, BINARY, STORAGE).  Registered lines copied verbatim from STORAGE_PROBLEM.md."""
import os, re
P = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2'; L = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_exp1_r2'; C = f'{P}/ansatz/code'; T = '/project/theorie/a/A.Otaifi/tools'
BIN = 'BINARY: /project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python efeccac4e714'
txt = open(f'{P}/STORAGE_PROBLEM.md').read().split('\n'); i0 = max(i for i, l in enumerate(txt) if 'EXPERIMENT 1, ROUND-2 GATE FROM M1' in l); reg = '\n'.join(txt[i0:i0 + 13]).rstrip()
assert 'Paper check' in reg and 'Data check' in reg
rho = lambda arm: ' '.join(f'{L}/{arm}/out/{arm}_{k}/E_mix.npy' for k in range(8))
QA = lambda arm: f'GATE: python3 {T}/quotable.py series {rho(arm)} --name "E_mix/site {arm} (8x8 round 2, two-swap f64, 8 chains)"'
CD = f'GATE: test $(grep -c " rc=0 " {L}/%s/out/grade_done.txt) -eq 8'
def w(d, s): os.makedirs(f'{L}/{d}' if d else L, exist_ok=True); open(f'{L}/{d}/ANALYSIS_BRIEF.md' if d else f'{L}/ANALYSIS_BRIEF.md', 'w').write(s)
w('', f"""# ANALYSIS_BRIEF ROUND-2 GATE FROM M1 (8x8, base-input class psi_k = B_0 exp(net_k(spins, B_0 one-hop ratios))): campaign brief; STAGED, NOT SUBMITTED; job briefs in consts/ targets/ fit/ PSI1/ PSI2/ (probe*/ are timing probes already run)
Registered text, verbatim from STORAGE_PROBLEM.md:
{reg}

Question: does psi_2 (net_2 fitted to ln|psi_1/B_0| + ln|u_2|, u_2 = 1 + alpha_2 (E_L[psi_1] - E_2)) lie below psi_1 in the bare FN energy by > 3 sigma_diff?  Paired chains (chain k of both arms: same seed 3101+k, same X0_pair_k), 8 pairs, 260 post-burn blocks each (N = 2080 per arm), two-swap f64 mode S1, fixed length.
Job order: consts -> (targets) -> fit -> PSI2; PSI1 needs nothing.  Parallel: consts, targets and PSI1 (8 H100) together; fit after consts + targets; PSI2 after the fit.  All Paderborn H100, QoS express_hpcalot (FN-lead 12-03), through ansatz/code/s2_submit.sh JOB.
Files: PSI1/out/PSI1_k/E_mix.npy and PSI2/out/PSI2_k/E_mix.npy (k = 0..7), fit/out/{{fit_result.json, c2_all.npz, theta_last.npy}}, consts/out/consts.json, targets/out/{{EL1,r1x,lnBre,nanti,chunk_audit_err}}.npy.
GATE lines (run by job_finish.sh of the last job, PSI2; the pair readout s2_analyze.py prints them all):
{QA('PSI1')}
{QA('PSI2')}
GATE: python3 {C}/s2_analyze.py {L}
GATE: python3 {C}/s2_terms.py {L}
Readout (s2_analyze.py): per arm E/site +- err_done = max(err95 tail-aware, pair scatter), quotable.py verdict, TAIL MAD per chain (reference 23); difference gain = E(PSI1) - E(PSI2) with sigma_diff = max(unpaired quadrature, paired block-difference error) and the block correlation rho; VERDICT_EXP1_R2 PASS (gain > 3 sigma_diff) | KILL (resolved gain < 1e-5, needs sigma_diff <= 1e-5) | BETWEEN | UNRESOLVED.
Registered prediction: stored gain = exact round-2 gain (0.4-1.1e-4) minus copy loss (<= 3e-5): 0.1-1.0e-4, central 0.5e-4 [conj 45%].  NOT QUOTABLE series (< ~220 samples per chain, S1 got the same) are stated as chain scatter only.
TERMS TO READ ON A MISS (s2_terms.py, both recorded whatever the verdict): (1) held-out fit error of round 2 against round 1's (copy loss up): fit/out/fit_result.json rms_w_ho vs stage-1 fit_lin_s1 (0.0062 against target rms 0.0497, ratio 0.125), same rows and weights; (2) pool estimate of the exact round-2 gain (gain down): G_1 x <(ln|u_2|)^2>_W / <(ln|u_1|)^2>_W with G_1 = 9.524e-5, and the p = 1 Ritz gain of psi_1's own moments vs M1's.
Paper check: STORAGE_PROBLEM.md blocks 'EXPERIMENT 1, ROUND-2 GATE FROM M1 (BASE-INPUT CLASS): REGISTERED' and 'BASE-INPUT COPY CLASS psi_k = B_0 exp(net_k(x, r_B0(x))): RECORDS' (reach: B_0 one hop at every k, E_L[psi_k] two hops).
Data check: STORAGE l.3497 (S1 q = 1.03(25)); S159 (stage-1 S1 arm: sd per block 2.85e-4, tau 0.5, kurtosis 21, err95 1.07e-5 at N = 880, tail MAD 11-23); 'K BASELINE 8x8: RESULT'; S166 (bulk |u| +-5%); known cases of this staging: probe2/out/check8.json, probe3/out/consts_known.json, the 6x6 builder known case (s2_known_6x6.py json).
NEXT (VERDICT_EXP1_R2 PASS): report; the controls (trained-on-M1 and enlarged class by SR, same H100-h) run only then, on the lead's word.  KILL: report; the loop rests after one round at 8x8.  BETWEEN / UNRESOLVED: report the gain, sigma_diff, rho and the terms; no extension.  Any arm NOT QUOTABLE, a tail beyond 23 MAD or a FAILED chain: report which; no resubmission.
WALLTIME: 01:10:00 (per grade task)
{BIN}
STORAGE: 0.3 GB, 300 files total (grade chains 2 x 8 x ~12 files; blocks.npz are not synced back)
""")
w('consts', f"""# ANALYSIS_BRIEF constants of psi_1 (the S1 guide): alpha_2, E_2 (STAGED, NOT SUBMITTED)
Paper check / Data check: see ../ANALYSIS_BRIEF.md.  Question: alpha_2, E_2 from psi_1's own p = 1 Lanczos moments, the moment formulas of consts.json (vmc_moments.py), on 6000 exact beta=1 draws of |B_0|^2 reweighted by exp(2 r_1), 8 importance-sampled bonds per draw (Horvitz-Thompson), control variate = M1's B_0 moments + (psi_1 - B_0) difference on the same draws (s2_consts.py).
Files: out/consts.json (alpha, E, err, plain_err, b0_err), out/sums.npz, out/progress.txt (CONSTS_DONE), out/stdout.txt.
GATE: python3 {C}/s2_gates.py consts {L}/consts/out
WALLTIME: 00:40:00
{BIN}
STORAGE: 0.01 GB, 6 files
Sizing: probe3 (6000 draws x 8 bonds): see probe3/out/consts_real.log; about 0.15 h on an H100 against 0.67 h.
NEXT (S2_CONSTS_GATE PASS): the watcher copies consts.json to inputs/consts_psi1.json; submit the fit when targets also PASS.  FAIL: report alpha, errors; no resubmission.
""")
w('targets', f"""# ANALYSIS_BRIEF round-2 pool targets: E_L[psi_1] on the 450,049-row W-importance subsample (STAGED, NOT SUBMITTED)
Subsample: inputs/sub450k.npz (s2_subsample.py, seed 20261204, p = min(1, lam W), 367,948 train + 82,101 held-out rows, stage-1 held-out membership kept; HT weight W/p carried into the fit).  Builder: s2_lib.Builder8 (grader's S1 guide, two-swap f64, audit 2, guard tolerance 5e-6); RULE (lead decision 12-03, after job 4591245 hit a raw pre-repair audit error of 4.77e-2 on one tail chunk): per chunk record the raw pre-repair audit max, the number of walkers the guard redid on the one-swap path, and the POST-repair audit max; abort (exit 7, AUDIT_FAIL) if post-repair max > 2e-5, repaired share of a chunk > 1%, overall repaired share > 0.2% (checked from 5120 rows since the resume), or the independent one-swap recheck of up to 200 repaired rows (full E_L on the one-swap path) differs by more than 1e-9 relative.  Resume from progress.json (resumed at 20480 of 450,049).
Job 4592975's audit summary was lost to a NameError after the last row and was replaced by the independent one-swap recheck (recheck/ANALYSIS_BRIEF.md; amp lead's decision).\nFiles: out/{{EL1,r1x,lnBre,nanti,chunk_audit}}.npy (columns raw, n_repaired, post-repair), out/audit_summary.json, out/progress.json, out/targets.log (last line S2_TARGETS DONE).
GATE: python3 {C}/s2_gates.py recheck {L}/recheck/out
WALLTIME: 01:45:00
{BIN}
STORAGE: 0.05 GB, 10 files
Sizing: probe2 steady state 155 rows/s at tolerance 1e-5: 450,049 / 155 = 2900 s = 0.8 h on an H100 (tolerance 5e-6 redoes more walkers; not probed, 1.2 h assumed), against 1.75 h.
NEXT (S2_TARGETS_GATE PASS): submit the fit once consts PASS too.  FAIL: report; no resubmission.
""")
w('fit', f"""# ANALYSIS_BRIEF round-2 fit of net_2 (lin_s1 recipe: Adam lr 1e-3 warmup 200 cosine to 2% clip 1.0, 1024 rows/step drawn ~ HT weights, 55000 steps, net_seed 8000, float32 net, default (TF32) matmul precision as stage 1) (STAGED, NOT SUBMITTED)
Target c2 = r_1 + ln|u_2| (s2_lib.round2_step with consts_psi1.json); inputs lr/sg/words of the stage-1 targets at the subsample rows; weights stage-1 Wtr/Who divided by p, renormalised.  Held-out = stage-1 split.  Compare rms_w_ho with stage 1's 0.0062 (target rms 0.0497).
Files: out/{{fit_result.json, theta_last.npy, c2_all.npz, progress.txt (FIT_DONE), fit.log}}.
GATE: python3 {C}/s2_gates.py fit {L}/fit/out
WALLTIME: 01:30:00
{BIN}
STORAGE: 0.05 GB, 8 files
Sizing: stage 1 fit on an A40: 0.060 s/step x 55000 = 55 min, 1.2 h whole job; an H100 is not measured (assumed >= 2x faster).  1.5 h wall is a cap, not an estimate; no probe was run for this job.
NEXT (S2_FIT_GATE PASS): the watcher copies theta_last.npy to inputs/theta_PSI2.npy and syncs it; submit PSI2.  FAIL: report the held-out curve; no resubmission.
""")
for arm in ('PSI1', 'PSI2'):
    w(arm, f"""# ANALYSIS_BRIEF paired 8x8 grade arm {arm} (mode S1, theta = inputs/theta_{arm}.npy; 8 chains, one H100 each; paired with the other arm by seed and X0) (STAGED, NOT SUBMITTED)
Paper check / Data check: see ../ANALYSIS_BRIEF.md.  Question: E(PSI1) - E(PSI2) with sigma_diff <= 1e-5 (tail-aware).  The pair readout runs in the watcher of whichever arm finishes last (NO DATA until both exist).
Files: out/{arm}_k/E_mix.npy, out/{arm}_k/progress.txt (STOP_REASON ceiling), out/grade_done.txt.
{QA(arm)}
{CD % arm}
{'GATE: python3 ' + C + '/s2_analyze.py ' + L if arm == 'PSI2' else 'GATE: true'}
WALLTIME: 01:10:00
{BIN}
STORAGE: 0.1 GB, 100 files
Sizing: 280 blocks (20 burn + 260) x 6.6 s (stage-1 S1 on an H100: 6.3-6.6 s/block) = 1850 s + start-up 5 min = 0.6 h against 1.17 h; maxsec 2700 s (1.46x); 260 post-burn blocks satisfy quotable.py (>= 256 samples per chain).
NEXT: see ../ANALYSIS_BRIEF.md.
""")
print('briefs written')
