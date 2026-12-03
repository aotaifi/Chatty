#!/usr/bin/env python3
"""exp1_briefs.py ROOT: write the ANALYSIS_BRIEF.md of every experiment-1 sub-run directory and the campaign brief ROOT/ANALYSIS_BRIEF.md (called by exp1_stage.sh).  The registered text is copied VERBATIM from STORAGE_PROBLEM.md at generation time."""
import sys, os
ROOT = sys.argv[1]; C = ROOT + '/code'; ST = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/STORAGE_PROBLEM.md'
PY = '/project/theorie/a/A.Otaifi/Chatty/runs/a40slice/venv_jax_0.8.2/bin/python efeccac4e714'
G = f'python3 {C}/exp1_gates.py'
reg = open(ST).read().split('\n'); i0 = [i for i, l in enumerate(reg) if 'EXPERIMENT 1 ROUND-1 GATE: REGISTERED' in l][0]
block = '\n'.join(reg[i0:i0 + 22]).rstrip(); adds = '\n'.join(reg[i0 + 22:i0 + 35]).rstrip()
SHARED = ('Paper check: STORAGE_PROBLEM.md block EXPERIMENT 1 ROUND-1 GATE: REGISTERED + docs/designs/2026-12-03_equal_cost_and_G3_design.md (paper: q = kept share, break-even q* = 0.28 per round).\n'
          'Data check: STORAGE l.3497 (S1 q = 1.03(25), B1 q = 0.29(13)); S166 (bulk |u| +-5%); K BASELINE 8x8 RESULT; this staging: checks/ess_S.log (reweight ESS), checks/c0_known.json, checks/linshare_prelim_ab.json, checks/sr_smoke/smoke.json.')


def w(d, text): open(f'{ROOT}/{d}/ANALYSIS_BRIEF.md', 'w').write(text.rstrip() + '\n')


w('consts', f"""# ANALYSIS_BRIEF exp1 constants: alpha_S, E_S, w_S of S = rb8_prod params_01000 (STAGED, NOT SUBMITTED)
{SHARED}
Question: alpha_S, E_S, w_S by the estimator that made M1's consts.json (job 3832999, vmc_moments.py; consts.json source vmc_pooled.json).  2 seeds x 40 sweeps x 1024 chains (M1: 2 x 80, 56 min H100).  Output consts.json -> inputs/consts_S.json (K[S], E1[S], the fit).
Files: out/{{consts.json, vmc_pooled.json, stage_A.json, vmc_s1.json, vmc_s2.json, E0_s*.npy, E1_s*.npy, progress.txt (VMC_DONE), stdout.txt, run_metadata.txt}}.
GATE: {G} consts {ROOT}/consts
WALLTIME: 01:15:00
BINARY: {PY}
STORAGE: 0.01 GB, 20 files
Sizing: M1 job 3832999: 19.6 s/sweep of 1024 chains on an H100 (stdout.txt); 2 x 40 x 19.6 s = 1570 s + stage A 100 s + start 2 min = 0.5 h; walltime 1.5x that.
NEXT (EXP1_CONSTS PASS): copy consts.json to inputs/consts_S.json (the watcher does), then submit E1[S], K[S] and the fit.  NEXT (FAIL or any other final state): report to the amplitude lead, no resubmission.""")
w('targets', f"""# ANALYSIS_BRIEF exp1 pool targets for S (STAGED, NOT SUBMITTED)
{SHARED}
Question: E_L[g_S], Re ln S and s(x) on every row of the S1 pool (1,324,237 rows; reweighted from M1 by rho = |S|^2/|B_0|^2, not resampled: checks/ess_S.log ESS >= 98.6% for decades -2..3, W-weighted bulk 99.6%).  u_S, ln|u_S| are formed afterwards from EL and consts_S.json.
Files: targets.log (EXP1_TARGETS DONE), lBreS.npy EL.npy D0.npy sx.npy nclip.npy pool_row.npy words.npy lnB.npy ho.npy chain.npy src.npy phase.json meta.json progress.json.
GATE: {G} targets {ROOT}/targets
WALLTIME: 01:15:00
BINARY: {PY}
STORAGE: 0.1 GB, 20 files
Sizing: the same one-swap lemma pass over the same rows took 36.5 min on a full A40 (job 18324580, 686 calls/s, 0.9 GB RSS); 36.5 / 75 min = 49% of the wall limit.  Alternative card: an H100 (rate not measured for this kernel).
NEXT (EXP1_TARGETS_GATE PASS): submit the fit after the constants are in.  NEXT (REWEIGHT line says RESAMPLE, or FAIL): report to the amplitude lead.""")
w('fit', f"""# ANALYSIS_BRIEF exp1 linear share + reach-0 copy fit (STAGED, NOT SUBMITTED; ARCHITECTURE IS A PLACEHOLDER until the 6x6 worker names it)
{SHARED}
Question: (1) ADDITION 1: held-out W-weighted linear share of ln|u_S| in (a) the copy net's last-layer features at init and (b) the snapshot's O_k (6176 parameters); (2) if (a) >= 0.1: fit net(spins) to ln|u_S| (55000 steps, S1 recipe without ratio inputs) and a shuffled-input arm that must be >= 3x worse.
Registered (FN-lead): copy-net share 0.2-0.5 [conj, 50%]; O_k share < 0.1 [conj, 65%]; if (a) < 0.1 no fit, the class question goes to FN-lead.
Files: linshare.json linshare.log, progress.txt (LINSHARE ..., FIT_DONE ...), real/{{progress.txt, theta_last.npy, fit_result.json}}, shuf/..., c0_theta.npy.
GATE: {G} fit {ROOT}/fit
WALLTIME: 02:00:00
BINARY: {PY}
STORAGE: 0.05 GB, 20 files
Sizing: placeholder net 8.5 ms/step on a T1000 (exp1_c0_fit smoke, checks/fit_smoke) -> 2 x 55000 steps = 16 min on the small card, less on an A40; linear-share script 5-8 min (O_k of 60k rows: 51 s per 18k rows on a T1000; Gram + eigh of a 6177^2 matrix on 8 cores: 10-40 min depending on node load (the shared workstation took > 45 min for 100k rows under load 23)).  A real architecture may be 10x slower per step: re-size then.
NEXT (EXP1_FIT_GATE PASS): inputs/c0_theta.npy is in place; submit C0[S].  NEXT (NOFIT): report both shares to FN-lead, submit no C0 grade.  NEXT (FAIL): diagnose by the fit log, report.""")
for arm, mode, wt, nbl, desc, rate in (('P0', 'P0', '00:40:00', 160, 'bare FN of sgn(S)|S|', '1.5 s/block (estimate; A40 measured 3.0 s/block, P0_theorie/r2, no endpoint lemma); cap 3.0'),
                                       ('E1', 'E1', '00:50:00', 125, 'bare FN of sgn(S)|S||u_S| (u_S = 1 + alpha_S (E_L[S] - E_S))', '6.8 s/block (stage-1 E1 job 4535693; K/E1 factor 1.00-1.03; Kbase run measured mean 5.5)'),
                                       ('C0', 'C0', '00:40:00', 125, 'bare FN of sgn(S)|S|exp(net(spins)) (reach-0 copy)', '3.0 s/block (estimate: P0 path + net at x and every endpoint, 2x P0)'),
                                       ('K', 'K', '00:55:00', 170, 'K grade of S: Re[w S (1 + alpha_S (E_L - E_S))], own sign (control)', '6.8 s/block (measured, r8x8_pair; Kbase run mean 5.5)')):
    exp = {'P0': ' [needs nothing]', 'E1': ' [needs inputs/consts_S.json]', 'K': ' [needs inputs/consts_S.json]', 'C0': ' [needs inputs/c0_theta.npy]'}[arm]
    gates = '\n'.join(f'GATE: python3 /project/theorie/a/A.Otaifi/tools/quotable.py series ' + ' '.join(f'{ROOT}/{arm}/out/{arm}_{k}/E_mix.npy' for k in range(4)) + f' --name "E_mix/site {arm}[S] (8x8, two-swap, 4 chains)"' for _ in [0])
    w(arm, f"""# ANALYSIS_BRIEF exp1 grade {arm}[S]: {desc}{exp} (STAGED, NOT SUBMITTED)
{SHARED}
Question: E/site of {desc}, S = rb8_prod params_01000 (sha 0ae7ca5b...), same two-swap f64 code as the K baseline run (r8x8_Kbase), 4 chains x (burn 20 + {nbl} post-burn) blocks = {4 * nbl} post-burn, M 256, dtau 0.1, seeds see chains_exp1.txt, one chain per H100 (array 0-3).  Fixed length: in-run stop floor = ceiling = {nbl}.  The kept share q is read from all four arms by exp1_analyze.py (campaign brief {ROOT}/ANALYSIS_BRIEF.md).
Files per chain: out/{arm}_k/{{blocks.jsonl, E_mix.npy, run_info.json, progress.txt (STOP_REASON), result.json, stop.json}}, out/{arm}_k.d/{{run_metadata.txt, gpu_util.csv, {arm}_k.log}}, out/grade_done.txt, slurm-*.out; k = 0..3.
{gates}
GATE: {G} grade {ROOT}/{arm} {arm}
WALLTIME: {wt}
BINARY: {PY}
STORAGE: 0.01 GB, 40 files
Sizing: {rate}.  {20 + nbl} blocks per chain; maxsec in chains_exp1.txt; walltime = maxsec + init/compile margin.
NEXT (EXP1_GRADE_GATE PASS): report; the q readout waits for the other arms.  NEXT (NaN/abort, maxsec truncation, STALLED, FAILED, TIMEOUT): a finding for the lead, no resubmission.""")
open(f'{ROOT}/ANALYSIS_BRIEF.md', 'w').write(f"""# ANALYSIS_BRIEF EXPERIMENT 1 ROUND-1 GATE: kept share q of a reach-0 copy at 8x8 (campaign brief; STAGED, NOT SUBMITTED; sub-jobs have their own briefs in consts/ targets/ fit/ P0/ E1/ C0/ K/)
Registered text, verbatim from STORAGE_PROBLEM.md (copied by exp1_briefs.py):
{block}
{adds}

Question: q = (E_P0[S] - E_copy[S]) / (E_P0[S] - E_E1[S]) with E_copy = bare FN of sgn(S)|S|exp(net(spins)) (arm C0), net a reach-0 network fitted to ln|u_S| on the reweighted S1 pool.  Registered prediction [conj, 45%]: q = 0.5 (0.3-0.7).
Gate lines (FN-lead): q >= 0.5 GO to rounds 2-3 | q < 0.3 STOP, fix the copy | between: LEARNING CURVE TO FN-LEAD.  Control: K[S] (same code, K mode with S's own params and constants).
{SHARED}
Files: P0/out/P0_k, E1/out/E1_k, C0/out/C0_k, K/out/K_k (E_mix.npy per chain, k = 0..3); _series_<ARM>_k.npy and ANALYSIS_Q.md written by exp1_analyze.py.
{chr(10).join('GATE: python3 /project/theorie/a/A.Otaifi/tools/quotable.py series ' + ' '.join(f'{ROOT}/{a}/out/{a}_{k}/E_mix.npy' for k in range(4)) + f' --name "E_mix/site {a}[S] (8x8, two-swap, 4 chains)"' for a in ('P0', 'E1', 'C0', 'K'))}
GATE: python3 {C}/exp1_analyze.py {ROOT}
(exp1_analyze.py prints, per arm: E/site +- err_done, quotable.py verdict, TAIL MAD per chain (max |block - median|/MAD; K fresh reference 23), tail-aware error err95 = err_tau sqrt(1 + 1.645 d) and chain scatter; then GATE_Q: q with its error (delta method) and the gate branch, CONTROL K[S], and the VERDICT_EXP1_R1 line GO | STOP | LEARNING_CURVE.)
Error plan: sigma(E_copy - E_E1) ~1e-5 (two arms at ~7e-6, ~500 blocks each); G to ~10% (P0 at ~1.5e-5, ~640 blocks); expected sigma(q) ~0.1.  A NOT QUOTABLE series (short chains: quotable.py needs more than ~220 samples per chain, S1 got the same) is stated as chain scatter only.
NEXT (VERDICT_EXP1_R1 GO): report to FN-lead; rounds 2-3 are NOT approved by this gate alone (FN-lead decides; the second control arm, SR-trained S x e^net, is in the later budget; code path exists: exp1_sr_enlarged.py).
NEXT (VERDICT_EXP1_R1 STOP): report; fix the copy (class question to FN-lead) before any further spend; no rounds 2-3.
NEXT (VERDICT_EXP1_R1 LEARNING_CURVE): report q, its error and the fit's held-out curve (fit/real/fit_result.json ho_curve) to FN-lead; no rounds 2-3.
NEXT (any arm NOT QUOTABLE / a tail beyond 23 MAD / an arm FAILED): report which, with the arm's err_done; no resubmission.
""")
print('briefs written')
