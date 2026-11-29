#!/usr/bin/env python3
"""grade_tol.py RUN DAT TAG S MODE : c6_tol follow-up (amplitude lead 2026-11-29). Grades T = chi_0 + c1_si [+ c2_si] under S_R1 with the SAME grade as
copyloss_si_grades.py (round_map.py 'start' N, head exec'd under S_R1, search(lA, name); argv as in that script, so the head is built identically).
The table is built in memory from chi_0 and DAT/c6_tol/s<S>/cols/{c1_si,c2_si}.npy; nothing is written but RUN/result_<TAG>.json.
MODE = c12 (chi_0+c1+c2) | c1 (chi_0+c1). Known case: S = 0, c12 must give N(T_1) = 5.9428352e-07 (rel <= 1e-6, else exit 2)."""
import os, sys, json, time, hashlib, gc, traceback
sys.dont_write_bytecode = True
import numpy as np
RUN, DAT, TAG, SS, MODE = sys.argv[1:6]
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
import bond_split as BS
RMAP = f'{WT}/round_map.py'; RMAP_SHA = '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1'
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
SR1 = (f'{SC}/cycle5_r1/S_R1.npy', 'ecb4b8b5c2f6f08a56ac0c602685387a'); CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'
CHI1 = f'{SC}/cycle6f_store/fit0/fit/tables/t_R.npy'
NT1_SR1 = 5.9428352e-07
T0 = time.time(); OUT = f'{RUN}/result_{TAG}.json'; res = dict(status='RUNNING', tag=TAG, s=SS, mode=MODE, job=os.environ.get('SLURM_JOB_ID'), task=os.environ.get('SLURM_ARRAY_TASK_ID'), host=os.uname().nodename)
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(OUT + '.tmp', 'w'), indent=1, default=float); os.replace(OUT + '.tmp', OUT)
def stop(msg, code): res['status'] = msg; dump(); log(f'VERDICT_C6TOL_TASK FAILED {msg}'); sys.stdout.flush(); os._exit(code)
try:
    assert hashlib.sha256(open(RMAP, 'rb').read()).hexdigest() == RMAP_SHA, 'round_map changed'
    assert md5(SR1[0]) == SR1[1] and md5(CHI0) == '4db4075d9b02720ca464b4fc3628c15e'
    S = np.load(SR1[0]).astype(np.float64); n = np.load(f'{BS.CSRD}/norb.npy'); D = len(n); del n
    cd = f'{DAT}/s{SS}/cols'; chi0 = np.load(CHI0).astype(np.float64); c1 = np.load(f'{cd}/c1_si.npy').astype(np.float64)
    lA = chi0 + c1
    if MODE == 'c12': lA = lA + np.load(f'{cd}/c2_si.npy').astype(np.float64)
    assert np.isfinite(lA).all() and lA.shape == (D,); res['md5'] = dict(c1=md5(f'{cd}/c1_si.npy'), c2=md5(f'{cd}/c2_si.npy'))
    src = open(RMAP).read(); head = src.split("ak, d, cache = search(lA0, 'start')")[0]; assert head != src
    BS.S2 = SR1[0]; argv = sys.argv; sys.argv = [RMAP, CHI1, f'{DAT}/rm_{TAG}']
    G = dict(__name__='rm_head', __file__=RMAP); exec(compile(head, RMAP, 'exec'), G); sys.argv = argv
    assert np.array_equal(G['s'], S); log('head built under SR1')
    ak, _, _ = G['search'](lA, f'g_{TAG}'); rec = G['res'][f'g_{TAG}']
    res.update(N=rec['N'], alpha=ak, N_alpha0=rec['N_alpha0'], grid=rec['grid'], L=rec['N'] - NT1_SR1); dump(); log(f'GRADE {TAG} N {rec["N"]:.7e} alpha {ak} L_0 {1e6 * (rec["N"] - NT1_SR1):.4f}e-6')
    if SS == '0' and MODE == 'c12':
        rel = abs(rec['N'] / NT1_SR1 - 1); res['known_rel'] = rel
        if rel > 1e-6: stop(f'KNOWN CASE FAILED N {rec["N"]:.7e} rel {rel:.2e}', 2)
    res['status'] = 'DONE'; dump(); log(f'VERDICT_C6TOL_TASK DONE {TAG} N {rec["N"]:.7e}')
except SystemExit: raise
except Exception:
    res['error'] = traceback.format_exc(); print(res['error'], flush=True); stop('ERROR', 3)
sys.stdout.flush(); os._exit(0)
