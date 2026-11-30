#!/usr/bin/env python3
"""tol2_task_seed.py START MAPDIR S TAG RUN SEED : (tol2_task.py with the noise seed as the 6th argument and recorded in the result json; SEED 0 reproduces tol2_task.py) c6_tol2 stage 2 (STORAGE_PROBLEM.md 'NOISE COST FROM A WORSE START, REGISTERED').
START = the worse start table (ln A), MAPDIR = its round_map output dir (round_map.json, lA_next.npy), S = noise level, TAG, RUN = dir for result_<TAG>.json.
sigma = START + S * z, z = default_rng(SEED).standard_normal(D) (iid, same z for every S). Columns exactly as standin_cols.py on sigma (round_map head exec'd under S_R1;
E = moments(START), alpha = round(alpha_start, 6) and E' = Eprime_used from MAPDIR/round_map.json, fixed for every S): c1 = lG - sigma, c2 = c_J f_J[lG](E').
Graded table T_S = START + c1 + c2 (as c6_tol), N by round_map's search(lA) under S_R1 (as grade_tol.py). eps_rms from standin_eps.eps_rho(sigma vs START, weights n p_out^2 of chi_0's FN vector).
S = 0 is the known case: T_0 must equal MAPDIR/lA_next.npy (max abs <= 1e-9) and N must equal round_map.json N_out (rel <= 1e-6), else exit 2.
Nothing is written but RUN/result_<TAG>.json (tables stay in memory)."""
import os, sys, json, time, hashlib, traceback
sys.dont_write_bytecode = True
import numpy as np
START, MAPD, SS, TAG, RUN, SEEDS = sys.argv[1:7]; S = float(SS); SEED = int(SEEDS)
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
import standin_eps as SE
RMAP = f'{WT}/round_map.py'; RMAP_SHA = '30edb2fcc1c1b29b3133ab0244cb48798e2dc52f99ca1639bca493ae8d649ef1'
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; SR1 = f'{SC}/cycle5_r1/S_R1.npy'
T0 = time.time(); OUT = f'{RUN}/result_{TAG}.json'; res = dict(status='RUNNING', tag=TAG, s=S, seed=SEED, start=START, mapdir=MAPD, job=os.environ.get('SLURM_JOB_ID'), task=os.environ.get('SLURM_ARRAY_TASK_ID'), host=os.uname().nodename)
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(OUT + '.tmp', 'w'), indent=1, default=float); os.replace(OUT + '.tmp', OUT)
def stop(msg, code): res['status'] = msg; dump(); log(f'VERDICT_C6TOL_TASK FAILED {msg}'); sys.stdout.flush(); os._exit(code)
try:
    assert hashlib.sha256(open(RMAP, 'rb').read()).hexdigest() == RMAP_SHA and md5(SR1) == 'ecb4b8b5c2f6f08a56ac0c602685387a'
    RJM = json.load(open(f'{MAPD}/round_map.json')); assert RJM['status'] == 'DONE'
    BS.S2 = SR1; os.makedirs(f'{RUN}/rm_scratch', exist_ok=True); argv = sys.argv; sys.argv = [RMAP, START, f'{RUN}/rm_scratch/{TAG}']
    src = open(RMAP).read(); head = src.split("ak, d, cache = search(lA0, 'start')")[0]; assert head != src
    G = dict(__name__='rm_head', __file__=RMAP); exec(compile(head, RMAP, 'exec'), G); sys.argv = argv
    lA0 = G['lA0']; D = G['D']; assert np.array_equal(G['s'], np.load(SR1).astype(np.float64)); assert np.array_equal(lA0, np.load(START).astype(np.float64))
    E, _ = G['moments'](lA0); al = round(float(RJM['alpha_start']), 6); Ep = RJM['Eprime_used']; CJ = G['CJ']
    res.update(E=E, alpha=al, Eprime=Ep, N_start=RJM['N_start'], N_out_roundmap=RJM['N_out']); log(f'head built; fixed E {E!r} alpha {al} Eprime {Ep!r}')
    sig = lA0 + S * np.random.default_rng(SEED).standard_normal(D)
    def columns(sg):
        a = np.exp(sg - sg.max()); EL = G['Hmag'](a) / a; assert np.isfinite(EL).all(); lG = G['lanc'](sg, EL - E, al); c1 = lG - sg; fj, _vk, nb = G['fJ_and_VsK'](lG, Ep); return c1, CJ * fj, nb
    c1, c2, nb = columns(sig); assert np.isfinite(c1).all() and np.isfinite(c2).all(); res['nbad'] = nb; log(f'columns done nbad {nb}')
    lA = lA0 + c1 + c2
    if S == 0:
        dm = float(np.abs(lA - np.load(f'{MAPD}/lA_next.npy').astype(np.float64)).max()); res['known_max_abs_vs_lA_next'] = dm; log(f'KNOWN T_0 vs lA_next max abs {dm:.3e}')
        if dm > 1e-9: stop(f'KNOWN CASE FAILED T_0 differs from lA_next by {dm:.2e}', 2)
        res['eps_rms'] = 0.0
    else:
        w = SE.weights(); e = SE.eps_rho(sig, lA0, np.load(SR1).astype(np.float64), w); res['eps'] = e; res['eps_rms'] = e['eps_rms']; log(f'eps_rms {e["eps_rms"]:.6g}'); del w
    dump(); del c1, c2, sig
    ak, _, _ = G['search'](lA, f'g_{TAG}'); rec = G['res'][f'g_{TAG}']
    res.update(N=rec['N'], alpha_grade=ak, N_alpha0=rec['N_alpha0'], grid=rec['grid']); dump(); log(f'GRADE {TAG} N {rec["N"]:.7e} alpha {ak}')
    if S == 0:
        rel = abs(rec['N'] / RJM['N_out'] - 1); res['known_rel'] = rel
        if rel > 1e-6: stop(f'KNOWN CASE FAILED N {rec["N"]:.7e} vs N_out {RJM["N_out"]:.7e} rel {rel:.2e}', 2)
    res['status'] = 'DONE'; dump(); log(f'VERDICT_C6TOL_TASK DONE {TAG} N {rec["N"]:.7e}')
except SystemExit: raise
except Exception:
    res['error'] = traceback.format_exc(); print(res['error'], flush=True); stop('ERROR', 3)
sys.stdout.flush(); os._exit(0)
