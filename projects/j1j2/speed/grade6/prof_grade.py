#!/usr/bin/env python3
"""prof_grade.py OUT : timed run of the production grade (grade_tol.py, known case S=0 c12, N(T_1)=5.9428352e-07) with timers.
Nothing in the production code is edited: bond_split.build and delta0.efn_vec are replaced in memory by line-for-line copies that carry timers
(same arithmetic; the known-case check of grade_tol.py proves they give the production number). Writes OUT/profile.json (rewritten after every solve) and OUT/node.txt."""
import os, sys, time, json, runpy, subprocess, collections
sys.dont_write_bytecode = True
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
WT = '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code'; sys.path.insert(0, WT)
CODE = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code'
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, lobpcg
import bond_split as BS, delta0 as D0M
T0 = time.time(); P = dict(build={}, solves=[], host=os.uname().nodename, job=os.environ.get('SLURM_JOB_ID'), threads=os.environ.get('OMP_NUM_THREADS'))
def dump(): P['wall_so_far'] = time.time() - T0; json.dump(P, open(f'{OUT}/profile.json.tmp', 'w'), indent=1, default=float); os.replace(f'{OUT}/profile.json.tmp', f'{OUT}/profile.json')
open(f'{OUT}/node.txt', 'w').write(subprocess.run('lscpu | egrep "Model name|^CPU\\(s\\)|L3|MHz"; free -g | head -2', shell=True, capture_output=True, text=True).stdout)

def build(n, s):   # copy of BS.build with timers: read = mmap pages -> memory, mask = hop masks + data, assemble = np.concatenate + csr_matrix
    D = n.shape[0]; sn = np.sqrt(n); isn = 1.0 / sn; tm = collections.Counter(); tb = time.time()
    t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); assert t1.shape == (D, 72) and t2.shape == (D, 72)
    R = 131072; ki, kd, kc, vi, vd, vc, D0 = [], [], [], [], [], [], np.empty(D); nbytes = 0
    for i0 in range(0, D, R):
        i1 = min(D, i0 + R); a = time.time()
        t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); tm['read_concat'] += time.time() - a; nbytes += t.nbytes; a = time.time()
        valid = t >= 0; tt = np.where(valid, t, 0)
        D0[i0:i1] = 27.0 - 0.5 * (valid * BS.JW[None, :]).sum(1)
        kept = valid & (s[i0:i1, None] * s[tt] < 0); viol = valid & ~kept
        ki.append(tt[kept].astype(np.int32)); kc.append(kept.sum(1)); kd.append((BS.HW[None, :] * sn[i0:i1, None] * isn[tt])[kept])
        vi.append(tt[viol].astype(np.int32)); vd.append(np.broadcast_to(BS.HW[None, :], viol.shape)[viol]); vc.append(viol.sum(1)); tm['mask_data'] += time.time() - a
    a = time.time()
    def mk(idx, dat, cnt):
        ip = np.zeros(D + 1, np.int64); ip[1:] = np.cumsum(np.concatenate(cnt)); i_ = np.concatenate(idx); idx.clear(); d_ = np.concatenate(dat); dat.clear()
        return sp.csr_matrix((d_, i_, ip), shape=(D, D))
    K = mk(ki, kd, kc); Vm = mk(vi, vd, vc); tm['assemble'] = time.time() - a
    P['build'] = dict(total=time.time() - tb, **tm, table_bytes_read=nbytes, table_file_bytes=2 * 4551827456, K_nnz=int(K.nnz), Vm_nnz=int(Vm.nnz), K_bytes=int(K.data.nbytes + K.indices.nbytes + K.indptr.nbytes), Vm_bytes=int(Vm.data.nbytes + Vm.indices.nbytes + Vm.indptr.nbytes)); dump()
    print(f'[{time.time() - T0:7.0f}s] BUILD {P["build"]}', flush=True)
    return K, Vm, D0

def efn_vec(K, Vm, D0, n, la, tol=1e-6, maxit=60):   # copy of delta0.efn_vec with timers and per-call log of A(X)
    tt0 = time.time(); sn = np.sqrt(n); a = BS.guide(la, n); w = a * sn; t_guide = time.time() - tt0; tt0 = time.time()
    Vma = Vm @ a; t_vm = time.time() - tt0; Dg = D0 + Vma / a; N_ = len(a); calls = []; pc = [0, 0.0]
    def mv(x):
        t = time.time(); y = Dg * np.ravel(x) - K @ np.ravel(x); calls.append((1, time.time() - t)); return y
    def mm(X):
        t = time.time(); y = Dg[:, None] * X - K @ X; calls.append((X.shape[1], time.time() - t)); return y
    A = LinearOperator((N_, N_), matvec=mv, matmat=mm, dtype=np.float64)
    x = (w / np.linalg.norm(w))[:, None]; tt0 = time.time(); th = float(x[:, 0] @ (Dg * x[:, 0] - K @ x[:, 0])); t_th = time.time() - tt0
    den = 1.0 / np.maximum(Dg - th, 1.0)
    def pm(r):
        t = time.time(); y = den * np.ravel(r); pc[0] += 1; pc[1] += time.time() - t; return y
    def pmm(Rr):
        t = time.time(); y = den[:, None] * Rr; pc[0] += 1; pc[1] += time.time() - t; return y
    M = LinearOperator((N_, N_), matvec=pm, matmat=pmm, dtype=np.float64)
    t_l = time.time(); val, vec, lhist, hist = lobpcg(A, x, M=M, largest=False, tol=tol, maxiter=maxit, retResidualNormsHistory=True, retLambdaHistory=True); t_l = time.time() - t_l
    e = float(val[0]); lh = [float(np.ravel(v)[0]) for v in lhist]
    ncol = sum(c for c, _ in calls); tcall = sum(t for _, t in calls)
    rec = dict(t_guide=t_guide, t_Vm_a=t_vm, t_theta0=t_th, t_lobpcg=t_l, n_calls_A=len(calls), n_matvec_columns=ncol + 1, t_A_total=tcall + t_th, t_precond=pc[1], t_lobpcg_other=t_l - tcall - pc[1],
               call_cols=[c for c, _ in calls], call_sec=[t for _, t in calls], res_hist=[float(np.ravel(h)[0]) for h in hist], lambda_hist=lh,
               dE_site_vs_iter=[(v - BS.E0) / BS.NS for v in lh], nnz_K=int(K.nnz))
    r = dict(E=e, dE_site=(e - BS.E0) / BS.NS, E_guide_var=th, iters=len(hist), res=float(np.ravel(hist[-1])[0]))
    r_ = dict(r); P['solves'].append(dict(r_, t_total=t_guide + t_vm + t_th + t_l, **rec)); dump()
    print(f'[{time.time() - T0:7.0f}s] SOLVE iters {r["iters"]} A-calls {len(calls)} (cols {ncol}) t_A {tcall:.1f}s precond {pc[1]:.1f}s lobpcg_other {t_l - tcall - pc[1]:.1f}s Vm@a {t_vm:.1f}s', flush=True)
    return r, vec[:, 0]
BS.build = build; D0M.efn_vec = efn_vec
# single-vector matvec benchmark of the same K (CPU, scipy CSR) is done in the GPU harness; here only the production path
sys.argv = ['grade_tol.py', OUT, '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/speed6/dat', 'prof_s0_c12', '0', 'c12']
import atexit
try:
    runpy.run_path(f'{CODE}/grade_tol.py', run_name='__main__')
finally:
    P['grade_wall'] = time.time() - T0; dump()
