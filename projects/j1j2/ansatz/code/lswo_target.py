"""lswo_target.py: L-SWO target T (PLAN_pfaffian.md "Label-free arm L-SWO"), sign s1: ln T = la(A_s1) + 3.9 fJ, normalised as norm_la (sum n T^2 = 1).
Check: E_FN[T, s1] per site vs Z's c = 3.9 value 1.0184736e-5 (rel 1e-5), with the test_z.py solver (bond_split.build + delta0.efn_vec), E0 = bond_split.E0.
usage: python3 lswo_target.py OUTDIR  -> OUTDIR/target_la_T.npy, OUTDIR/target_check.json"""
import os, sys, json, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
import delta0 as D0M
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); T0 = time.time()
S1 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_z/s1.npy'
FJ = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_z/fJ.npy'
A_S1 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
C = 3.9
ZR = json.load(open('/scratch/a/A.Otaifi/ansatz_runs/pfaffian_z/z_result.json'))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); assert n.sum() == 9075135300
s1 = np.load(S1).astype(np.float64); assert set(np.unique(s1)) <= {-1.0, 1.0}
lA = np.load(A_S1).astype(np.float64); fJ = np.load(FJ).astype(np.float64); assert lA.shape == fJ.shape == n.shape and np.isfinite(fJ).all()
bad = ZR['fJ']['bad_rows']; assert all(fJ[i] == 0.0 for i in bad), 'orbit-0 fJ not 0'
def norm_la(la): la = la - la.max(); return la - 0.5 * np.log((n * np.exp(2 * la)).sum())
lT = norm_la(lA + C * fJ); assert abs((n * np.exp(2 * lT)).sum() - 1) < 1e-12
K, Vm, D0 = BS.build(n, s1)
r, _ = D0M.efn_vec(K, Vm, D0, n, lT); print('E_FN[T,s1]', r, flush=True)
np.save(f'{OUT}/target_la_T.npy', lT)
ref = ZR['scan']['3.9']; rel = abs(r['dE_site'] / ref - 1)
res = dict(s1=S1, s1_sha256=sha(S1), A_s1=A_S1, A_s1_sha256=sha(A_S1), fJ=FJ, fJ_sha256=sha(FJ), c=C, bad_rows=bad, E0=BS.E0, NS=BS.NS, E_FN_T=r, ref_z_c39=ref, rel=rel,
           pass_1e5=bool(rel <= 1e-5), norm_check=float((n * np.exp(2 * lT)).sum()), target=f'{OUT}/target_la_T.npy', target_sha256=sha(f'{OUT}/target_la_T.npy'),
           host=os.uname().nodename, sec=time.time() - T0)
json.dump(res, open(f'{OUT}/target_check.json', 'w'), indent=1, default=float); print(json.dumps({k: res[k] for k in ('rel', 'pass_1e5', 'sec')}))
