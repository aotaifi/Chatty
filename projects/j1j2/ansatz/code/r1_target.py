"""r1_target.py: R1 target phi'' = ground state of H_FN[A_s1, s1] (PLAN_pfaffian.md "R1"), solver of test_z.py (b) unchanged:
bond_split.build(n, s1) + delta0.efn_vec; phi'' per orbit = |vec|/sqrt(n).  Checks vs z_result.json: E_FN[A_s1,s1] 2.5034e-5, E_FN[phi''] 1.6077e-5.
usage: python3 r1_target.py OUTDIR   -> OUTDIR/target_la_s1.npy (ln phi'', float64), OUTDIR/target_check.json
"""
import os, sys, json, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
import delta0 as D0M
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); T0 = time.time()
S1 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_z/s1.npy'
A_S1 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
ZR = json.load(open('/scratch/a/A.Otaifi/ansatz_runs/pfaffian_z/z_result.json'))['b']
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); assert n.sum() == 9075135300
s1 = np.load(S1).astype(np.float64); assert set(np.unique(s1)) <= {-1.0, 1.0}
K, Vm, D0 = BS.build(n, s1)
lA = np.load(A_S1).astype(np.float64)
r1, v = D0M.efn_vec(K, Vm, D0, n, lA); print('E_FN[A_s1,s1]', r1, flush=True)
lc = np.log(np.maximum(np.abs(v) / np.sqrt(n), 1e-300)); del v
r2, _ = D0M.efn_vec(K, Vm, D0, n, lc); print("E_FN[phi'',s1]", r2, flush=True)
np.save(f'{OUT}/target_la_s1.npy', lc)
res = dict(s1=S1, s1_sha256=sha(S1), A_s1=A_S1, A_s1_sha256=sha(A_S1), E_FN_A=r1, E_FN_phi2=r2,
           ref_z=dict(E_FN_A=ZR['E_FN_A']['dE_site'], E_FN_phi2=ZR['E_FN_phi2']['dE_site']),
           rel_A=abs(r1['dE_site'] / ZR['E_FN_A']['dE_site'] - 1), rel_phi2=abs(r2['dE_site'] / ZR['E_FN_phi2']['dE_site'] - 1),
           n_floor=int((lc <= np.log(1e-300) + 1).sum()), target=f'{OUT}/target_la_s1.npy', target_sha256=sha(f'{OUT}/target_la_s1.npy'),
           host=os.uname().nodename, sec=time.time() - T0)
json.dump(res, open(f'{OUT}/target_check.json', 'w'), indent=1, default=float); print(json.dumps({k: res[k] for k in ('rel_A', 'rel_phi2', 'n_floor', 'sec')}))
