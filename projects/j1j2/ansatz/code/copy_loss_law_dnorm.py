"""Read-only: D-norm of U = T - lB (check against the fit's D_UU on file) and of the round step s = T - chi_k, with dnorm_lib's bond set and weights
(blocked bonds under the sign table, w = n 0.5 HW p_x p_y). Usage: name chi_k T p sign(s2|SR1)."""
import sys, json, numpy as np
sys.path.insert(0, '/scratch/a/A.Otaifi/tmp/wt_ratnet/projects/j1j2/ansatz/code')
import bond_split as BS
R = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
name, chi, T, p, sign = sys.argv[1:6]
if sign == 'SR1': BS.S2 = f'{R}/cycle5_r1/S_R1.npy'
sys.path.insert(0, f'{R}/ref2hop/NN'); import dnorm_lib as DL
L = lambda q: np.load(q if q.startswith('/') else f'{R}/{q}', mmap_mode='r').astype(np.float64)
lB = L('/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'); n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64)
Tn = L(T); pp = L(p); U = Tn - lB; s = Tn - L(chi)
DU = Ds = 0.0
for i0, i1, rr, x, y, w in DL.iter_bonds(n, pp):
    DU += (w*(U[x]-U[y])**2).sum(); Ds += (w*(s[x]-s[y])**2).sum()
print(json.dumps(dict(name=name, sign=sign, D_U=float(DU), D_s=float(Ds))), flush=True)
