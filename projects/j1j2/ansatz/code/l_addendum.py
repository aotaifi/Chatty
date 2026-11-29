"""l_addendum.py: Test L addendum (PLAN_pfaffian.md), ORACLE sign s2 throughout.  usage: python3 l_addendum.py OUTDIR
Needs OUTDIR/F.npy from l_class.py (columns 12 f_J, 14 R*).  f_L = ln|1 + alpha (E_L - E)|, psi = s2|A_s1|, E_L = (H psi)/psi,
E = <H>_psi, alpha = bounded argmin of the exact <H> of the hop state (cx_o2b.py hop(): bounds +-3/sdE, xatol 1e-4/sdE).
Fits L6 = f_L, L7 = f_J + f_L (D-norm, exact Gram over all blocked pairs); exact E_FN of A|1+alpha(E_L-E)|."""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
OUT = sys.argv[1]; T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
A0 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'; MR = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_mr'
HW = BS.HW; JW = BS.JW; RS = 65536; E0 = BS.E0
st1 = json.load(open(f'{MR}/stage1.json')); E_PHI = st1['E_FN_phi']['dE_site']; GAIN = st1['gain']
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(BS.S2).astype(np.float64); D = len(n)
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r')
lA = np.load(A0).astype(np.float64); lphi = np.load(f'{MR}/lphi.npy'); Rstar = lphi - lA
F = np.load(f'{OUT}/F.npy', mmap_mode='r'); fJ = np.array(F[:, 12]); assert np.abs(np.array(F[:, 14]) - Rstar).max() == 0
res = dict(sign='ORACLE s2', host=os.uname().nodename); RJ = f'{OUT}/addendum.json'
def dump(): res['sec'] = time.time() - T0; json.dump(res, open(RJ, 'w'), indent=1, default=float)

# Hs: s2-frame hopping, +HW blocked (psi_x H psi_y >0 side), -HW kept; E_L(x) = D0 + (Hs a)(x)/a(x), a = |A|
ip = np.zeros(D + 1, np.int64); idx = []; dat = []; D0 = np.empty(D)
for i0 in range(0, D, 131072):
    i1 = min(D, i0 + 131072)
    t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
    D0[i0:i1] = 27.0 - 0.5 * (valid * JW[None, :]).sum(1)
    sg = s[i0:i1, None] * s[tt]
    idx.append(tt[valid].astype(np.int32)); dat.append((HW[None, :] * np.where(sg > 0, 1.0, -1.0))[valid]); ip[i0 + 1:i1 + 1] = valid.sum(1)
    if (i0 // 131072) % 30 == 0: log(f'Hs build {i1}/{D}')
ip = np.cumsum(ip); Hs = sp.csr_matrix((np.concatenate(dat), np.concatenate(idx), ip), shape=(D, D)); del idx, dat
log(f'Hs nnz {Hs.nnz}')
def EL_of(la):
    la = la - la.max(); a = np.exp(la); return D0 + (Hs @ a) / a
def Hsite_of(la):
    la = la - la.max(); a = np.exp(la); EL = D0 + (Hs @ a) / a; w = n * a * a
    return (float((w * EL).sum() / w.sum()) - E0) / BS.NS
w = n * np.exp(2 * (lA - lA.max())); w /= w.sum()
EL = EL_of(lA); Eb = float((w * EL).sum()); sdE = float(np.sqrt((w * (EL - Eb) ** 2).sum()))
log(f'E=<H>_psi {Eb:.12f} (per site above E0 {(Eb - E0) / 36:.6e}), sdE {sdE:.6f}, EL finite {bool(np.isfinite(EL).all())}')
def lc(a): return np.log(np.maximum(np.abs(1.0 + a * (EL - Eb)), 1e-30))
lo, hi = -3.0 / sdE, 3.0 / sdE
r_ = minimize_scalar(lambda a: Hsite_of(lA + lc(a)), bounds=(lo, hi), method='bounded', options=dict(maxiter=60, xatol=1e-4 / sdE))
alpha = float(r_.x); fL = lc(alpha)
res['hop'] = dict(alpha=alpha, E=Eb, E_site_above_E0=(Eb - E0) / 36, H_hop_site=float(r_.fun), sdE=sdE, bound=hi, at_bound=bool(abs(abs(alpha) - hi) < 1e-3 * hi),
                  nfev=r_.nfev, n_near_zero=int((np.abs(1 + alpha * (EL - Eb)) < 1e-6).sum()), fL_min=float(fL.min()), fL_max=float(fL.max()))
log(f"hop {res['hop']}"); dump(); del Hs

# Gram over blocked pairs of columns [fJ, fL, fL_perm, R*]
Fm = np.stack([fJ, fL, fL[np.random.default_rng(0).permutation(D)], Rstar], 1)
lp = lphi - lphi.max(); lp = lp - 0.5 * np.log((n * np.exp(2 * lp)).sum())
def gram(Fm, ecols):
    G = np.zeros((Fm.shape[1],) * 2); Dee = np.zeros(len(ecols))
    for i0 in range(0, D, RS):
        i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
        viol = valid & (s[i0:i1, None] * s[tt] > 0); rr, kk = np.nonzero(viol); x = rr + i0; y = tt[rr, kk]
        wt = n[x] * 0.5 * HW[kk] * np.exp(lp[x] + lp[y])
        if Fm is not None: dF = Fm[x] - Fm[y]; G += dF.T @ (wt[:, None] * dF)
        for j, e in enumerate(ecols): d = e[x] - e[y]; Dee[j] += (wt * d * d).sum()
        if (i0 // RS) % 40 == 0: log(f'pass {i1}/{D}')
    return G, Dee
G, _ = gram(Fm, []); DRR = G[3, 3]; assert abs(DRR / 1.7614851526084917e-4 - 1) < 1e-6; log(f'D_RR {DRR:.6e}')
SETS = {'L4_fJ': [0], 'L6_fL': [1], 'L7_fJ+fL': [0, 1], 'ctl_perm_fL': [2], 'ctl_Rstar': [3]}; coef = {}; ev = {}
for k, ix in SETS.items():
    Gs = G[np.ix_(ix, ix)]; b = G[ix, 3]; c = np.linalg.solve(Gs, b); coef[k] = c
    ev[k] = dict(coef=c.tolist(), eps2_gram=float((c @ Gs @ c - 2 * c @ b + DRR) / DRR)); log(f'{k}: {ev[k]}')
_, Dee = gram(None, [Fm[:, SETS[k]] @ coef[k] - Rstar for k in SETS])
for j, k in enumerate(SETS): ev[k]['eps2_direct'] = float(Dee[j] / DRR)
res['sets'] = ev; dump(); log('fits done')

import delta0 as D0M
K, Vm, D0b = BS.build(n, s)
def efn(la_new, tag):
    t = time.time(); r, _ = D0M.efn_vec(K, Vm, D0b, n, la_new); tax = r['dE_site'] - E_PHI
    o = dict(E_FN=r, tax_site=tax, tax_over_gain=tax / GAIN, sec=time.time() - t); log(f'{tag}: {o}'); return o
res['efn_Lanczos'] = efn(lA + fL, 'E_FN A|1+alpha(EL-E)|'); dump()
res['status'] = 'DONE'; dump(); log('DONE')
