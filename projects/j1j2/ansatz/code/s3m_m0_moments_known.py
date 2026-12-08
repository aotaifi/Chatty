#!/usr/bin/env python3
"""s3m_m0_moments_known.py: exact known case of the M0 moment estimator (s3_lib.m0_moment_terms + vmc_moments.from_sums/lanczos_from_moments, as s3m_m0_consts.py uses them).
4x4 J1-J2 (J2 = 0.5, PBC, S^z = 0, pp2_lemma.Lat(4) bonds), real state v = m |psi_0(J2=0.5)|^0.8 x (1 + 0.3 noise) (Marshall sign m, not an eigenstate).  Per basis state x: E_L = (Hv)(x)/v(x),
H_xx, nbEL = sum_{y != x} H_xy v(y)/v(x) E_L(y); Born weights p = v^2/|v|^2.  The estimator's Born-weighted sums must give E, mu2, mu3, alpha, E1 equal to the exact <v|H^k|v> moments
(relative 1e-10).  broken: m0_moment_terms(broken='no_eref_nb') must fail.  CPU, numpy/scipy, seconds."""
import os, sys, json
import numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
VMD = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/gfmc_fn_lattice'; sys.path.insert(0, VMD)
from vmc_moments import from_sums, lanczos_from_moments
import s3_lib as L3, pp2_lemma as PL, gfmc_b2 as G2
lat = PL.Lat(4, 'translations', J2=0.5); N = lat.N; BI, BJ, JB = np.asarray(lat.BI), np.asarray(lat.BJ), np.asarray(lat.JB, float)
st = np.array([s for s in range(1 << N) if bin(s).count('1') == N // 2], np.int64); idx = {int(s): k for k, s in enumerate(st)}; D = len(st)
spin = ((st[:, None] >> np.arange(N)) & 1) * 2 - 1; diag = 0.25 * np.sum(JB[None, :] * spin[:, BI] * spin[:, BJ], 1)
R, C, V = [], [], []
for k, s in enumerate(st):
    for b in range(len(BI)):
        if ((s >> BI[b]) & 1) != ((s >> BJ[b]) & 1): R.append(k); C.append(idx[int(s ^ (1 << int(BI[b])) ^ (1 << int(BJ[b])))]); V.append(0.5 * JB[b])
Hoff = sp.csr_matrix((V, (R, C)), shape=(D, D)); Hoff.sum_duplicates(); H = (Hoff + sp.diags(diag)).tocsr()
import scipy.sparse.linalg as sla
w, U = sla.eigsh(H, k=1, which='SA'); psi = U[:, 0]
A, _ = G2.marshall_sublattice(lat); m = G2.marshall_sign(spin, A)
rng = np.random.default_rng(3); v = m * np.abs(psi) ** 0.8 * (1 + 0.3 * rng.random(D)); v /= np.linalg.norm(v)
Hv = H @ v; EL = Hv / v; nb = (Hoff @ (v * EL)) / v; p = v ** 2
E_ref = float(np.sum(p * EL)) + 0.37                                               # deliberately off-centre reference
Hp = H - E_ref * sp.identity(D); x1 = Hp @ v; x2 = Hp @ x1
mom = (float(v @ x1), float(x1 @ x1), float(x1 @ x2), float(x2 @ x2))               # raw moments of H' in the normalised v
exact = lanczos_from_moments(mom, E_ref); out = dict(exact={k: float(exact[k]) for k in ('E', 'var', 'mu3', 'alpha', 'E1', 'E1_ritz')})
ok = True
for br in (None, 'no_eref_nb'):
    T = L3.m0_moment_terms(EL, nb, diag, E_ref, broken=br); S = (p[:, None] * T).sum(0); est = from_sums(S, E_ref)
    rel = {k: float(abs(est[k] - exact[k]) / max(1.0, abs(exact[k]))) for k in ('E', 'var', 'mu3', 'alpha', 'E1', 'E1_ritz')}
    chk = float(S[2] / S[5]); passed = max(rel.values()) < 1e-10 and abs(chk - 1) < 1e-10
    out['broken' if br else 'estimator'] = dict(rel=rel, check_h2=chk, passed=bool(passed)); print(('BROKEN ' if br else '') + f'max rel {max(rel.values()):.2e} check_h2 {chk:.12f} pass {passed}')
    ok &= passed if br is None else not passed
print(json.dumps(out['exact'])); print(f'S3M_M0_MOMENTS_KNOWN {"PASS" if ok else "FAIL"}')
