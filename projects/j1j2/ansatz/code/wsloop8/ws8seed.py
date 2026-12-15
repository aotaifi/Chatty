"""ws8seed.py: bond-transposition seeds z_b(x) = [P D_(Q_b f Q_b^T)](x) / [P D_f](x) for all 256 J1+J2 bonds of the 8x8 torus (docs/theory/2026-11-26_resting_energy.md item 78a),
P = the stored 1024-image projection, D_f = pair-product determinant det f[U, D] with image parity.  Per image g: F = f[U, D], Mi = F^{-1}, Delta f_b = Q f Q^T - f = v w^T + w v^T (v = e_i - e_j, w = -f v + kappa v, kappa = v^T f v / 2 = -f_ij),
so det F'/det F = det(I_2 + [[w^T Mf v, w^T Mf w], [v^T Mf v, v^T Mf w]]) (Mf[D_b, U_a] = Mi[b, a], zero elsewhere); with A = f Mf, B = Mf f, C = f Mf f every entry is a lookup.
Null seeds: general rank-2 symmetric changes R = u1 u2^T + u2 u1^T of f (same formula with v -> u1, w -> u2), z = P D_(f + R) / psi.
Images with a Gauss-Jordan pivot <= 1e-10 max|F| are skipped in the seeds (counted)."""
import numpy as np, numba as nb
import ws8lib  # sets sys.path
import ppsum8lib as S
from ppsum8lib import _decode, _gj_inv, n, N


@nb.njit(parallel=True, cache=True)
def pp_zb(f, codes, img, fl, bi, bj, nul):
    K = codes.size; nb_ = bi.size; ns = nul.shape[0]
    val = np.zeros(K); Z = np.zeros((K, nb_)); Zn = np.zeros((K, ns)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        posU = np.empty(N, np.int64); posD = np.empty(N, np.int64); Ac = np.empty((N, n)); Bc = np.empty((n, N)); y1 = np.empty(n); y2 = np.empty(n)
        code = codes[k]; s = 0.0
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] <= 1e-10 * fmx:
                nsing[k] += 1; continue
            for t in range(N):
                posU[t] = -1; posD[t] = -1
            for a in range(n):
                posU[U[a]] = a; posD[D[a]] = a
            for r in range(N):
                for a in range(n):
                    t = 0.0
                    for b in range(n): t += f[r, D[b]] * Fi[b, a]
                    Ac[r, a] = t
            for b in range(n):
                for t in range(N):
                    x = 0.0
                    for a in range(n): x += Fi[b, a] * f[U[a], t]
                    Bc[b, t] = x
            ed = e * det
            for q in range(nb_):
                i = bi[q]; j = bj[q]; kap = -f[i, j]
                # entries of Mf, A, B, C at (i,i),(j,j),(i,j),(j,i)
                vM = 0.0; vA = 0.0; vB = 0.0; vC = 0.0
                for m in range(4):
                    if m == 0: s_ = i; t_ = i; sg = 1.0
                    elif m == 1: s_ = j; t_ = j; sg = 1.0
                    elif m == 2: s_ = i; t_ = j; sg = -1.0
                    else: s_ = j; t_ = i; sg = -1.0
                    if posD[s_] >= 0 and posU[t_] >= 0: vM += sg * Fi[posD[s_], posU[t_]]
                    if posU[t_] >= 0: vA += sg * Ac[s_, posU[t_]]
                    if posD[s_] >= 0: vB += sg * Bc[posD[s_], t_]
                    cc = 0.0
                    for a in range(n): cc += Ac[s_, a] * f[U[a], t_]
                    vC += sg * cc
                p1 = -vA + kap * vM; p2 = vC - kap * vA - kap * vB + kap * kap * vM; p3 = vM; p4 = -vB + kap * vM
                Z[k, q] += ed * ((1 + p1) * (1 + p4) - p2 * p3)
            for q in range(ns):
                for a in range(n):
                    x1 = 0.0; x2 = 0.0
                    for b in range(n):
                        x1 += Fi[a, b] * nul[q, 0, U[b]]; x2 += Fi[a, b] * nul[q, 1, U[b]]
                    y1[a] = x1; y2[a] = x2
                m11 = 0.0; m12 = 0.0; m21 = 0.0; m22 = 0.0     # u_x^T Mf u_y = sum_b u_x[D_b] y_y[b]
                for b in range(n):
                    d1 = nul[q, 0, D[b]]; d2 = nul[q, 1, D[b]]
                    m11 += d1 * y1[b]; m12 += d1 * y2[b]; m21 += d2 * y1[b]; m22 += d2 * y2[b]
                # P=[u1_U, u2_U], Qt=[u2_D; u1_D]: entries (1,1)=u2 Mf u1, (1,2)=u2 Mf u2, (2,1)=u1 Mf u1, (2,2)=u1 Mf u2
                Zn[k, q] += ed * ((1 + m21) * (1 + m12) - m22 * m11)
        val[k] = s
    for k in range(K):
        pass
    return val, Z, Zn, nsing.sum()


def seeds(f, codes, nul=None):
    codes = np.ascontiguousarray(codes, np.uint64)
    if nul is None: nul = np.zeros((0, 2, N))
    val, Z, Zn, ns = pp_zb(np.ascontiguousarray(f, float), codes, S.IMG, S.FL, S.BI, S.BJ, np.ascontiguousarray(nul, float))
    return val, Z / val[:, None], Zn / val[:, None], int(ns)
