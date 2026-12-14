"""ws8kern.py: ppsum8lib.pp_hpsi with the per-bond off-diagonal values psi(x^b) returned (generated from ppsum8lib.pp_hpsi by text patch; checked against it in ws8test.py)."""
import numpy as np
import numba as nb
from ppsum8lib import _decode, _gj_inv, _lu_det, N, n


@nb.njit(parallel=True, cache=True)
def pp_hpsi_off(fs, cs, codes, img, fl, inv, bi, bj, jb):
    """As ppsum8lib.pp_hpsi, plus off[k, b] = value of psi at x^b (0 for parallel bonds; for T=1, cs=[1], one image = psi(y_b)).  psi(x) = sum_t cs[t] P psi_{f_t}(x) and (H psi)(x).  Per image: Gauss-Jordan inverse; per antiparallel bond the rank-2 ratio.
    A (numerically) singular image matrix (smallest pivot <= 1e-10 x max|F|) falls back to direct LU determinants at the swapped images
    (counted in nsing)."""
    K = codes.size; T = fs.shape[0]; G = img.shape[0]; NB = bi.size
    psi = np.zeros(K); hpsi = np.zeros(K); nsing = np.zeros(K, np.int64); offo = np.zeros((K, NB))
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); F2 = np.empty((n, n))
        pos = np.empty(N, np.int64); z = np.empty(N, np.int64)
        R = np.empty((N, n))
        off = np.zeros(NB); code = codes[k]; s = 0.0; mp = np.empty(1)
        sig = np.empty(N, np.int64)
        for p in range(N):
            sig[p] = 1 if ((code >> np.uint64(p)) & np.uint64(1)) else -1
        hd = 0.0
        for b in range(NB):
            hd += 0.25 * jb[b] * sig[bi[b]] * sig[bj[b]]
        for g in range(G):
            e = _decode(code, img[g], fl[g], U, D)
            for a in range(n):
                pos[U[a]] = a; z[U[a]] = 1
            for a in range(n):
                pos[D[a]] = a; z[D[a]] = -1
            for t in range(T):
                fmx = 0.0
                for a in range(n):
                    for b in range(n):
                        v = fs[t, U[a], D[b]]; F[a, b] = v
                        if abs(v) > fmx: fmx = abs(v)
                det = _gj_inv(F, Fi, mp)
                w = cs[t] * e * det
                s += w
                sing = mp[0] <= 1e-10 * fmx
                if not sing:
                    for q in range(N):
                        for j in range(n):
                            R[q, j] = 0.0
                        for i in range(n):
                            fv = fs[t, q, D[i]]
                            if fv != 0.0:
                                for j in range(n):
                                    R[q, j] += fv * Fi[i, j]
                for bnd in range(NB):
                    p = bi[bnd]; q = bj[bnd]
                    if sig[p] == sig[q]: continue
                    ap = inv[g, p]; aq = inv[g, q]
                    if z[ap] > 0:
                        ua = ap; db = aq
                    else:
                        ua = aq; db = ap
                    kk = pos[ua]; ll = pos[db]
                    if sing:
                        nsing[k] += 1
                        for a in range(n):
                            ra = db if a == kk else U[a]
                            for b in range(n):
                                cb = ua if b == ll else D[b]
                                F2[a, b] = fs[t, ra, cb]
                        off[bnd] += -cs[t] * e * _lu_det(F2)
                        continue
                    # r_j = f[db, D'_j] - f[ua, D_j] (D'_ll = ua); c_i = f[U_i, ua] - f[U_i, db] (i != kk), c_kk = 0.
                    # r^T G = R[db] - R[ua] + (f[db, ua] - f[db, db]) G[ll, :],  R = f[:, D] G (per image, below)
                    cf = fs[t, db, ua] - fs[t, db, db]
                    m11 = 1.0; m12 = 0.0; m22 = 1.0
                    for i in range(n):
                        ci = 0.0 if i == kk else fs[t, U[i], ua] - fs[t, U[i], db]
                        rg = R[db, i] - R[ua, i] + cf * Fi[ll, i]
                        m12 += rg * ci; m22 += Fi[ll, i] * ci
                        if i == kk: m11 += rg
                    m21 = Fi[ll, kk]
                    off[bnd] += -w * (m11 * m22 - m12 * m21)
        psi[k] = s
        h = hd * s
        for bnd in range(NB):
            h += 0.5 * jb[bnd] * off[bnd]
        hpsi[k] = h
        for bnd in range(NB): offo[k, bnd] = off[bnd]
    return psi, hpsi, nsing.sum(), offo


