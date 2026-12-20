"""et6_lib.py: fused 6x6 kernel for EXACT TABLES item 3 (seed frame).  One inversion per image gives, for the fully projected pair product (images = T x C4v x flip, general f):
  val   = sum_g e det F                                  (the state, our normalisation)
  Jac   = d val / d f[u, d]  (N*N entries, index u*N + d)  (all pairing derivatives)
  S_b   = sum_g e det (Q_b f Q_b^T)[U, D]                (SEED-frame bond copy b; = sum_g e det F (1 + a + d + kappa); parallel pairs give -e det F)
  Dbl_p = 1/2 sum over the two orders of sum_g e det (Q_c Q_b f Q_b Q_c)[U, D]   for the listed bond pairs p = (b, c) (seed-frame double exchange)
All ratios det F'/det F are small (r+c <= 4) determinants of contractions of Fi, Ac = f[:, D] Fi and f (rows R and columns C of F replaced), validated against direct determinants in et6_unit.py.
F'[a, b] = f[pi U_a, pi D_b]; moved sites of pi are each in U or D, so r + c = number of moved sites <= 4."""
import os, sys
import numpy as np, numba as nb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'anatomy'))
from anat_lib import _decode, _gj_inv


@nb.njit(cache=True)
def _small_det(M, m):
    d = 1.0
    for k in range(m):
        p = k; mx = abs(M[k, k])
        for i in range(k + 1, m):
            if abs(M[i, k]) > mx: mx = abs(M[i, k]); p = i
        if mx == 0.0: return 0.0
        if p != k:
            for j in range(m):
                t = M[k, j]; M[k, j] = M[p, j]; M[p, j] = t
            d = -d
        d *= M[k, k]
        for i in range(k + 1, m):
            l = M[i, k] / M[k, k]
            for j in range(k, m): M[i, j] -= l * M[k, j]
    return d


@nb.njit(cache=True)
def ratio_perm(f, U, D, posU, posD, Fi, Ac, ms, ps, m, broken, Ra, tR, Cb, tC, Q, inR, dC, K):
    """det f[pi U, pi D] / det f[U, D]; pi moves ms[0..m-1] -> ps[0..m-1] (all other sites fixed).  broken = 1: drops the corner term (known-case control)."""
    n = U.shape[0]
    r = 0; c = 0
    for q in range(m):
        s = ms[q]
        if posU[s] >= 0:
            Ra[r] = posU[s]; tR[r] = ps[q]; r += 1
        else:
            Cb[c] = posD[s]; tC[c] = ps[q]; c += 1
    if r + c == 0: return 1.0
    for al in range(n):
        inR[al] = False
        for q in range(4): dC[al, q] = 0.0
    for p in range(r): inR[Ra[p]] = True
    for p in range(r):
        for g in range(n):
            x = Ac[tR[p], g]
            if g == Ra[p]: x -= 1.0
            for q in range(c):
                x += (f[tR[p], tC[q]] - f[tR[p], D[Cb[q]]]) * Fi[Cb[q], g]
            Q[p, g] = x
    for al in range(n):
        if not inR[al]:
            for q in range(c): dC[al, q] = f[U[al], tC[q]] - f[U[al], D[Cb[q]]]
    for p in range(r):
        for p2 in range(r): K[p, p2] = (1.0 if p == p2 else 0.0) + Q[p, Ra[p2]]
        for q in range(c):
            x = 0.0
            for al in range(n): x += Q[p, al] * dC[al, q]
            K[p, r + q] = x
    for q in range(c):
        for p2 in range(r): K[r + q, p2] = Fi[Cb[q], Ra[p2]]
        for q2 in range(c):
            x = 0.0
            for al in range(n): x += Fi[Cb[q], al] * dC[al, q2]
            K[r + q, r + q2] = (1.0 if q == q2 else 0.0) + x
    if broken == 1 and r > 0 and c > 0:
        for p in range(r):
            for q in range(c): K[p, r + q] = 0.0
    for p in range(r + c):
        for q in range(r + c):
            if p >= r or q >= r:
                pass
    return _small_det(K, r + c)


@nb.njit(parallel=True, cache=True)
def fused(f, codes, img, fl, MSb, PSb, MMb, MSd, PSd, MMd, NVd, broken):
    """MSb/PSb/MMb: moved sites / targets / count for each single bond (nb, 4) (nb,4) (nb,); MSd/PSd (npair, 2, 4), MMd (npair, 2), NVd (npair,) number of distinct orders (1 or 2)."""
    K = codes.size; N = f.shape[0]; n = N // 2; nb_ = MSb.shape[0]; npair = MSd.shape[0]
    val = np.zeros(K); Jac = np.zeros((K, N * N)); S = np.zeros((K, nb_)); Dbl = np.zeros((K, max(npair, 1))); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        posU = np.empty(N, np.int64); posD = np.empty(N, np.int64); Ac = np.empty((N, n)); s = 0.0; code = codes[k]
        Ra = np.empty(4, np.int64); tR = np.empty(4, np.int64); Cb = np.empty(4, np.int64); tC = np.empty(4, np.int64); Qs = np.empty((4, n)); inR = np.zeros(n, np.bool_); dC = np.zeros((n, 4)); Ks = np.zeros((8, 8))
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] <= 1e-10 * fmx:
                nsing[k] += 1; continue
            ed = e * det
            for t in range(N):
                posU[t] = -1; posD[t] = -1
            for a in range(n):
                posU[U[a]] = a; posD[D[a]] = a
            for a in range(n):
                for b in range(n): Jac[k, U[a] * N + D[b]] += ed * Fi[b, a]
            for t in range(N):
                for ga in range(n):
                    x = 0.0
                    for b in range(n): x += f[t, D[b]] * Fi[b, ga]
                    Ac[t, ga] = x
            for q in range(nb_):
                i = MSb[q, 0]; j = MSb[q, 1]
                if (posU[i] >= 0) == (posU[j] >= 0): S[k, q] -= ed
                else: S[k, q] += ed * ratio_perm(f, U, D, posU, posD, Fi, Ac, MSb[q], PSb[q], 2, broken, Ra, tR, Cb, tC, Qs, inR, dC, Ks)
            for p in range(npair):
                acc = 0.0
                for v2 in range(NVd[p]): acc += ratio_perm(f, U, D, posU, posD, Fi, Ac, MSd[p, v2], PSd[p, v2], MMd[p, v2], broken, Ra, tR, Cb, tC, Qs, inR, dC, Ks)
                Dbl[k, p] += ed * acc / NVd[p]
        val[k] = s
    return val, Jac, S, Dbl, nsing.sum()


def bond_tables(lat):
    nb_ = lat.nb; MS = np.zeros((nb_, 4), np.int64); PS = np.zeros((nb_, 4), np.int64)
    for q in range(nb_):
        MS[q, 0], MS[q, 1] = lat.BI[q], lat.BJ[q]; PS[q, 0], PS[q, 1] = lat.BJ[q], lat.BI[q]
    return MS, PS, np.full(nb_, 2, np.int64)


def perm_of(lat, q):
    p = np.arange(lat.N); i, j = lat.BI[q], lat.BJ[q]; p[i], p[j] = j, i; return p


def pair_tables(lat, pairs):
    """pi = pi_b o pi_c and pi_c o pi_b (second omitted when the bonds are disjoint: equal)."""
    npair = len(pairs); MS = np.zeros((npair, 2, 4), np.int64); PS = np.zeros((npair, 2, 4), np.int64); MM = np.zeros((npair, 2), np.int64); NV = np.ones(npair, np.int64)
    for t, (b, c) in enumerate(pairs):
        pb, pc = perm_of(lat, b), perm_of(lat, c); vs = [pb[pc]]
        if len({lat.BI[b], lat.BJ[b]} & {lat.BI[c], lat.BJ[c]}): vs.append(pc[pb]); NV[t] = 2
        for v, pi in enumerate(vs):
            mv = np.flatnonzero(pi != np.arange(lat.N)); assert len(mv) <= 4
            MS[t, v, :len(mv)] = mv; PS[t, v, :len(mv)] = pi[mv]; MM[t, v] = len(mv)
    return MS, PS, MM, NV
