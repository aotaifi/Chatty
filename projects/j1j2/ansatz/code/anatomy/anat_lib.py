"""anat_lib.py: LOST PART ANATOMY (theory item 89, 2026-12-17), generic L (6 or 8), square J1-J2 torus.
Per row x and antiparallel bond b = (i, j): for every image g of the stored projection, F = f[U, D], Fi = F^-1, v = e_i - e_j, w = -f v + kappa0 v (kappa0 = -f_ij), and the 2x2
matrix  M_b = [[a, b], [c, d]] = [[w^T Mf v, w^T Mf w], [v^T Mf v, v^T Mf w]]  (Mf[D_b, U_a] = Fi[b, a]), the rank-2 change Delta f_b = v w^T + w v^T = Q f Q^T - f
(ws8seed.pp_zb, same lookups).  det(1 + M) = 1 + a + d + kappa, kappa = a d - b c.  a = row change alone (up electron hops), d = column change alone (down electron hops).
The projected state is psi = sum_g e_g det F_g; the image-summed pieces are  A_b = sum_g e_g det_g a_g / psi,  D_b, K_b (connected), BC_b = sum_g w_g b_g c_g.
det(1 + M) = -psi(P_b x)/psi(x) per image (rbmpp_lib: psi(z') / psi(z) = -det F'/det F), so the physical exchange ratio is  psi(x_b)/psi(x) = -(1 + A_b + D_b + K_b).
Parallel-spin bonds: no exchange term, not computed (zero).  Images with a Gauss-Jordan pivot <= 1e-10 max|F| are skipped in the bond pieces (counted in nsing).
Also: valjac (value and Jacobian wrt the upper-triangle parameters of a symmetric f, as ppsum8lib.pp_valjac) for any L."""
import numpy as np, numba as nb
HERE = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
import sys; sys.path.insert(0, HERE)


@nb.njit(cache=True)
def _gj_inv(A, Ainv, mp):
    m = A.shape[0]; det = 1.0; mp[0] = np.inf
    for i in range(m):
        for j in range(m):
            Ainv[i, j] = 1.0 if i == j else 0.0
    for k in range(m):
        p = k; mx = abs(A[k, k])
        for i in range(k + 1, m):
            if abs(A[i, k]) > mx:
                mx = abs(A[i, k]); p = i
        if mx == 0.0:
            mp[0] = 0.0
            return 0.0
        if p != k:
            for j in range(m):
                t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t
                t = Ainv[k, j]; Ainv[k, j] = Ainv[p, j]; Ainv[p, j] = t
            det = -det
        piv = A[k, k]; det *= piv; inv = 1.0 / piv
        if abs(piv) < mp[0]: mp[0] = abs(piv)
        for j in range(m):
            A[k, j] *= inv; Ainv[k, j] *= inv
        for i in range(m):
            if i != k:
                l = A[i, k]
                if l != 0.0:
                    for j in range(m):
                        A[i, j] -= l * A[k, j]; Ainv[i, j] -= l * Ainv[k, j]
    return det


@nb.njit(cache=True)
def _decode(code, img_g, fl, U, D):
    N = img_g.shape[0]; nu = 0; nd = 0; par = 0
    for s in range(N):
        up = (code >> np.uint64(img_g[s])) & np.uint64(1)
        if fl < 0: up = np.uint64(1) - up
        if up:
            U[nu] = s; nu += 1; par += nd
        else:
            D[nd] = s; nd += 1
    return 1.0 - 2.0 * (par & 1)


class Lat:
    def __init__(self, L, J2=0.5):
        self.L = L; self.N = N = L * L; self.n = N // 2
        site = lambda x, y: (x % L) + L * (y % L)
        self.site = site
        def pm(f):
            p = np.empty(N, np.int64)
            for y in range(L):
                for x in range(L):
                    xx, yy = f(x, y); p[site(x, y)] = site(xx, yy)
            return p
        c4 = pm(lambda x, y: (-y, x)); sx = pm(lambda x, y: (-x, y)); r = np.arange(N); pts = []
        for k in range(4):
            for refl in (False, True):
                q = r.copy()
                for _ in range(k): q = c4[q]
                if refl: q = sx[q]
                pts.append(q)
        G = []
        for ty in range(L):
            for tx in range(L):
                t = pm(lambda x, y: (x + tx, y + ty))
                for q in pts: G.append(t[q])
        G = np.array(G); self.G = G
        self.IMG = np.concatenate([G, G]).astype(np.int64); self.INV = np.argsort(self.IMG, axis=1).astype(np.int64); self.FL = np.concatenate([np.ones(len(G), np.int64), -np.ones(len(G), np.int64)])
        bl = []
        for y in range(L):
            for x in range(L):
                i = site(x, y); bl += [(i, site(x + 1, y)), (i, site(x, y + 1))]
        nn = len(bl)
        for y in range(L):
            for x in range(L):
                i = site(x, y); bl += [(i, site(x + 1, y + 1)), (i, site(x + 1, y - 1))]
        self.BI = np.array([b[0] for b in bl], np.int64); self.BJ = np.array([b[1] for b in bl], np.int64)
        self.JB = np.array([1.0] * nn + [J2] * (len(bl) - nn)); self.nb = len(bl); self.nn = nn
        self.IU, self.JU = np.triu_indices(N, 1)
        # bond class: 0 J1x, 1 J1y, 2 J2 d+, 3 J2 d-
        self.cls = np.array([(q % 2) if q < nn else 2 + (q % 2) for q in range(self.nb)])
        # bond centre coordinates (minimum image, in lattice units)
        xs = np.arange(N) % L; ys = np.arange(N) // L
        def mid(a, b, Lx):
            d = (b - a + Lx // 2) % Lx - Lx // 2
            return (a + d / 2.0) % Lx
        self.cx = np.array([mid(xs[i], xs[j], L) for i, j in zip(self.BI, self.BJ)]); self.cy = np.array([mid(ys[i], ys[j], L) for i, j in zip(self.BI, self.BJ)])


def unpack(words, N):
    w = np.asarray(words, np.uint64)
    return (((w[:, None] >> np.arange(N, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.float64) * 2 - 1)


@nb.njit(parallel=True, cache=True)
def kap_rows(f, codes, img, fl, bi, bj, inv, phys):
    """image-summed, UNNORMALISED sums over the antiparallel bonds: val = sum_g e det; SA, SD, SK, SBC = sum_g e det (a, d, a d - b c, b c); SZ = sum_g e det (1 + a)(1 + d) - b c exact det ratio (check)."""
    K = codes.size; nb_ = bi.size; N = f.shape[0]; n = N // 2
    val = np.zeros(K); SA = np.zeros((K, nb_)); SD = np.zeros((K, nb_)); SK = np.zeros((K, nb_)); SBC = np.zeros((K, nb_)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        posU = np.empty(N, np.int64); posD = np.empty(N, np.int64); Ac = np.empty((N, n)); Bc = np.empty((n, N))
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
                i = bi[q]; j = bj[q]
                if phys:
                    i = inv[g, i]; j = inv[g, j]
                if (posU[i] >= 0) == (posU[j] >= 0):          # parallel in this image: det(1+M) = -1 (seed frame only; never happens in the physical frame)
                    SA[k, q] += ed * (-2.0)
                    continue
                kap = -f[i, j]; vM = 0.0; vA = 0.0; vB = 0.0; vC = 0.0
                for m in range(4):
                    if m == 0:
                        s_ = i; t_ = i; sg = 1.0
                    elif m == 1:
                        s_ = j; t_ = j; sg = 1.0
                    elif m == 2:
                        s_ = i; t_ = j; sg = -1.0
                    else:
                        s_ = j; t_ = i; sg = -1.0
                    if posD[s_] >= 0 and posU[t_] >= 0: vM += sg * Fi[posD[s_], posU[t_]]
                    if posU[t_] >= 0: vA += sg * Ac[s_, posU[t_]]
                    if posD[s_] >= 0: vB += sg * Bc[posD[s_], t_]
                    cc = 0.0
                    for a in range(n): cc += Ac[s_, a] * f[U[a], t_]
                    vC += sg * cc
                p1 = -vA + kap * vM; p2 = vC - kap * vA - kap * vB + kap * kap * vM; p3 = vM; p4 = -vB + kap * vM
                SA[k, q] += ed * p1; SD[k, q] += ed * p4; SK[k, q] += ed * (p1 * p4 - p2 * p3); SBC[k, q] += ed * (p2 * p3)
        val[k] = s
    return val, SA, SD, SK, SBC, nsing.sum()


def pieces(f, codes, lat, img=None, fl=None, phys=True, inv=None):
    """normalised bond pieces of the pair-product (projected) state: returns val, A, D, K, BC (K_rows, nb), nsing.  img/fl default to the full projection."""
    img = lat.IMG if img is None else img; fl = lat.FL if fl is None else fl
    codes = np.ascontiguousarray(codes, np.uint64)
    val, SA, SD, SK, SBC, ns = kap_rows(np.ascontiguousarray(f, float), codes, img, fl, lat.BI, lat.BJ, lat.INV if inv is None else inv, bool(phys))
    return val, SA, SD, SK, SBC, int(ns)


def anti_mask(codes, lat):
    s = unpack(codes, lat.N); return (s[:, lat.BI] * s[:, lat.BJ]) < 0


def diag_energy(codes, lat):
    s = unpack(codes, lat.N); return 0.25 * (s[:, lat.BI] * s[:, lat.BJ] * lat.JB[None]).sum(1)


@nb.njit(parallel=True, cache=True)
def valjac(f, codes, img, fl, iu, ju):
    """value and Jacobian wrt the upper triangle of the symmetric f (d/df_ij + d/df_ji); SVD adjugate if a pivot <= 1e-10 max|F|."""
    K = codes.size; N = f.shape[0]; n = N // 2; val = np.zeros(K); jac = np.zeros((K, iu.size)); nsvd = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); F0 = np.empty((n, n)); Fi = np.empty((n, n)); Gd = np.zeros((N, N)); mp = np.empty(1); s = 0.0
        code = codes[k]
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v; F0[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] > 1e-10 * fmx:
                for a in range(n):
                    for b in range(n): Gd[U[a], D[b]] += e * det * Fi[b, a]
            else:
                nsvd[k] += 1
                Us, sv, Vt = np.linalg.svd(F0); sg = np.linalg.det(Us) * np.linalg.det(Vt); co = np.empty(n)
                for a in range(n):
                    pr = 1.0
                    for b in range(n):
                        if b != a: pr *= sv[b]
                    co[a] = pr
                for a in range(n):
                    for b in range(n):
                        t = 0.0
                        for m in range(n): t += Us[a, m] * co[m] * Vt[m, b]
                        Gd[U[a], D[b]] += e * sg * t
        val[k] = s
        for q in range(iu.size): jac[k, q] = Gd[iu[q], ju[q]] + Gd[ju[q], iu[q]]
    return val, jac, nsvd.sum()


def logder(f, codes, lat, chunk=4096):
    cc = np.ascontiguousarray(codes, np.uint64); val = np.empty(len(cc)); jac = np.empty((len(cc), len(lat.IU)))
    for a in range(0, len(cc), chunk):
        v, J, _ = valjac(np.ascontiguousarray(f, float), cc[a:a + chunk], lat.IMG, lat.FL, lat.IU, lat.JU); val[a:a + chunk] = v; jac[a:a + chunk] = J
    return val, jac / val[:, None]


@nb.njit(parallel=True, cache=True)
def kap_rows_gen(f, codes, img, fl, bi, bj, inv, phys):
    """same outputs as kap_rows for a GENERAL f (not symmetric, any diagonal; the 6x6 stored f): the antiparallel exchange (up u0 -> d0, down d0 -> u0) is the replacement of ROW r (u0) by
    rho_b = f[d0, D'_b] - F[r, b] (D' = D with d0 -> u0) and COLUMN s (d0) by gamma_a = f[U_a, u0] - F[a, s] (a != r): F' = F + e_r rho^T + gamma e_s^T,
    M = [[rho^T Fi e_r, rho^T Fi gamma], [Fi[s, r], e_s^T Fi gamma]] = [[a, b], [c, d]]."""
    K = codes.size; nb_ = bi.size; N = f.shape[0]; n = N // 2
    val = np.zeros(K); SA = np.zeros((K, nb_)); SD = np.zeros((K, nb_)); SK = np.zeros((K, nb_)); SBC = np.zeros((K, nb_)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        posU = np.empty(N, np.int64); posD = np.empty(N, np.int64); rho = np.empty(n); gam = np.empty(n); tv = np.empty(n)
        code = codes[k]; s = 0.0
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            F0 = F.copy()
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] <= 1e-10 * fmx:
                nsing[k] += 1; continue
            for t in range(N):
                posU[t] = -1; posD[t] = -1
            for a in range(n):
                posU[U[a]] = a; posD[D[a]] = a
            ed = e * det
            for q in range(nb_):
                i = bi[q]; j = bj[q]
                if phys:
                    i = inv[g, i]; j = inv[g, j]
                if (posU[i] >= 0) == (posU[j] >= 0):          # parallel in this image: det(1+M) = -1 (seed frame only; never happens in the physical frame)
                    SA[k, q] += ed * (-2.0)
                    continue
                if posU[i] >= 0:
                    u0 = i; d0 = j
                else:
                    u0 = j; d0 = i
                r = posU[u0]; sp = posD[d0]
                for b in range(n):
                    rho[b] = f[d0, (u0 if b == sp else D[b])] - F0[r, b]
                for a in range(n):
                    gam[a] = 0.0 if a == r else f[U[a], u0] - F0[a, sp]
                aa = 0.0
                for b in range(n): aa += rho[b] * Fi[b, r]
                dd = 0.0
                for a in range(n): dd += Fi[sp, a] * gam[a]
                for b in range(n):
                    t = 0.0
                    for a in range(n): t += Fi[b, a] * gam[a]
                    tv[b] = t
                bb = 0.0
                for b in range(n): bb += rho[b] * tv[b]
                cc = Fi[sp, r]
                SA[k, q] += ed * aa; SD[k, q] += ed * dd; SK[k, q] += ed * (aa * dd - bb * cc); SBC[k, q] += ed * (bb * cc)
        val[k] = s
    return val, SA, SD, SK, SBC, nsing.sum()


def pieces_gen(f, codes, lat, img=None, fl=None, phys=True, inv=None):
    img = lat.IMG if img is None else img; fl = lat.FL if fl is None else fl
    val, SA, SD, SK, SBC, ns = kap_rows_gen(np.ascontiguousarray(f, float), np.ascontiguousarray(codes, np.uint64), img, fl, lat.BI, lat.BJ, lat.INV if inv is None else inv, bool(phys))
    return val, SA, SD, SK, SBC, int(ns)


@nb.njit(parallel=True, cache=True)
def valjac_full(f, codes, img, fl):
    """value and Jacobian wrt all N*N entries of a general f (index u*N+v)."""
    K = codes.size; N = f.shape[0]; n = N // 2; val = np.zeros(K); jac = np.zeros((K, N * N))
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1); s = 0.0
        for g in range(img.shape[0]):
            e = _decode(codes[k], img[g], fl[g], U, D)
            for a in range(n):
                for b in range(n): F[a, b] = f[U[a], D[b]]
            det = _gj_inv(F, Fi, mp); s += e * det
            for a in range(n):
                for b in range(n): jac[k, U[a] * N + D[b]] += e * det * Fi[b, a]
        val[k] = s
    return val, jac
