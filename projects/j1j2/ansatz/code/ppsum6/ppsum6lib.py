"""ppsum6lib.py: sums of fully projected singlet pair products on the exact 6x6 sector (k=0, A1, spin-flip even; J2 = 0.5),
for the SAMPLED repeated-copy test (FN-lead decision 2026-12-09; run dir runs/j1j2/ppsum_6x6).

Term t: P psi_{f_t}(x) = sum_{576 g} par(g x) det f_t[U(g x), D(g x)], g = 36 translations x 8 point ops x spin flip, the pp6lib/sym6np image
and parity convention (z_g[s] = FL_g sigma[IMG_g[s]], U/D = up/down sites increasing, par = (-1)^{#(down j < up i)}); for a
translation-invariant f it equals pp6lib.psi_block (36 x 16 images), checked in known6.py. f_t real symmetric (singlet) with zero diagonal,
parameters x_t = upper triangle (630). Stored state psi = sum_t c_t P psi_{f_t}; amplitudes per configuration at the 15.8M orbit
representatives, inner products weighted by the orbit sizes n_r (pp6lib).
Exchange identity: P_b psi_f = -psi_{f^b}, f^b = f with rows AND columns of the bond's two sites swapped.
Kernels (numba, parallel over configurations): values of several terms (LU), value + Jacobian d/dx of one term (Gauss-Jordan; adjugate by
SVD when |det| <= 1e-9 x Hadamard bound).
"""
import os, sys, time
import numpy as np
import numba as nb

HERE = os.path.dirname(os.path.abspath(__file__))
PP6 = os.path.join(os.path.dirname(HERE), 'pp6_exact')
if PP6 not in sys.path: sys.path.insert(0, PP6)
import pp6lib as L6          # noqa: E402

L = 6; N = 36; n = 18
E0 = L6.E0
IU, JU = np.triu_indices(N, 1)
NX = len(IU)                  # 630


def _images():
    PG = L6.V.PG
    site = lambda x, y: (x % L) + L * (y % L)
    T = []
    for ty in range(L):
        for tx in range(L):
            T.append(np.array([site(i % L + tx, i // L + ty) for i in range(N)]))
    IMG = []; FL = []
    for fl in (1, -1):
        for p in PG:
            for t in T:
                IMG.append(p[t]); FL.append(fl)
    return np.array(IMG, np.int64), np.array(FL, np.int64)


IMG, FL = _images()
NG = len(IMG)


def group_closed():
    """the 288 site permutations form a group (closure under composition), all distinct."""
    S = {tuple(p) for p in IMG[:NG // 2]}
    ok = len(S) == NG // 2
    for a in IMG[:NG // 2][::7]:
        for b in IMG[:NG // 2][::5]:
            ok &= tuple(a[b]) in S
    return bool(ok)


def x_to_f(x):
    f = np.zeros((N, N)); f[IU, JU] = x; f[JU, IU] = x
    return f


def f_to_x(f):
    return 0.5 * (f[IU, JU] + f[JU, IU])


def swap_f(f, a, b, rows_only=False):
    p = np.arange(N); p[a], p[b] = b, a
    return f[p] if rows_only else f[np.ix_(p, p)]


@nb.njit(cache=True)
def _decode(code, img_g, fl, U, D):
    nu = 0; nd = 0; par = 0
    for s in range(N):
        up = (code >> np.uint64(img_g[s])) & np.uint64(1)
        if fl < 0: up = np.uint64(1) - up
        if up:
            U[nu] = s; nu += 1; par += nd
        else:
            D[nd] = s; nd += 1
    return 1.0 - 2.0 * (par & 1)


@nb.njit(cache=True)
def _lu_det(A):
    m = A.shape[0]; det = 1.0
    for k in range(m):
        p = k; mx = abs(A[k, k])
        for i in range(k + 1, m):
            if abs(A[i, k]) > mx:
                mx = abs(A[i, k]); p = i
        if mx == 0.0:
            return 0.0
        if p != k:
            for j in range(k, m):
                t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t
            det = -det
        piv = A[k, k]; det *= piv; inv = 1.0 / piv
        for i in range(k + 1, m):
            l = A[i, k] * inv
            if l != 0.0:
                for j in range(k + 1, m):
                    A[i, j] -= l * A[k, j]
    return det


@nb.njit(cache=True)
def _gj_inv(A, Ainv):
    m = A.shape[0]; det = 1.0
    for i in range(m):
        for j in range(m):
            Ainv[i, j] = 1.0 if i == j else 0.0
    for k in range(m):
        p = k; mx = abs(A[k, k])
        for i in range(k + 1, m):
            if abs(A[i, k]) > mx:
                mx = abs(A[i, k]); p = i
        if mx == 0.0:
            return 0.0
        if p != k:
            for j in range(m):
                t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t
                t = Ainv[k, j]; Ainv[k, j] = Ainv[p, j]; Ainv[p, j] = t
            det = -det
        piv = A[k, k]; det *= piv; inv = 1.0 / piv
        for j in range(m):
            A[k, j] *= inv; Ainv[k, j] *= inv
        for i in range(m):
            if i != k:
                l = A[i, k]
                if l != 0.0:
                    for j in range(m):
                        A[i, j] -= l * A[k, j]; Ainv[i, j] -= l * Ainv[k, j]
    return det


@nb.njit(parallel=True, cache=True)
def pp_values(fs, codes, img, fl):
    """out[k, t] = sum_g par det fs[t][U(g x_k), D(g x_k)]  (fs: (T, N, N))."""
    K = codes.size; T = fs.shape[0]; out = np.zeros((K, T)); G = img.shape[0]
    nch = 4 * nb.get_num_threads(); ch = (K + nch - 1) // nch
    for c in nb.prange(nch):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n))
        for k in range(c * ch, min(K, (c + 1) * ch)):
            code = codes[k]
            for g in range(G):
                e = _decode(code, img[g], fl[g], U, D)
                for t in range(T):
                    for a in range(n):
                        for b in range(n):
                            F[a, b] = fs[t, U[a], D[b]]
                    out[k, t] += e * _lu_det(F)
    return out


@nb.njit(parallel=True, cache=True)
def pp_valjac(f, codes, img, fl, iu, ju):
    """value (K,) and Jacobian (K, 630) w.r.t. the upper-triangle parameters of the symmetric f (d/df_ij + d/df_ji)."""
    K = codes.size; G = img.shape[0]; val = np.zeros(K); jac = np.zeros((K, iu.size)); nsvd = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); F0 = np.empty((n, n)); Fi = np.empty((n, n))
        Gd = np.zeros((N, N)); code = codes[k]; s = 0.0
        for g in range(G):
            e = _decode(code, img[g], fl[g], U, D)
            had = 1.0
            for a in range(n):
                rn = 0.0
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v; F0[a, b] = v; rn += v * v
                had *= np.sqrt(rn)
            det = _gj_inv(F, Fi)
            s += e * det
            if abs(det) > 1e-9 * had:
                for a in range(n):
                    for b in range(n):
                        Gd[U[a], D[b]] += e * det * Fi[b, a]
            else:
                nsvd[k] += 1
                Us, sv, Vt = np.linalg.svd(F0)
                sg = np.linalg.det(Us) * np.linalg.det(Vt)
                co = np.empty(n)
                for i in range(n):
                    pr = 1.0
                    for j in range(n):
                        if j != i: pr *= sv[j]
                    co[i] = pr
                for a in range(n):
                    for b in range(n):
                        t = 0.0
                        for i in range(n):
                            t += Us[a, i] * co[i] * Vt[i, b]
                        Gd[U[a], D[b]] += e * sg * t
        val[k] = s
        for q in range(iu.size):
            jac[k, q] = Gd[iu[q], ju[q]] + Gd[ju[q], iu[q]]
    return val, jac, nsvd.sum()


def values(fs, codes, block=200000, log=None):
    fs = np.ascontiguousarray(np.asarray(fs, np.float64).reshape(-1, N, N)); codes = np.ascontiguousarray(codes, dtype=np.uint64)
    out = np.empty((len(codes), len(fs))); t0 = time.time()
    for i in range(0, len(codes), block):
        out[i:i + block] = pp_values(fs, codes[i:i + block], IMG, FL)
        if log and (i // block) % 10 == 0: log(f'PROGRESS values {i + block}/{len(codes)} {time.time() - t0:.0f}s')
    return out


def valjac(f, codes):
    return pp_valjac(np.ascontiguousarray(f, np.float64), np.ascontiguousarray(codes, dtype=np.uint64), IMG, FL, IU, JU)


def bond_lists():
    """J1 bonds (72) and J2 bonds (72) of the 6x6 torus, vmc6.BONDS order; class labels under translations x C2 (inversion):
    0 J1x, 1 J1y, 2 J2(1,1), 3 J2(1,-1)."""
    B = L6.V.BONDS; cls = np.repeat([0, 1], 1)[:0]
    lab = []
    for k in range(len(B)):
        if k < 72: lab.append(0 if k % 2 == 0 else 1)
        else: lab.append(2 if k % 2 == 0 else 3)
    return B, np.array(lab)
