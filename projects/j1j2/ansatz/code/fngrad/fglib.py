"""fglib.py: log-derivatives O_k = d ln psi / d theta_k of the stored RBM x pair-product network (complex RBM, real pair product f, 'simple' projection,
guide = Re psi) and of its point-group projection P psi, streamed over configurations.  Reuses symk6lib (tables, log_psi) and ampstep6/amplib.
Parameters (real components, P = 2480 for the 6x6 net with M = 16 hidden units):
  f[36,36] (1296) | Re W[36,16] (576) | Im W (576) | Re b (16) | Im b (16);  blocks: PP = f, RBM = the other four.
Holomorphic derivative vector (complex) D = d ln psi_c / d (f, W, b): 1296 + 576 + 16 = 1888 columns; real-parameter derivatives of the real guide
Re psi_c are Re(psi_c D)/Re psi_c for f, Re W, Re b and -Im(psi_c D)/Re psi_c for Im W, Im b.
"""
import os, sys
import numpy as np
import numba as nb
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6')); sys.path.insert(0, os.path.join(HERE, '..', 'ampstep6'))
import symk6lib as S
from symk6lib import _logcosh, apply_tab

NS = 36; MH = 16; NF = NS * NS; NW = NS * MH; NC = NF + NW + MH           # complex derivative columns
NPAR = NF + 2 * NW + 2 * MH                                              # real parameters 2480


@njit(cache=True)
def _gj_inv(A, n, inv):
    """Gauss-Jordan with partial pivoting: A (n,n) destroyed, inv (n,n) filled; returns (sign, logabsdet)."""
    for i in range(n):
        for j in range(n): inv[i, j] = 1.0 if i == j else 0.0
    sign = 1.0; ld = 0.0
    for k in range(n):
        piv = k; mx = abs(A[k, k])
        for i in range(k + 1, n):
            v = abs(A[i, k])
            if v > mx: mx = v; piv = i
        if mx == 0.0: return 0.0, -np.inf
        if piv != k:
            for j in range(n):
                t = A[k, j]; A[k, j] = A[piv, j]; A[piv, j] = t
                t = inv[k, j]; inv[k, j] = inv[piv, j]; inv[piv, j] = t
            sign = -sign
        d = A[k, k]; ld += np.log(abs(d))
        if d < 0: sign = -sign
        r = 1.0 / d
        for j in range(n): A[k, j] *= r; inv[k, j] *= r
        for i in range(n):
            if i != k:
                f = A[i, k]
                if f != 0.0:
                    for j in range(n): A[i, j] -= f * A[k, j]; inv[i, j] -= f * inv[k, j]
    return sign, ld


@njit(parallel=True, cache=True)
def _val_grad(codes, IMG, FL, f, Wre, Wim, bre, bim, nchunk, out_l, out_D):
    N = IMG.shape[1]; n = N // 2; NI = IMG.shape[0]; M = bre.shape[0]; nn = codes.shape[0]
    for c in prange(nchunk):
        lo = c * nn // nchunk; hi = (c + 1) * nn // nchunk
        F = np.empty((n, n)); Fi = np.empty((NI, n, n)); U = np.empty((NI, n), np.int64); Dd = np.empty((NI, n), np.int64)
        z = np.empty(N); sig = np.empty(N); lg = np.empty(NI, np.complex128); th = np.empty((NI, M), np.complex128); zz = np.empty((NI, N))
        for i in range(lo, hi):
            code = codes[i]
            for s in range(N): sig[s] = 1.0 if ((code >> np.uint64(s)) & np.uint64(1)) else -1.0
            for g in range(NI):
                for s in range(N): z[s] = FL[g] * sig[IMG[g, s]]; zz[g, s] = z[s]
                nu = 0; nd = 0; inv = 0
                for s in range(N):
                    if z[s] > 0:
                        U[g, nu] = s; nu += 1; inv += nd
                    else:
                        Dd[g, nd] = s; nd += 1
                for a in range(n):
                    for b in range(n): F[a, b] = f[U[g, a], Dd[g, b]]
                sg, ld = _gj_inv(F, n, Fi[g])
                par = ((1 if sg < 0 else 0) + inv) % 2
                v = complex(ld, np.pi * par)
                for k in range(M):
                    tr = bre[k]; ti = bim[k]
                    for s in range(N):
                        tr += z[s] * Wre[s, k]; ti += z[s] * Wim[s, k]
                    t = complex(tr, ti); v += _logcosh(t)
                    e = np.exp(-2.0 * t) if t.real >= 0 else np.exp(2.0 * t)
                    th[g, k] = (1.0 - e) / (1.0 + e) if t.real >= 0 else -(1.0 - e) / (1.0 + e)
                lg[g] = v
            m = -np.inf
            for g in range(NI):
                if lg[g].real > m: m = lg[g].real
            acc = 0.0 + 0.0j
            for g in range(NI): acc += np.exp(lg[g] - m)
            out_l[i] = m + np.log(acc)
            for q in range(out_D.shape[1]): out_D[i, q] = 0.0
            for g in range(NI):
                w = np.exp(lg[g] - m) / acc
                for a in range(n):
                    for b in range(n): out_D[i, U[g, a] * N + Dd[g, b]] += w * Fi[g, b, a]
                for k in range(M):
                    tk = w * th[g, k]
                    out_D[i, N * N + N * M + k] += tk
                    for s in range(N): out_D[i, N * N + s * M + k] += zz[g, s] * tk


def val_grad(geo, codes, params, proj='simple', nchunk=None):
    IMG, FL = geo.images(proj); n = len(codes)
    l = np.empty(n, np.complex128); D = np.empty((n, NC), np.complex128)
    nchunk = nchunk or max(1, min(n, nb.get_num_threads() * 8))
    _val_grad(np.ascontiguousarray(codes), IMG, FL, np.ascontiguousarray(params['f'], np.float64), np.ascontiguousarray(params['Wre'], np.float64),
              np.ascontiguousarray(params['Wim'], np.float64), np.ascontiguousarray(params['bre'], np.float64), np.ascontiguousarray(params['bim'], np.float64), nchunk, l, D)
    return l, D


def real_O(l, D, rows=None):
    """l (n,) complex log psi_c, D (n,1888) holomorphic derivative -> (n, 2480) real-parameter log-derivative of Re psi_c (uncentred)."""
    ph = np.exp(1j * l.imag); den = (ph).real
    T = D * ph[:, None]
    O = np.empty((len(l), NPAR))
    O[:, :NF] = T[:, :NF].real; O[:, NF:NF + NW] = T[:, NF:NF + NW].real
    O[:, NF + NW:NF + 2 * NW] = -T[:, NF:NF + NW].imag
    O[:, NF + 2 * NW:NF + 2 * NW + MH] = T[:, NF + NW:].real
    O[:, NF + 2 * NW + MH:] = -T[:, NF + NW:].imag
    O /= den[:, None]
    return O


def O_proj(geo, codes, params, proj='simple', point=False):
    """real log-derivative matrix of psi (point=False) or of P psi = (1/8) sum_p psi(p x) (point=True) at the given codes; also returns log|Re psi| (scale m + log)."""
    if not point:
        l, D = val_grad(geo, codes, params, proj); return real_O(l, D), l
    ls = []; Ds = []
    for p in range(8):
        cp = _apply_tab_vec(geo.tabP, p, codes); l, D = val_grad(geo, cp, params, proj); ls.append(l); Ds.append(D)
    L = np.stack(ls); m = L.real.max(0); W = np.exp(L - m)                 # (8, n)
    tot = W.sum(0); Dn = sum(W[p][:, None] * Ds[p] for p in range(8)) / tot[:, None]
    return real_O(m + np.log(tot), Dn), m + np.log(tot)


@njit(parallel=True, cache=True)
def _apply_tab_vec(tab, k, codes):
    out = np.empty_like(codes)
    for i in prange(codes.shape[0]): out[i] = apply_tab(tab, k, codes[i])
    return out
