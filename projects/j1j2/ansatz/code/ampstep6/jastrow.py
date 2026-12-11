"""jastrow.py: Born-weighted R^2 of y = ln(psi_final/psi_start) captured by a two-body Jastrow  sum_{i<j} J_ij s_i s_j + const.
For a translation-invariant target and weight, the least-squares optimum over free J_ij is translation invariant, so the fit is over the
displacement correlators C_d(u) = sum_i s_i s_{i+d} (one per class {d, -d}) plus a constant (the sum of all C_d is constant at Sz = 0: pinv).
"""
import os, sys
import numpy as np
from numba import njit, prange
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'symK6'))
import symk6lib as S


@njit(inline='always')
def _popcnt(x):
    c = 0
    while x:
        x &= x - np.uint64(1); c += 1
    return c


@njit(parallel=True, cache=True)
def _corr(R, tabT, tl, N, out):
    for i in prange(R.shape[0]):
        code = R[i]
        for k in range(tl.shape[0]):
            a = S.apply_tab(tabT, tl[k], code)
            out[i, k] = N - 2.0 * _popcnt(code ^ a)


def classes(geo):
    TR = geo.TR; N = geo.N; keep = []
    for t in range(1, N):
        # inverse translation: the t' whose perm is the inverse permutation of TR[t]
        invperm = np.empty(N, np.int64); invperm[TR[t]] = np.arange(N)
        tp = [u for u in range(N) if np.array_equal(TR[u], invperm)][0]
        if t <= tp: keep.append(t)
    return np.array(keep, np.int64)


def fit(geo, R, n, psi_start, ys, chunk=4_000_000, log=print):
    """ys: list of 1D arrays (or memmaps) y_k = ln psi_final_k - ln psi_start on the reps.  returns list of dict(R2, coef, nclass)."""
    tl = classes(geo); K = len(tl) + 1; m = len(ys); N = geo.N
    w_all = n * psi_start ** 2; w_all = w_all / w_all.sum()
    XtWX = np.zeros((K, K)); XtWy = np.zeros((m, K)); yWy = np.zeros(m); Wy = np.zeros(m); W = 0.0
    for lo in range(0, len(R), chunk):
        hi = min(len(R), lo + chunk); X = np.empty((hi - lo, K)); _corr(R[lo:hi], geo.tabT, tl, N, X); X[:, -1] = 1.0
        w = w_all[lo:hi]; Xw = X * w[:, None]; XtWX += X.T @ Xw; W += w.sum()
        for k in range(m):
            y = np.asarray(ys[k][lo:hi], np.float64); XtWy[k] += Xw.T @ y; yWy[k] += float(np.sum(w * y * y)); Wy[k] += float(np.sum(w * y))
    out = []
    for k in range(m):
        b = np.linalg.lstsq(XtWX, XtWy[k], rcond=1e-12)[0]
        sse = yWy[k] - float(b @ XtWy[k]); sst = yWy[k] - Wy[k] ** 2 / W
        out.append(dict(R2=float(1 - sse / sst), born_rms_y=float(np.sqrt(sst / W)), ncorr=int(len(tl)), coef=b.tolist()))
    return out
