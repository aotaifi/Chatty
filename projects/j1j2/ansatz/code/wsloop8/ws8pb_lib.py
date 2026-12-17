"""ws8pb_lib.py: PROPAGATOR BACKFLOW curvature columns (theory item 95e, 95c), existing psi_3 rows, no training.
Amplitude per image g (config z = z_g, U/D up/down sites, e = parity):  e det F_eff,  F_eff[i,j] = sum_kl A_ik wU_k f~_kl wD_l A_jl (i in U, j in D),  A = exp(-tau K/2), f~ = A f A^T,
i.e. F_eff = (A WU A)[U,:] f (A WD A)[D,:]^T.  K = hopping, t_1 = 1 on the 128 J1 bonds, t_2 = sqrt(1/2) on the 128 J2 bonds (8x8 torus, ppsum8lib bonds).
Weights: wU_k = 1 if z_k = +1 (same spin as the up electron) else omega_k; wD_k = 1 if z_k = -1 else omega_k; omega_k = exp(-u) * phi(z; k), phi = 1 (plain) or a local spin feature
(mean over a point-group orbit of z_{k+o1} z_{k+o2} or z_{k+o}, offsets within Euclidean distance 2 of k), shared over all sites.  At tau = 0, F_eff = f[U,D] for any omega.
Expansion (a = -tau/2): A = 1 + aK + a^2 K^2/2;  F = F0 + a F1 + a^2 F2 (exact algebra; B = A W A = W + a(KW+WK) + a^2(KW K + (K^2 W + W K^2)/2));
det F = D [1 + a tr M1 + a^2 (tr(F0^-1 F2) + ((tr M1)^2 - tr M1^2)/2)], M1 = F0^-1 F1, so  d det/d tau = -D tr(M1)/2,  d2 det/d tau2 = D c2'/2, c2' = tr(F0^-1 F2) + ((tr M1)^2 - tr(M1^2))/2
(ALL mixed terms kept).  Columns are sums over the 1024 images of e * these, divided by psi(x).  `broken` swaps the weights (same-spin sites get omega, opposite sites 1)."""
import os, sys, numpy as np, numba as nb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ws8lib
import ppsum8lib as S
from ppsum8lib import _decode, _gj_inv, n, N, L
import ws8bf_lib as B

T1, T2 = 1.0, np.sqrt(0.5)


def hop_tables():
    NB = -np.ones((N, 8), np.int64); KV = np.zeros((N, 8)); cnt = np.zeros(N, np.int64)
    for q in range(len(S.BI)):
        i, j, t = int(S.BI[q]), int(S.BJ[q]), (T1 if S.JB[q] == 1.0 else T2)
        for a, b in ((i, j), (j, i)):
            NB[a, cnt[a]] = b; KV[a, cnt[a]] = t; cnt[a] += 1
    assert (cnt == 8).all()
    Kd = np.zeros((N, N))
    for a in range(N):
        for m in range(8): Kd[a, NB[a, m]] += KV[a, m]
    return NB, KV, Kd


def feat_tables():
    """point-group orbits of offset sets (single offset or pair) within Euclidean distance 2; returns member arrays and labels."""
    offs = [(ox, oy) for oy in range(L) for ox in range(L) if B._d2((ox, oy)) <= 4]
    def osite(v): return (v[0] % L) + L * (v[1] % L)
    sets = [(o,) for o in offs] + [(offs[p], offs[q]) for p in range(len(offs)) for q in range(p + 1, len(offs))]
    seen = {}; orbs = []
    for s in sets:
        key = min(tuple(sorted(B._mod(B._rot(o, k, r)) for o in s)) for (k, r) in B.OPS)
        if key not in seen: seen[key] = len(orbs); orbs.append(set())
        orbs[seen[key]].add(tuple(sorted(B._mod(o) for o in s)))
    nf = len(orbs); mo1 = np.zeros((nf, 8), np.int64); mo2 = -np.ones((nf, 8), np.int64); nm = np.zeros(nf, np.int64); lab = []
    for f_, mem in enumerate(orbs):
        mem = sorted(mem); assert len(mem) <= 8
        for m, s in enumerate(mem):
            mo1[f_, m] = osite(s[0]); mo2[f_, m] = osite(s[1]) if len(s) > 1 else -1
        nm[f_] = len(mem); lab.append(mem[0])
    return mo1, mo2, nm, lab


@nb.njit(parallel=True, cache=True)
def pp_prop(f, codes, img, fl, NB, KV, SH, mo1, mo2, nmem, cu, cf, broken):
    """cu[c] = exp(-u_c), cf[c] = feature index (-1 plain).  returns val (K,), c2 (K, ncol) = sum_g e D c2'/2 and c1 (K, ncol) = sum_g e (-D trM1 / 2)  [NOT divided by val]."""
    K = codes.size; nc = cu.size; val = np.zeros(K); C2 = np.zeros((K, nc)); C1 = np.zeros((K, nc)); nsing = np.zeros(K, np.int64)
    for k in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); Fi = np.empty((n, n)); mp = np.empty(1)
        z = np.empty(N); FU = np.empty((N, n)); FD = np.empty((N, n)); KFU = np.empty((N, n)); KFD = np.empty((N, n))
        wU = np.empty(N); wD = np.empty(N); om = np.empty(N)
        Y = np.empty((N, n)); X1 = np.empty((n, n)); X2 = np.empty((n, n)); X1d = np.empty((n, n)); X2d = np.empty((n, n)); Q = np.empty((n, N)); F1 = np.empty((n, n)); F2 = np.empty((n, n)); M1 = np.empty((n, n))
        X2c = np.empty((n, n)); X2cd = np.empty((n, n))
        code = codes[k]; s = 0.0
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for a in range(n):
                z[U[a]] = 1.0; z[D[a]] = -1.0
                for b in range(n):
                    v = f[U[a], D[b]]; F[a, b] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] <= 1e-10 * fmx:
                nsing[k] += 1; continue
            ed = e * det
            for t in range(N):
                for b in range(n):
                    FU[t, b] = f[t, D[b]]; FD[t, b] = f[t, U[b]]
            for m in range(N):
                for b in range(n):
                    x = 0.0; y = 0.0
                    for q in range(8):
                        x += KV[m, q] * FU[NB[m, q], b]; y += KV[m, q] * FD[NB[m, q], b]
                    KFU[m, b] = x; KFD[m, b] = y
            for a in range(n):
                i = U[a]; j = D[a]
                for b in range(n):
                    x = 0.0; y = 0.0
                    for q in range(8):
                        x += KV[i, q] * KFU[NB[i, q], b]; y += KV[j, q] * KFD[NB[j, q], b]
                    X2c[a, b] = 0.5 * x; X2cd[a, b] = 0.5 * y
            for c in range(nc):
                # omega_k
                fi = cf[c]
                for t in range(N):
                    if fi < 0: om[t] = cu[c]
                    else:
                        ph = 0.0
                        for m in range(nmem[fi]):
                            a1 = z[SH[t, mo1[fi, m]]]
                            if mo2[fi, m] >= 0: a1 *= z[SH[t, mo2[fi, m]]]
                            ph += a1
                        om[t] = cu[c] * ph / nmem[fi]
                    if broken == 0:
                        wU[t] = 1.0 if z[t] > 0 else om[t]; wD[t] = 1.0 if z[t] < 0 else om[t]
                    else:
                        wU[t] = om[t] if z[t] > 0 else 1.0; wD[t] = om[t] if z[t] < 0 else 1.0
                # ---- up side: X1 = BU1[U,:] FU, X2 = BU2[U,:] FU; down side with FD, wD
                for side in range(2):
                    for m in range(N):
                        for b in range(n):
                            x = 0.0
                            for q in range(8):
                                kk = NB[m, q]; x += KV[m, q] * (wU[kk] if side == 0 else wD[kk]) * (FU[kk, b] if side == 0 else FD[kk, b])
                            Y[m, b] = x
                    for a in range(n):
                        i = U[a] if side == 0 else D[a]
                        for b in range(n):
                            x1 = 0.0; x2 = 0.0
                            for q in range(8):
                                kk = NB[i, q]; w = wU[kk] if side == 0 else wD[kk]
                                x1 += KV[i, q] * (1.0 + w) * (FU[kk, b] if side == 0 else FD[kk, b])
                                x2 += KV[i, q] * (0.5 * Y[kk, b] + w * (KFU[kk, b] if side == 0 else KFD[kk, b]))
                            if side == 0:
                                X1[a, b] = x1; X2[a, b] = x2 + X2c[a, b]
                            else:
                                X1d[a, b] = x1; X2d[a, b] = x2 + X2cd[a, b]
                # Q[a,:] = sum_k K_ik (1+wU_k) f[k,:] (up side)
                for a in range(n):
                    i = U[a]
                    for l in range(N):
                        x = 0.0
                        for q in range(8):
                            kk = NB[i, q]; x += KV[i, q] * (1.0 + wU[kk]) * f[kk, l]
                        Q[a, l] = x
                for a in range(n):
                    for b in range(n):
                        j = D[b]; x = 0.0
                        for q in range(8):
                            l = NB[j, q]; x += KV[j, q] * (1.0 + wD[l]) * Q[a, l]
                        F1[a, b] = X1[a, b] + X1d[b, a]; F2[a, b] = X2[a, b] + X2d[b, a] + x
                tr1 = 0.0; trF2 = 0.0
                for b in range(n):
                    for b2 in range(n):
                        x = 0.0
                        for a in range(n): x += Fi[b, a] * F1[a, b2]
                        M1[b, b2] = x
                    tr1 += M1[b, b]
                    for a in range(n): trF2 += Fi[b, a] * F2[a, b]
                t2 = 0.0
                for b in range(n):
                    for b2 in range(n): t2 += M1[b, b2] * M1[b2, b]
                c2p = trF2 + 0.5 * (tr1 * tr1 - t2)
                C2[k, c] += ed * 0.5 * c2p; C1[k, c] += ed * (-0.5 * tr1)
        val[k] = s
    return val, C2, C1, nsing.sum()


def specs(us_plain=(0.5, 1.0, 2.0, 4.0), us_env=(1.0, 2.0), nfeat=None):
    mo1, mo2, nm, lab = feat_tables(); nf = len(nm) if nfeat is None else nfeat
    cu = [np.exp(-u) for u in us_plain]; cf = [-1] * len(us_plain); lb = [('plain', u) for u in us_plain]
    for u in us_env:
        for f_ in range(nf): cu.append(np.exp(-u)); cf.append(f_); lb.append((lab[f_], u))
    return np.array(cu), np.array(cf, np.int64), lb, (mo1, mo2, nm)


def prop_cols(f, codes, sp, broken=0):
    cu, cf, lb, (mo1, mo2, nm) = sp; NB_, KV_, Kd = hop_tables(); tab = B.build_tables.__globals__  # noqa
    SH = _SH()
    codes = np.ascontiguousarray(codes, np.uint64)
    val, C2, C1, ns = pp_prop(np.ascontiguousarray(f, float), codes, S.IMG, S.FL, NB_, KV_, SH, mo1, mo2, nm, cu, cf, broken)
    return val, C2 / val[:, None], C1 / val[:, None], int(ns)


_SHc = None
def _SH():
    global _SHc
    if _SHc is None: _SHc = B.build_tables()['SH']
    return _SHc


# ------------------------------------------------------------------------------ dense reference (python), for finite-difference and tau = 0 checks
def dense_amp(f, code, tau, u, feat=None, broken=False, sp=None):
    """sum_g e_g det F_eff(tau) with dense A = expm(-tau K/2): independent of the series kernel."""
    from scipy.linalg import expm
    NB_, KV_, Kd = hop_tables(); A = expm(-tau * Kd / 2); mo1, mo2, nm, lab = feat_tables(); SH = _SH(); tot = 0.0
    for g in range(S.NG):
        up = ((int(code) >> S.IMG[g].astype(np.uint64)) & 1).astype(int) if False else np.array([(int(code) >> int(S.IMG[g][s])) & 1 for s in range(N)])
        if S.FL[g] < 0: up = 1 - up
        U = np.where(up == 1)[0]; D = np.where(up == 0)[0]; par = 0; nd = 0
        for s_ in range(N):
            if up[s_]: par += nd
            else: nd += 1
        e = 1.0 - 2.0 * (par & 1); z = 2.0 * up - 1
        om = np.full(N, np.exp(-u))
        if feat is not None:
            for t in range(N):
                ph = 0.0
                for m in range(nm[feat]):
                    a1 = z[SH[t, mo1[feat, m]]]
                    if mo2[feat, m] >= 0: a1 *= z[SH[t, mo2[feat, m]]]
                    ph += a1
                om[t] *= ph / nm[feat]
        wU = np.where(z > 0, 1.0, om); wD = np.where(z < 0, 1.0, om)
        if broken: wU = np.where(z > 0, om, 1.0); wD = np.where(z < 0, om, 1.0)
        BU = A @ np.diag(wU) @ A; BD = A @ np.diag(wD) @ A
        tot += e * np.linalg.det(BU[U, :] @ f @ BD[D, :].T)
    return tot
